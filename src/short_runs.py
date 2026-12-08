"""Short training runs scored on selector_dev, for the tight-budget protocol (docs/TIGHT_BUDGET.md).

A short run is ``python -m src.train`` stopped at ``max_updates`` updates and resumed later
with a larger ``max_updates``. src.train seeds LoRA A from (seed, group), draws the frame order
from the same seed, restores adapters, optimizer, frame order and RNG states on --resume, and
uses a constant learning rate. So with one seed, the first U updates of any run of a mask are
the same updates (up to GPU non-determinism): a 1,125-update short run is the prefix of that
mask's 27,000-update final run, and resuming it to 27,000 IS the final run.

Every step here is idempotent. A finished stage leaves ``stage_u<U>.json`` in the run directory
(with a copy of that stage's final_adapters.pt), and a finished evaluation leaves
``metrics.json``; rerunning the same call skips both. An interrupted training stage resumes
from latest_state.pt; an interrupted evaluation directory (no metrics.json) is removed and
redone, because src.evaluate never overwrites an output directory.

Scores always use the adapters at the END of the stage (final_adapters.pt), never
best_adapters.pt, which src.train picks by the checkpoint_val objective.

This module only launches subprocesses and reads JSON: it imports neither torch nor the data.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
STATE_FILE = "latest_state.pt"
FINAL_ADAPTERS = "final_adapters.pt"
BEST_ADAPTERS = "best_adapters.pt"


@dataclass
class Launcher:
    """How to call src.train / src.evaluate: the locked UMA checkpoint, one config, a python."""

    checkpoint: Path
    config: Path
    python: str = sys.executable
    device: str | None = None
    dry_run: bool = False                     # print the commands, run nothing
    commands: list[list[str]] = field(default_factory=list)  # every command issued (tests)

    def _run(self, cmd: list[str], log_path: Path) -> None:
        self.commands.append(cmd)
        if self.dry_run:
            print("DRY RUN:", " ".join(cmd), flush=True)
            return
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as log:
            log.write(f"\n$ {' '.join(cmd)}\n")
            log.flush()
            code = subprocess.run(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
            log.write(f"EXIT_CODE={code}\n")
        if code != 0:
            raise RuntimeError(f"command failed ({code}), see {log_path}: {' '.join(cmd)}")

    def _common(self) -> list[str]:
        out = ["--checkpoint", str(self.checkpoint), "--config", str(self.config)]
        return out + (["--device", self.device] if self.device else [])

    # --- training -------------------------------------------------------------------------

    def train_to(self, run_dir: Path, updates: int, seed: int, *, groups: list[str] | None = None,
                 mask: Path | None = None) -> dict:
        """Train (or resume) run_dir to exactly `updates` updates; returns the stage record."""
        if (groups is None) == (mask is None):
            raise ValueError("give exactly one of groups and mask")
        run_dir = Path(run_dir)
        record_path = run_dir / f"stage_u{updates}.json"
        if record_path.is_file():
            return json.loads(record_path.read_text())
        cmd = [self.python, "-m", "src.train", *self._common(), "--out", str(run_dir),
               "--seed", str(seed), "--max-updates", str(updates)]
        cmd += ["--mask", str(mask)] if mask is not None else ["--groups", *groups]
        if (run_dir / STATE_FILE).is_file():
            cmd.append("--resume")
        start = time.time()
        self._run(cmd, run_dir / "short_runs_console.log")
        record = {"updates": updates, "seed": seed, "groups": groups, "mask": str(mask) if mask else None,
                  "wall_seconds": time.time() - start, "adapters": str(run_dir / f"adapters_u{updates}.pt")}
        if not self.dry_run:
            shutil.copy2(run_dir / FINAL_ADAPTERS, run_dir / f"adapters_u{updates}.pt")
            record["train_summary"] = _read_json(run_dir / "training_summary.json")
            record_path.write_text(json.dumps(record, indent=2) + "\n")
        return record

    # --- evaluation -----------------------------------------------------------------------

    def evaluate(self, adapters: Path, dataset: str, out_dir: Path, label: str) -> dict | None:
        """src.evaluate of saved adapters on one dataset; returns metrics.json (None in a dry run)."""
        if dataset == "test":
            raise ValueError("the test set is sealed; this module never evaluates it")
        out_dir = Path(out_dir)
        metrics_path = out_dir / "metrics.json"
        if metrics_path.is_file():
            return json.loads(metrics_path.read_text())
        if out_dir.exists():  # an interrupted evaluation: src.evaluate refuses an existing directory
            shutil.rmtree(out_dir)
        cmd = [self.python, "-m", "src.evaluate", *self._common(), "--label", label,
               "--adapters", str(adapters), "--dataset", dataset, "--output", str(out_dir)]
        self._run(cmd, out_dir.parent / f"{out_dir.name}_console.log")
        return None if self.dry_run else json.loads(metrics_path.read_text())


def _read_json(path: Path):
    return json.loads(path.read_text()) if Path(path).is_file() else None


def scores(metrics: dict | None) -> dict:
    """The numbers every tight-budget comparison uses, from one src.evaluate metrics.json (eV/A, eV)."""
    if metrics is None:
        return {}
    return {
        "H_force_mae": metrics["forces"]["H"]["mae_eV_per_A"],
        "Cu_force_mae": metrics["forces"]["Cu"]["mae_eV_per_A"],
        "energy_mae": metrics["train_offset_aligned_energy_mae_eV_per_configuration"],
        "objective": metrics.get("normalized_objective"),
        "eval_seconds": metrics.get("elapsed_prediction_seconds"),
    }


def mask_params(groups, costs: dict[str, int]) -> int:
    return sum(int(costs[g]) for g in groups)


def is_maximal(groups, costs: dict[str, int], budget: int) -> bool:
    """Within the budget and no further group fits: an inclusion-maximal feasible mask."""
    used = mask_params(groups, costs)
    chosen = set(groups)
    return used <= budget and not any(g not in chosen and used + int(c) <= budget for g, c in costs.items())


def check_mask(groups, costs: dict[str, int], budget: int, known: list[str]) -> list[str]:
    """Groups in config order; raises unless they are distinct, known and an inclusion-maximal mask.

    src.train --groups does not check the budget, so every caller that passes --groups checks here.
    """
    if len(set(groups)) != len(groups) or any(g not in known for g in groups):
        raise ValueError(f"groups must be distinct names from the config: {groups}")
    if not is_maximal(groups, costs, budget):
        raise ValueError(f"{groups}: {mask_params(groups, costs)} parameters is not an inclusion-maximal "
                         f"mask within the budget {budget}")
    return [g for g in known if g in groups]


def spearman(x, y) -> float:
    """Spearman rank correlation with average ranks for ties (no scipy needed)."""
    import numpy as np

    def ranks(v):
        v = np.asarray(v, dtype=float)
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[order] = np.arange(1, len(v) + 1)
        for value in np.unique(v):  # average the ranks of ties
            tie = v == value
            r[tie] = r[tie].mean()
        return r

    rx, ry = ranks(x), ranks(y)
    if len(rx) < 3 or rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])
