"""Successive halving (SH) over random inclusion-maximal masks: the tight-budget new method.

Predeclared in docs/PREREG_TIGHT_BUDGET.md; how to run it is in docs/TIGHT_BUDGET.md.

    pool    draw the candidate pool once, on CPU, before any tight-budget run:
            n_pool masks uniform over the inclusion-maximal masks (src.random_masks
            maximal_uniform, its own seed), skipping every mask of the given Random /
            RandomFill manifests so the Random controls stay independent of the search; then
            n_reserve more masks for the optional matched-compute control RS-58.
    run     rung 0 trains every pool mask for rungs[0] updates (seed 41, full train set) and
            scores the adapters at the end of the rung on selector_dev by H-force MAE; the
            best keep[0] are resumed to rungs[1], and so on. The winner of the last rung is
            resumed to final_updates: that IS its final run (src.short_runs: a short run is
            the prefix of the final run), evaluated on checkpoint_val with best_adapters.pt
            like every final run (scripts/run_suite.sh).
    reserve score the reserve masks at rungs[0] only (RS-58 = best of rung 0 over pool + reserve).
    finish  resume one scored candidate to final_updates and evaluate it like a final run
            (RS-27 = the best of rung 0, or the RS-58 winner).
    status  print the ledger.

Ranking at every rung: lower selector_dev H-force MAE; ties by lower Cu-force MAE, then by
pool order. Every mask is checked to be inclusion-maximal within the config budget, because
src.train --groups does not check budgets. Everything is idempotent: rerun the same command
after a crash and finished stages and evaluations are skipped (src.short_runs).

    python -m src.successive_halving pool --config configs/adapter_selection_30g_L1000_b10.yaml \\
        --costs runs/probes_30g_L1000/manifest.json --seed 20261207 \\
        --exclude experiments_30groups/random_lora_30g_b10/mask_manifest.json \\
                  experiments_30groups/random_lora_30g_fill_b10/mask_manifest.json \\
        --out experiments_30groups/sh_b10/pool.json
    python -m src.successive_halving run --config configs/adapter_selection_30g_L1000_b10.yaml \\
        --checkpoint <uma-m-1p1.pt> --pool experiments_30groups/sh_b10/pool.json --out runs/sh_b10
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .short_runs import BEST_ADAPTERS, Launcher, check_mask, mask_params, scores

DEFAULT_RUNGS = (1125, 3375, 10125)  # eta = 3: 0.5, 1.5, 4.5 epochs
DEFAULT_KEEP = (9, 3)                # 27 -> 9 -> 3 -> 1
FINAL_UPDATES = 27000
SEED = 41                            # final_training.repeat_seeds[0]: every final run's seed
POOL_FORMAT = "sh_pool/v1"


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_cfg(path):
    import yaml

    cfg = yaml.safe_load(Path(path).read_text())
    return cfg, list(cfg["adapters"]["groups"]), int(cfg["selection"]["parameter_budget"])


# --- pool -----------------------------------------------------------------------------------

def draw_pool(groups, costs, budget, seed, n_pool, n_reserve, exclude=()) -> dict:
    """n_pool + n_reserve distinct maximal masks, uniform, in draw order, none in `exclude`."""
    from .random_masks import draw_masks

    excluded = {tuple(sorted(m)) for m in exclude}
    manifest = draw_masks(groups, costs, budget, seed, n_pool + n_reserve + len(excluded), "maximal_uniform")
    kept = [m for m in manifest["masks"] if tuple(sorted(m["groups"])) not in excluded]
    kept = kept[:n_pool + n_reserve]
    if len(kept) < n_pool + n_reserve:
        raise ValueError("not enough distinct masks outside the excluded ones")
    order = {g: i for i, g in enumerate(groups)}
    masks = []
    for i, m in enumerate(kept):
        g = sorted(m["groups"], key=order.get)
        masks.append({"name": f"{'SH' if i < n_pool else 'RS'}_{i + 1:02d}", "index": i, "groups": g,
                      "trainable_parameters": mask_params(g, costs),
                      "role": "pool" if i < n_pool else "reserve"})
    return {"format": POOL_FORMAT, "method": "maximal_uniform", "seed": seed, "budget": budget,
            "population": manifest["population"], "group_costs": {g: int(costs[g]) for g in groups},
            "n_pool": n_pool, "n_reserve": n_reserve, "excluded": sorted(excluded), "masks": masks}


def load_pool(path, groups, costs, budget) -> dict:
    pool = json.loads(Path(path).read_text())
    if pool.get("format") != POOL_FORMAT or pool["budget"] != budget:
        raise ValueError(f"{path}: not an SH pool for budget {budget}")
    if {g: int(c) for g, c in pool["group_costs"].items()} != {g: int(costs[g]) for g in groups}:
        raise ValueError(f"{path}: group costs differ from the config")
    for m in pool["masks"]:
        check_mask(m["groups"], costs, budget, groups)
    return pool


# --- ranking --------------------------------------------------------------------------------

def rank(entries: list[dict]) -> list[dict]:
    """Best first: lower H-force MAE, then lower Cu-force MAE, then pool order."""
    return sorted(entries, key=lambda e: (e["H_force_mae"], e["Cu_force_mae"], e["index"]))


class Driver:
    def __init__(self, launcher: Launcher, pool: dict, out: Path, rungs=DEFAULT_RUNGS, keep=DEFAULT_KEEP,
                 final_updates=FINAL_UPDATES, seed=SEED, jobs=1, n_candidates=None):
        if len(keep) != len(rungs) - 1 or any(b <= a for a, b in zip(rungs, rungs[1:])):
            raise ValueError("rungs must increase and keep needs one entry per later rung")
        if rungs[-1] >= final_updates:
            raise ValueError("the last rung must stop before final_updates")
        self.launcher, self.pool, self.out = launcher, pool, Path(out)
        self.rungs, self.keep, self.final_updates = tuple(rungs), tuple(keep), final_updates
        self.seed, self.jobs = seed, jobs
        self.by_name = {m["name"]: m for m in pool["masks"]}
        candidates = [m["name"] for m in pool["masks"] if m["role"] == "pool"]
        if n_candidates is not None:
            if not 0 < n_candidates <= len(candidates):
                raise ValueError(f"n_candidates must be 1..{len(candidates)}")
            candidates = candidates[:n_candidates]  # the first n in draw order (SH-18)
        if any(k > n for k, n in zip(keep, [len(candidates), *keep])):
            raise ValueError("keep cannot exceed the candidates of the rung before")
        self.candidates = candidates

    def run_dir(self, name) -> Path:
        return self.out / "candidates" / name

    def score(self, name: str, updates: int) -> dict:
        """Train `name` to `updates` (resuming) and score the end-of-stage adapters on selector_dev."""
        m = self.by_name[name]
        stage = self.launcher.train_to(self.run_dir(name), updates, self.seed, groups=m["groups"])
        metrics = self.launcher.evaluate(Path(stage["adapters"]), "selector_dev",
                                         self.out / "evals" / f"{name}_u{updates}", f"{name}_u{updates}")
        return {"name": name, "index": m["index"], "groups": m["groups"], "params": m["trainable_parameters"],
                "updates": updates, "train_wall_seconds": stage["wall_seconds"], **scores(metrics)}

    def score_all(self, names, updates) -> list[dict]:
        if self.jobs <= 1:
            return [self.score(n, updates) for n in names]
        with ThreadPoolExecutor(self.jobs) as ex:
            return list(ex.map(lambda n: self.score(n, updates), names))

    def run(self) -> dict:
        ledger = {"pool_seed": self.pool["seed"], "budget": self.pool["budget"], "rungs": [],
                  "seed": self.seed, "final_updates": self.final_updates, "candidates": self.candidates,
                  "rung_updates": list(self.rungs), "keep": list(self.keep)}
        names = list(self.candidates)
        for i, updates in enumerate(self.rungs):
            entries = self.score_all(names, updates)
            if self.launcher.dry_run:
                entries = [{**e, "H_force_mae": 0.0, "Cu_force_mae": 0.0} for e in entries]
            ranked = rank(entries)
            n_keep = self.keep[i] if i < len(self.keep) else 1
            promoted = [e["name"] for e in ranked[:n_keep]]
            ledger["rungs"].append({"updates": updates, "ranked": ranked, "promoted": promoted})
            if i == 0:  # best of rung 0: random search over the same candidates, no halving
                ledger[f"RS-{len(self.candidates)}"] = ledger["RS-rung0"] = ranked[0]["name"]
            self._write(ledger)
            names = promoted
        winner = names[0]
        ledger["SH"] = winner
        ledger["SH_final"] = self.finish(winner)
        self._write(ledger)
        return ledger

    def finish(self, name: str) -> dict:
        """Resume `name` to final_updates and evaluate best_adapters.pt on checkpoint_val."""
        m = self.by_name[name]
        run_dir = self.run_dir(name)
        stage = self.launcher.train_to(run_dir, self.final_updates, self.seed, groups=m["groups"])
        adapters = run_dir / BEST_ADAPTERS
        if not adapters.is_file() and not self.launcher.dry_run:
            # only a smoke test (final_updates < checkpoint_every) has no checkpoint_val pick
            adapters = Path(stage["adapters"])
        metrics = self.launcher.evaluate(adapters, "checkpoint_val", run_dir / "eval_checkpoint_val", name)
        return {"name": name, "groups": m["groups"], "params": m["trainable_parameters"],
                "adapters_evaluated": str(adapters),
                "train_wall_seconds_last_stage": stage["wall_seconds"], **scores(metrics)}

    def reserve(self) -> dict:
        """Score the reserve masks at rung 0; RS-58 = best of rung 0 over pool + reserve."""
        ledger = self._read()
        rung0 = ledger["rungs"][0]["ranked"] if ledger.get("rungs") else []
        names = [m["name"] for m in self.pool["masks"] if m["role"] == "reserve"]
        extra = self.score_all(names, self.rungs[0])
        ranked = rank(rung0 + extra) if not self.launcher.dry_run else rung0 + extra
        ledger["reserve_rung0"] = extra
        ledger["RS-58"] = ranked[0]["name"] if ranked else None
        self._write(ledger)
        return ledger

    def _read(self) -> dict:
        path = self.out / "ledger.json"
        return json.loads(path.read_text()) if path.is_file() else {}

    def _write(self, ledger: dict) -> None:
        if self.launcher.dry_run:
            return
        self.out.mkdir(parents=True, exist_ok=True)
        old = self._read()
        (self.out / "ledger.json").write_text(json.dumps({**old, **ledger}, indent=2) + "\n")


def main(argv=None) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m src.successive_halving",
                                     description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pool")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--costs", type=Path, required=True, help="src.probes manifest.json (group costs)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n-pool", type=int, default=27)
    p.add_argument("--n-reserve", type=int, default=31)
    p.add_argument("--exclude", type=Path, nargs="*", default=[], help="Random mask manifests to skip")
    p.add_argument("--out", type=Path, required=True)
    for name in ("run", "reserve", "finish", "status"):
        q = sub.add_parser(name)
        q.add_argument("--config", type=Path, required=True)
        q.add_argument("--pool", type=Path, required=True)
        q.add_argument("--out", type=Path, required=True)
        q.add_argument("--checkpoint", type=Path, required=name != "status")
        q.add_argument("--jobs", type=int, default=1, help="candidates trained at once on this GPU")
        q.add_argument("--device", default=None)
        q.add_argument("--python", default=None, help="interpreter for src.train / src.evaluate")
        q.add_argument("--rungs", type=int, nargs="+", default=list(DEFAULT_RUNGS))
        q.add_argument("--keep", type=int, nargs="+", default=list(DEFAULT_KEEP))
        q.add_argument("--final-updates", type=int, default=FINAL_UPDATES,
                       help="length of the winner's final run (change only for a smoke test)")
        q.add_argument("--n-candidates", type=int, default=None,
                       help="use only the first n pool masks (SH-18 after a PASS-1ep gate)")
        q.add_argument("--dry-run", action="store_true")
        if name == "finish":
            q.add_argument("--name", required=True)
    args = parser.parse_args(argv)

    cfg, groups, budget = _load_cfg(args.config)
    if args.cmd == "pool":
        from .random_masks import costs_from_probe_manifest

        if args.out.exists():
            parser.error(f"{args.out} exists; the pool is drawn once and never overwritten")
        costs = costs_from_probe_manifest(args.costs, cfg)
        exclude = [m["groups"] for path in args.exclude for m in json.loads(path.read_text())["masks"]]
        pool = draw_pool(groups, costs, budget, args.seed, args.n_pool, args.n_reserve, exclude)
        pool.update(config=str(args.config), config_sha256=_sha(args.config), costs_file=str(args.costs),
                    costs_sha256=_sha(args.costs), exclude_files={str(p): _sha(p) for p in args.exclude})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as f:
            json.dump(pool, f, indent=2)
        print(f"{args.out}: {args.n_pool} pool + {args.n_reserve} reserve masks of {pool['population']:,}")
        return

    raw = json.loads(args.pool.read_text())
    if raw.get("config_sha256") and raw["config_sha256"] != _sha(args.config):
        parser.error(f"{args.pool} was drawn under another config than {args.config}")
    pool = load_pool(args.pool, groups, raw["group_costs"], budget)
    if args.cmd == "status":
        print((args.out / "ledger.json").read_text() if (args.out / "ledger.json").is_file() else "no ledger yet")
        return
    import sys

    launcher = Launcher(args.checkpoint, args.config, python=args.python or sys.executable,
                        device=args.device, dry_run=args.dry_run)
    driver = Driver(launcher, pool, args.out, args.rungs, args.keep, final_updates=args.final_updates,
                    jobs=args.jobs, n_candidates=args.n_candidates)
    if args.cmd == "run":
        ledger = driver.run()
        print(f"SH winner {ledger['SH']}; best of rung 0 {ledger['RS-rung0']}")
    elif args.cmd == "reserve":
        print(f"RS-58 {driver.reserve()['RS-58']}")
    else:
        result = driver.finish(args.name)
        ledger = driver._read()
        ledger.setdefault("finished", {})[args.name] = result
        driver._write(ledger)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
