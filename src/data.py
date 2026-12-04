"""Pinned Cu/H frames and the locked selector split (IDL §3.2, §4.1).

Two cell-family-held-out splits of the same pinned source live in
experiments/uma_cuh_baseline/data (not the ColabFit pilot data of uma_cuh_uma_m_baseline.py):

- PREPARED_DIR, the default: every unique frame, train 2250 / val 932 / test 1035
  (scripts/prepare_full_data.py). FA-JOINT and its controls use this split.
- LEGACY_PREPARED_DIR: the 500 / 100 / 200 composition-stratified subsample
  (scripts/prepare_data.py) behind the existing U0, Full LoRA and Random LoRA runs.
  Every legacy frame is in the same split of the full data.

Every stage reads its frames by name through load_datasets() / load_dataset(); the
seven names are listed in DATASETS.

Status: composition_key, CuHData, SelectorSplit and load_datasets are implemented.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PREPARED_DIR = REPO_ROOT / "experiments/uma_cuh_baseline/data/prepared_full"
LEGACY_PREPARED_DIR = REPO_ROOT / "experiments/uma_cuh_baseline/data/prepared"
SELECTOR_SPLIT_PATH = REPO_ROOT / "configs/selector_split.json"  # locked, split_seed 11785
# The default experiment of every CLI (--config): thirty groups, 1000-update probes, Eq. 5 a <= 10.
# The six-group protocols (configs/adapter_selection.yaml = v1, adapter_selection_v2_L1000.yaml)
# and every run made with them need --config explicitly.
DEFAULT_CONFIG = REPO_ROOT / "configs/adapter_selection_30g_L1000.yaml"


def composition_key(atoms) -> tuple[int, int]:
    """Return (n_Cu, n_H).

    Used instead of formula strings: manifest.json writes "H2Cu54" while
    ase.Atoms.get_chemical_formula() returns "Cu54H2".
    """
    import numpy as np

    n_cu = int(np.count_nonzero(atoms.numbers == 29))
    n_h = int(np.count_nonzero(atoms.numbers == 1))

    if n_cu + n_h != len(atoms):
        raise ValueError("Unexpected element in Cu/H dataset")

    return n_cu, n_h


class CuHData:
    """Loads the prepared frames and checks them against manifest.json.

    load() verifies the file sha256, frame count, source_index set, Cu54 / Cu54H2
    compositions and finite DFT labels. Test frames need unlock_test=True: only the
    final locked evaluation reads test (IDL §3.2). Every frame keeps
    atoms.info["source_index"], the join key used by every later file.
    """

    def __init__(self, prepared_dir: Path = PREPARED_DIR):
        import hashlib
        import json

        self.dir = Path(prepared_dir)
        raw = (self.dir / "manifest.json").read_bytes()
        self.manifest = json.loads(raw)
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()

    def source_ids(self, split: str, by_cell: bool = False) -> dict:
        """source_index values of a split from the manifest, grouped by formula, or by
        (cell family, formula) when by_cell. Reads no labels."""
        groups = defaultdict(list)
        for item in self.manifest["structures"]:
            if item["split"] == split:
                key = (tuple(item["cell"]), item["formula"]) if by_cell else item["formula"]
                groups[key].append(int(item["source_index"]))
        if not groups:
            raise ValueError(f"No {split} frames in {self.dir}")
        return {k: sorted(v) for k, v in sorted(groups.items())}

    def load(self, split: str, unlock_test: bool = False) -> list:
        import hashlib
        import numpy as np
        from ase.io import read

        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")

        if split == "test" and not unlock_test:
            raise PermissionError(
                "Test set is locked until final evaluation"
            )

        path = self.dir / split / "structures.extxyz"

        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        expected_sha = self.manifest["file_sha256"][split]

        if digest != expected_sha:
            raise ValueError(f"SHA256 mismatch for {split}")

        frames = read(str(path), index=":")

        expected_count = self.manifest["selected_counts"][split]
        if len(frames) != expected_count:
            raise ValueError(f"Incorrect frame count: {split}")

        actual_ids = [int(a.info["source_index"]) for a in frames]

        if len(actual_ids) != len(set(actual_ids)):
            raise ValueError(f"Duplicate source_index in {split}")

        expected_ids = {
            int(item["source_index"])
            for item in self.manifest["structures"]
            if item["split"] == split
        }

        if set(actual_ids) != expected_ids:
            raise ValueError(f"Manifest mismatch for {split}")

        for atoms in frames:
            n_cu, n_h = composition_key(atoms)

            if n_cu != 54 or n_h not in (0, 2):
                raise ValueError("Unexpected composition")

            energy = atoms.get_potential_energy()
            forces = atoms.get_forces(apply_constraint=False)

            if (
                not np.isfinite(energy)
                or forces.shape != (len(atoms), 3)
                or not np.isfinite(forces).all()
            ):
                raise ValueError("Invalid DFT labels")

        return frames


def _stratified_blocks(groups: dict, n: int, n_blocks: int, rng) -> list[list[int]]:
    """n_blocks disjoint draws of n ids each.

    Every block gets the same per-group counts (largest remainder), so each block and
    any union of blocks keeps the groups' shares up to rounding.
    """
    total = sum(len(ids) for ids in groups.values())
    if not 0 < n * n_blocks <= total:
        raise ValueError(f"Cannot draw {n_blocks} x {n} of {total} frames")
    keys = sorted(groups)
    quota = {k: n * len(groups[k]) / total for k in keys}
    counts = {k: int(np.floor(quota[k])) for k in keys}
    by_remainder = sorted(keys, key=lambda k: (-(quota[k] - counts[k]), k))
    for k in by_remainder[:n - sum(counts.values())]:
        counts[k] += 1
    if any(n_blocks * counts[k] > len(groups[k]) for k in keys):
        raise ValueError("A stratum is too small for the requested blocks")
    blocks = [[] for _ in range(n_blocks)]
    for k in keys:
        perm = rng.permutation(np.asarray(groups[k]))
        for b in range(n_blocks):
            blocks[b].extend(int(i) for i in perm[b * counts[k]:(b + 1) * counts[k]])
    return [sorted(block) for block in blocks]


@dataclass(frozen=True)
class SelectorSplit:
    """Fixed sub-splits used only by the selector and checkpoint selection.

    Drawn from the manifest of one prepared split (labels are never read) and bound
    to it by manifest_sha256; the manifest in turn pins every extxyz file's sha256.
    The three probe blocks are train frames and all stay in final training.
    """

    selector_dev: tuple[int, ...]    # val: score J(S)
    checkpoint_val: tuple[int, ...]  # the other val frames: choose final checkpoints
    probe_pool: tuple[int, ...]      # train: probes train here; the main Eq. 5 fit
    probe_extra_a: tuple[int, ...]   # train, q only: sensitivity fit on pool + a
    probe_extra_b: tuple[int, ...]   # train, q only: sensitivity fit on pool + a + b
    seed: int
    manifest_sha256: str

    SUBSETS = ("selector_dev", "checkpoint_val", "probe_pool", "probe_extra_a", "probe_extra_b")
    PROBE_BLOCKS = ("probe_pool", "probe_extra_a", "probe_extra_b")

    @classmethod
    def create(cls, data: CuHData, seed: int, n_dev: int, n_probe: int,
               n_checkpoint: int | None = None) -> SelectorSplit:
        """Stratified draw, strata = (cell family, composition).

        n_dev val frames -> selector_dev and every other val frame -> checkpoint_val;
        three disjoint blocks of n_probe train frames, each with the same strata counts
        -> probe_pool, probe_extra_a, probe_extra_b (nested 1x / 2x / 3x n_probe).
        Val and train use separate random streams, so the probe settings never
        change selector_dev / checkpoint_val. n_checkpoint, if given, must equal
        len(val) - n_dev (a check on the config).
        """
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise TypeError(f"split_seed must be locked to an integer, got {seed!r}")
        rng_val, rng_train = (np.random.default_rng(s)
                              for s in np.random.SeedSequence(int(seed)).spawn(2))
        val = data.source_ids("val", by_cell=True)
        all_val = sorted(i for ids in val.values() for i in ids)
        if n_checkpoint is not None and n_dev + n_checkpoint != len(all_val):
            raise ValueError(f"n_dev + n_checkpoint = {n_dev + n_checkpoint}, "
                             f"but the val split has {len(all_val)} frames")
        if n_dev >= len(all_val):
            raise ValueError("checkpoint_val would be empty")
        (dev,) = _stratified_blocks(val, n_dev, 1, rng_val)
        checkpoint = sorted(set(all_val) - set(dev))
        probe, extra_a, extra_b = _stratified_blocks(
            data.source_ids("train", by_cell=True), n_probe, 3, rng_train)
        split = cls(tuple(dev), tuple(checkpoint), tuple(probe), tuple(extra_a),
                    tuple(extra_b), int(seed), data.manifest_sha256)
        split.validate(data)
        return split

    def validate(self, data: CuHData) -> None:
        """Bound to data's manifest; val fully partitioned; equal, disjoint probe blocks in train."""
        if self.manifest_sha256 != data.manifest_sha256:
            raise ValueError("Selector split was drawn from a different prepared split")
        for name in self.SUBSETS:
            ids = getattr(self, name)
            if len(set(ids)) != len(ids) or list(ids) != sorted(ids):
                raise ValueError(f"{name} must be sorted and duplicate-free")
        val = {i for ids in data.source_ids("val").values() for i in ids}
        train = {i for ids in data.source_ids("train").values() for i in ids}
        dev, checkpoint = set(self.selector_dev), set(self.checkpoint_val)
        if dev & checkpoint or dev | checkpoint != val:
            raise ValueError("selector_dev and checkpoint_val must partition the val split")
        blocks = [set(getattr(self, name)) for name in self.PROBE_BLOCKS]
        union = set().union(*blocks)
        if len({len(b) for b in blocks}) != 1 or sum(map(len, blocks)) != len(union):
            raise ValueError("Probe blocks must be disjoint and of equal size")
        if not union <= train:
            raise ValueError("Probe blocks must come from the train split")

    def save(self, path: Path) -> None:
        """JSON; refuses to overwrite: the split is locked once written."""
        import json

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "seed": self.seed,
            "manifest_sha256": self.manifest_sha256,
            "sizes": {name: len(getattr(self, name)) for name in self.SUBSETS},
            **{name: list(getattr(self, name)) for name in self.SUBSETS},
        }
        with path.open("x") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")

    @classmethod
    def load(cls, path: Path, data: CuHData | None = None) -> SelectorSplit:
        """Read a saved split and check it against the prepared split it was drawn from."""
        import json

        payload = json.loads(Path(path).read_text())
        split = cls(*(tuple(int(i) for i in payload[name]) for name in cls.SUBSETS),
                    seed=int(payload["seed"]), manifest_sha256=payload["manifest_sha256"])
        split.validate(data if data is not None else CuHData())
        return split

    def subset(self, frames, which: str) -> list:
        """Frames of one sub-split in its stored order, so stacked arrays share row order."""
        if which not in self.SUBSETS:
            raise ValueError(f"which must be one of {self.SUBSETS}")
        by_id = {int(a.info["source_index"]): a for a in frames}
        ids = getattr(self, which)
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise KeyError(f"{len(missing)} {which} frames are not in the given frames")
        return [by_id[i] for i in ids]


# name -> (source split file, role). Sizes are for the full split and the locked selector split.
DATASETS = {
    "train":          ("train", "all 2250 train frames: final adapter training for EVERY method; "
                                "contains the three probe blocks"),
    "probe_pool":     ("train", "50 train frames: probes train here; the reported Eq. 5 fit"),
    "probe_extra_a":  ("train", "50 train frames: probe predictions only; 100-frame sensitivity fit"),
    "probe_extra_b":  ("train", "50 train frames: probe predictions only; 150-frame sensitivity fit"),
    "selector_dev":   ("val",   "466 val frames: J(S) for FA-JOINT / FA-Independent; never trained "
                                "on, never used to choose checkpoints"),
    "checkpoint_val": ("val",   "466 val frames: choose final-training checkpoints, every method"),
    "test":           ("test",  "all 1035 test frames: final evaluation only, needs unlock_test=True"),
}


def load_datasets(names=None, split: SelectorSplit | None = None, data: CuHData | None = None,
                  unlock_test: bool = False) -> dict[str, list]:
    """Load datasets by name (see DATASETS); each source file is read at most once.

    names=None loads every dataset except test: test must be named explicitly and
    unlocked (final evaluation only). split defaults to the locked
    configs/selector_split.json, data to the full prepared split.
    """
    names = [n for n in DATASETS if n != "test"] if names is None else list(names)
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        raise ValueError(f"Unknown datasets {unknown}; choose from {list(DATASETS)}")
    data = data if data is not None else CuHData()
    if split is None and any(n not in ("train", "test") for n in names):
        split = SelectorSplit.load(SELECTOR_SPLIT_PATH, data)
    if split is not None:
        split.validate(data)
    sources, out = {}, {}
    for name in names:
        source = DATASETS[name][0]
        if source not in sources:
            sources[source] = data.load(source, unlock_test=unlock_test)
        if name in ("train", "test"):
            out[name] = list(sources[source])
        else:
            assert split is not None
            out[name] = split.subset(sources[source], name)
    return out


def load_dataset(name: str, split: SelectorSplit | None = None, data: CuHData | None = None,
                 unlock_test: bool = False) -> list:
    """One dataset by name, e.g. load_dataset("probe_pool"); see load_datasets."""
    return load_datasets([name], split, data, unlock_test)[name]


def main(argv=None) -> None:
    """Write the locked selector split from the config's data section (once; every protocol
    config has the same data section).

    python -m src.data [--config configs/adapter_selection_30g_L1000.yaml]
    """
    import argparse

    import yaml

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())["data"]
    data = CuHData(REPO_ROOT / cfg["prepared_dir"])
    split = SelectorSplit.create(data, seed=cfg["split_seed"], n_dev=cfg["n_selector_dev"],
                                 n_probe=cfg["n_probe_pool"], n_checkpoint=cfg["n_checkpoint_val"])
    out = REPO_ROOT / cfg["selector_split"]
    split.save(out)
    print(out, {name: len(getattr(split, name)) for name in SelectorSplit.SUBSETS})


if __name__ == "__main__":
    main()
