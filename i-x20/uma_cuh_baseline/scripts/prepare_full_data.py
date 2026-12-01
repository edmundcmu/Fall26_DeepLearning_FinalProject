"""Write the full cell-family-held-out split: every unique frame of the pinned source.

prepare_data.py subsamples each cell-family pool to 500/100/200. This script keeps
the same pools and writes all of them (train 2250 / val 932 / test 1035), so the
legacy split in data/prepared is a strict subset of this one. No random sampling
is involved. Output goes to data/prepared_full/; data/prepared/ and reports/ are
never touched. Refuses to overwrite an existing data/prepared_full/.
"""
from collections import Counter, defaultdict
import json

import numpy as np
from ase.io import read, write

from common import ROOT, cell_key, fingerprint, save_json, sha256

LEGACY = ROOT / "data/prepared"
OUT = ROOT / "data/prepared_full"


def formula(a):
    """Same strings as the legacy manifest ("H2Cu54", "Cu54"); ase versions order them differently."""
    n_h = int(np.count_nonzero(a.numbers == 1))
    n_cu = int(np.count_nonzero(a.numbers == 29))
    assert n_h + n_cu == len(a), "Unexpected element"
    part = lambda symbol, n: "" if n == 0 else symbol if n == 1 else f"{symbol}{n}"
    return part("H", n_h) + part("Cu", n_cu)


def build_pools(atoms):
    """The cell-family pools of prepare_data.py, before its subsampling step."""
    families, hashes = defaultdict(list), defaultdict(list)
    for i, a in enumerate(atoms):
        assert set(a.numbers).issubset({1, 29})
        assert a.calc is not None and {"energy", "forces"}.issubset(a.calc.results)
        f = a.get_forces(apply_constraint=False)
        assert f.shape == (len(a), 3) and np.isfinite(f).all()
        assert np.isfinite(a.get_potential_energy()) and np.isfinite(a.positions).all()
        assert a.pbc.all() and abs(np.linalg.det(a.cell)) > 1
        assert not a.constraints, "New constraints require an explicit force-mask audit"
        families[cell_key(a)].append(i)
        hashes[fingerprint(a)].append(i)
    removed = set()
    for indices in hashes.values():
        a = atoms[indices[0]]
        for i in indices[1:]:
            b = atoms[i]
            np.testing.assert_array_equal(a.numbers, b.numbers)
            np.testing.assert_allclose(a.positions, b.positions, atol=1e-10, rtol=0)
            np.testing.assert_allclose(a.get_forces(apply_constraint=False),
                                       b.get_forces(apply_constraint=False), atol=1e-10, rtol=0)
            assert abs(a.get_potential_energy() - b.get_potential_energy()) < 1e-10
            removed.add(i)
    families = {k: [i for i in ids if i not in removed] for k, ids in families.items()}
    assert len(families) == 4, "Cell-family assignment must be reviewed for a changed source"
    oblique = [k for k in families if abs(np.array(k).reshape(3, 3)[1, 0]) > 1]
    assert len(oblique) == 1
    test_key = oblique[0]
    val_key = min((k for k in families if k != test_key), key=lambda k: k[0])
    pool = {"train": [], "val": families[val_key], "test": families[test_key]}
    for k, ids in families.items():
        if k not in (val_key, test_key):
            pool["train"].extend(ids)
    return {k: sorted(v) for k, v in pool.items()}, removed


def main():
    lock = json.loads((ROOT / "source_lock.json").read_text())
    raw = ROOT / "data/raw/h2cu.xyz"
    assert sha256(raw) == lock["data_sha256"]
    legacy = json.loads((LEGACY / "manifest.json").read_text())
    assert legacy["source_sha256"] == lock["data_sha256"]
    if OUT.exists():
        raise FileExistsError(f"{OUT} exists; preserve it or move it before regenerating")

    atoms = read(raw, ":", format="extxyz")
    pool, removed = build_pools(atoms)

    # The pools must be exactly the ones prepare_data.py drew the legacy split from.
    assert sorted(removed) == legacy["removed_duplicate_source_indices"]
    assert {k: len(v) for k, v in pool.items()} == legacy["pool_counts"]
    legacy_ids = defaultdict(set)
    for item in legacy["structures"]:
        a = atoms[item["source_index"]]
        assert formula(a) == item["formula"] and fingerprint(a) == item["fingerprint"]
        legacy_ids[item["split"]].add(item["source_index"])
    for split, ids in legacy_ids.items():
        assert ids <= set(pool[split]), f"Legacy {split} frames outside the {split} pool"

    OUT.mkdir(parents=True)
    inventory = []
    for split, ids in pool.items():
        frames = []
        for i in ids:
            a = atoms[i]
            a.info["source_index"] = i
            a.info["source_sha256"] = lock["data_sha256"]
            frames.append(a)
            inventory.append({"source_index": i, "split": split, "formula": formula(a),
                              "cell": list(cell_key(a)), "fingerprint": fingerprint(a),
                              "in_legacy_split": i in legacy_ids[split]})
        dest = OUT / split
        dest.mkdir()
        write(dest / "structures.extxyz", frames, format="extxyz")
        # Round trip: labels, geometry, species, cell and order survive the write.
        reread = read(dest / "structures.extxyz", ":")
        assert len(reread) == len(frames)
        for original, new in zip(frames, reread):
            assert new.info["source_index"] == original.info["source_index"]
            np.testing.assert_array_equal(original.numbers, new.numbers)
            np.testing.assert_allclose(original.get_forces(apply_constraint=False),
                                       new.get_forces(apply_constraint=False), atol=1e-8)
            np.testing.assert_allclose(original.positions, new.positions, atol=1e-8)
            np.testing.assert_allclose(original.cell, new.cell, atol=1e-8)
            assert abs(original.get_potential_energy() - new.get_potential_energy()) < 1e-8

    counts = {k: len(v) for k, v in pool.items()}
    manifest = {"source_sha256": lock["data_sha256"], "seed": None,
                "split_policy": "cell-family-held-out; full pools, no subsampling",
                "removed_duplicate_source_indices": sorted(removed),
                "source_trajectory_ids_available": False,
                "pretraining_overlap_audited": False,
                "pool_counts": counts,
                "selected_counts": counts,
                "file_sha256": {k: sha256(OUT / k / "structures.extxyz") for k in pool},
                "composition_counts": {
                    k: dict(sorted(Counter(s["formula"] for s in inventory if s["split"] == k).items()))
                    for k in pool},
                "legacy_subset": {"prepared_dir": "data/prepared",
                                  "manifest_sha256": sha256(LEGACY / "manifest.json"),
                                  "seed": legacy["seed"],
                                  "selected_counts": legacy["selected_counts"]},
                "structures": inventory}
    save_json(OUT / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ["selected_counts", "composition_counts"]}, indent=2))


if __name__ == "__main__":
    main()
