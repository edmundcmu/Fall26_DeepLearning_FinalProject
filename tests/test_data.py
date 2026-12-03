"""Tests for the full prepared split and SelectorSplit (src/data.py).

Manifest-only tests need no ase; the test that parses extxyz files skips without it.
"""
import hashlib
from collections import Counter

import pytest

from src.data import LEGACY_PREPARED_DIR, CuHData, SelectorSplit

N_DEV, N_PROBE = 466, 50  # configs/adapter_selection.yaml


@pytest.fixture(scope="module")
def full():
    return CuHData()


@pytest.fixture(scope="module")
def legacy():
    return CuHData(LEGACY_PREPARED_DIR)


def all_ids(data, split):
    return {i for ids in data.source_ids(split).values() for i in ids}


def make(data, seed=7, **kwargs):
    return SelectorSplit.create(data, seed=seed, n_dev=kwargs.pop("n_dev", N_DEV),
                                n_probe=kwargs.pop("n_probe", N_PROBE), **kwargs)


# --- full split ---------------------------------------------------------------------------

def test_full_split_keeps_every_unique_frame(full):
    m = full.manifest
    assert m["selected_counts"] == m["pool_counts"] == {"train": 2250, "val": 932, "test": 1035}
    ids = [s["source_index"] for s in m["structures"]]
    assert len(ids) == len(set(ids)) == 4220 - len(m["removed_duplicate_source_indices"])


def test_cell_families_do_not_cross_splits(full):
    cells = {}
    for s in full.manifest["structures"]:
        cells.setdefault(s["split"], set()).add(tuple(s["cell"]))
    assert (len(cells["train"]), len(cells["val"]), len(cells["test"])) == (2, 1, 1)
    assert not (cells["train"] & cells["val"] or cells["train"] & cells["test"]
                or cells["val"] & cells["test"])


def test_legacy_split_is_a_subset_of_the_full_split(full, legacy):
    assert full.manifest["source_sha256"] == legacy.manifest["source_sha256"]
    assert full.manifest["legacy_subset"]["manifest_sha256"] == legacy.manifest_sha256
    by_id = {s["source_index"]: s for s in full.manifest["structures"]}
    for item in legacy.manifest["structures"]:
        twin = by_id[item["source_index"]]
        assert (twin["split"], twin["formula"], twin["fingerprint"]) == (
            item["split"], item["formula"], item["fingerprint"])
        assert twin["in_legacy_split"]
    assert sum(s["in_legacy_split"] for s in full.manifest["structures"]) == 800


def test_full_split_files_match_manifest(full):
    path = full.dir / "test/structures.extxyz"  # hashed only: the test labels stay locked
    assert hashlib.sha256(path.read_bytes()).hexdigest() == full.manifest["file_sha256"]["test"]
    pytest.importorskip("ase")
    for split in ("train", "val"):
        assert len(full.load(split)) == full.manifest["selected_counts"][split]
    with pytest.raises(PermissionError):
        full.load("test")


# --- SelectorSplit ------------------------------------------------------------------------

def test_selector_split_is_reproducible_and_disjoint(full):
    a, b, c = make(full, n_checkpoint=466), make(full), make(full, seed=8)
    assert a == b and a.selector_dev != c.selector_dev and a.probe_pool != c.probe_pool
    assert [len(getattr(a, n)) for n in SelectorSplit.SUBSETS] == [466, 466, 50, 50, 50]
    assert not set(a.selector_dev) & set(a.checkpoint_val)
    assert set(a.selector_dev) | set(a.checkpoint_val) == all_ids(full, "val")
    probe = [set(getattr(a, n)) for n in SelectorSplit.PROBE_BLOCKS]
    assert len(set().union(*probe)) == 150 and set().union(*probe) <= all_ids(full, "train")


def test_probe_settings_do_not_move_the_val_halves(full):
    a, b = make(full), make(full, n_probe=30)
    assert (a.selector_dev, a.checkpoint_val) == (b.selector_dev, b.checkpoint_val)


def test_selector_split_is_stratified_by_cell_family_and_composition(full):
    split = make(full)
    stratum = {s["source_index"]: (tuple(s["cell"]), s["formula"]) for s in full.manifest["structures"]}
    for name in SelectorSplit.SUBSETS:
        ids = getattr(split, name)
        parent = full.source_ids("train" if name.startswith("probe") else "val", by_cell=True)
        total = sum(len(v) for v in parent.values())
        got = Counter(stratum[i] for i in ids)
        for key, members in parent.items():
            assert abs(got[key] - len(ids) * len(members) / total) <= 1, (name, key)
    # identical counts in every probe block, so the 50 / 100 / 150 fits differ only in size
    counts = [Counter(stratum[i] for i in getattr(split, n)) for n in SelectorSplit.PROBE_BLOCKS]
    assert counts[0] == counts[1] == counts[2]
    assert len(counts[0]) == 4  # 2 train cell families x 2 compositions


def test_selector_split_rejects_unlocked_or_stale_settings(full):
    with pytest.raises(TypeError, match="locked"):
        make(full, seed="TBD")
    with pytest.raises(ValueError, match="932"):  # sizes still set for the 100-frame val split
        make(full, n_dev=50, n_checkpoint=50)
    with pytest.raises(ValueError, match="empty"):
        make(full, n_dev=932)
    with pytest.raises(ValueError, match="Cannot draw"):  # 3 x 751 > 2250 train frames
        make(full, n_probe=751)
    with pytest.raises(ValueError, match="too small"):  # rounding: 3 x 152 > 455 frames
        make(full, n_probe=750)


def test_selector_split_save_load_round_trip(full, legacy, tmp_path):
    split = make(full)
    path = tmp_path / "selector_split.json"
    split.save(path)
    assert SelectorSplit.load(path) == split
    with pytest.raises(FileExistsError):
        split.save(path)
    with pytest.raises(ValueError, match="different prepared split"):
        SelectorSplit.load(path, legacy)


def test_subset_keeps_stored_order(full):
    class Frame:
        def __init__(self, i):
            self.info = {"source_index": i}

    split = make(full)
    frames = [Frame(i) for i in sorted(all_ids(full, "train"), reverse=True)]
    picked = split.subset(frames, "probe_pool")
    assert [f.info["source_index"] for f in picked] == list(split.probe_pool)
    with pytest.raises(KeyError):
        split.subset(frames, "selector_dev")


def test_locked_split_matches_the_config(full):
    import yaml

    from src.data import REPO_ROOT

    cfg = yaml.safe_load((REPO_ROOT / "configs/adapter_selection.yaml").read_text())["data"]
    split = SelectorSplit.load(REPO_ROOT / cfg["selector_split"], full)  # validates against the manifest
    assert split.seed == cfg["split_seed"]
    sizes = [len(getattr(split, n)) for n in SelectorSplit.SUBSETS]
    n_probe = cfg["n_probe_pool"]
    assert sizes == [cfg["n_selector_dev"], cfg["n_checkpoint_val"], n_probe, n_probe, n_probe]


# --- the seven datasets -------------------------------------------------------------------

def test_seven_datasets(full):
    pytest.importorskip("ase")
    from src.data import DATASETS, SELECTOR_SPLIT_PATH, load_dataset, load_datasets

    split = SelectorSplit.load(SELECTOR_SPLIT_PATH, full)
    sets = load_datasets(data=full)  # default: everything except test
    assert list(sets) == [n for n in DATASETS if n != "test"]
    ids = {n: [int(a.info["source_index"]) for a in frames] for n, frames in sets.items()}
    assert {n: len(v) for n, v in ids.items()} == {
        "train": 2250, "probe_pool": 50, "probe_extra_a": 50, "probe_extra_b": 50,
        "selector_dev": 466, "checkpoint_val": 466}
    assert set(ids["train"]) == all_ids(full, "train")
    for name in SelectorSplit.PROBE_BLOCKS:  # stored order, and inside final training
        assert ids[name] == list(getattr(split, name)) and set(ids[name]) <= set(ids["train"])
    assert ids["selector_dev"] == list(split.selector_dev)
    assert ids["checkpoint_val"] == list(split.checkpoint_val)
    assert not set(ids["selector_dev"]) & set(ids["checkpoint_val"])
    assert [int(a.info["source_index"]) for a in load_dataset("probe_pool", data=full)] == ids["probe_pool"]
    with pytest.raises(PermissionError):
        load_dataset("test", data=full)
    with pytest.raises(ValueError, match="Unknown"):
        load_dataset("val", data=full)
