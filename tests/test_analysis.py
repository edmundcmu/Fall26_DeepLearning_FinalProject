"""Tests for src.analysis: the committed analyses are reproduced, and suite_report reads run_suite.sh output.

Figures are compared by `python -m src.analysis reproduce` (pixel by pixel, with the matplotlib
version that drew them); these tests compare the text outputs only, which is fast.
"""
import json

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("matplotlib")

from src.analysis.common import SCORE_KEYS  # noqa: E402
from src.analysis.reproduce import FULL_RUN, RANDOM_RUNS, REPORTS, reproduce  # noqa: E402
from src.analysis.runs import load_legacy_full, suite_report  # noqa: E402


def test_committed_analyses_are_reproduced(tmp_path):
    rows = reproduce(tmp_path, figures=False)
    assert {r[0] for r in rows} == set(REPORTS)
    bad = [r for r in rows if r[2] not in ("identical", "rounding", "not generated")]
    assert not bad, bad
    # only the U0 test-family numbers may differ, and only in the last digit (CPU / numpy rounding)
    assert all(r[0].startswith("u0_test") for r in rows if r[2] == "rounding")
    assert [r[1] for r in rows if r[2] == "not generated"] == ["ANALYSIS_FINDINGS.md"]  # written by hand


def make_suite(root, runs: dict, with_u0: bool = True):
    """A run_suite.sh directory whose runs predict like the given legacy predictions."""
    from src.data import REPO_ROOT, load_dataset
    from src.evaluate import evaluate_predictions
    from src.objective import EnergyCalibration

    metrics, _, legacy, log = load_legacy_full(FULL_RUN)
    frames = load_dataset("checkpoint_val")
    calibration = EnergyCalibration.load(REPO_ROOT / "configs/calibration_u0_train.json")

    def write(path, pred, objective):
        path.mkdir(parents=True)
        forces = np.split(pred["forces"], pred["offsets"][1:-1])
        m = evaluate_predictions(frames, pred["energy"], forces, calibration)
        m.update(normalized_objective=objective, adapter_metadata={"step": 24750})
        (path / "metrics.json").write_text(json.dumps(m))
        np.savez(path / "checkpoint_val_predictions.npz", **pred)

    names = (["U0"] if with_u0 else []) + list(runs)
    if with_u0:
        write(root / "U0/eval_checkpoint_val", legacy["U0"], metrics["models"]["U0"]["normalized_objective"])
    for name, source in runs.items():
        write(root / name / "eval_checkpoint_val", legacy[source], metrics["models"][source]["normalized_objective"])
        (root / name / "training.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
        (root / name / "provenance.json").write_text(json.dumps(
            {"groups": ["R_early", "A_late"], "trainable_params": 71680, "seed": 41}))
    (root / "runs.txt").write_text("# test suite\n" + "".join(f"{n}  --groups all\n" for n in names if n != "U0"))
    return metrics


def test_suite_report_scores_match_the_legacy_evaluation(tmp_path):
    metrics = make_suite(tmp_path / "suite", {"FA-JOINT": "Full_LoRA"})
    rows = suite_report([tmp_path / "suite"], tmp_path / "out", full_dir=FULL_RUN, random_dir=RANDOM_RUNS)
    assert [r["run"] for r in rows] == ["FA-JOINT"] + [f"random_0{k}" for k in range(1, 6)]
    for key in SCORE_KEYS:  # src.evaluate on the Full LoRA predictions = the Full LoRA evaluation
        assert rows[0][key] == pytest.approx(metrics["models"]["Full_LoRA"][key], rel=1e-9)
    assert rows[0]["best_step"] == 24750 and rows[0]["groups"] == "R_early,A_late"
    for name in ("01_validation_curves.png", "04_energy_parity.png", "per_configuration.csv", "run_metrics.csv",
                 "summary.json", "ANALYSIS.md"):
        assert (tmp_path / "out" / name).exists()
    header = (tmp_path / "out/per_configuration.csv").read_text().splitlines()[0]
    assert header.startswith("source_index,n_H,DFT_energy_eV,U0_energy_residual_eV")
    assert "FA-JOINT_H_force_MAE" in header and "random_05_H_force_MAE" in header


def test_suite_full_lora_run_is_the_reference(tmp_path):
    make_suite(tmp_path / "suite", {"Full_LoRA": "Full_LoRA", "FA-JOINT": "Full_LoRA"})
    rows = suite_report([tmp_path / "suite"], tmp_path / "out", figures=False)
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert [r["run"] for r in rows] == ["Full_LoRA", "FA-JOINT"] and set(summary["references"]) == {"U0", "Full_LoRA"}
    with pytest.raises(ValueError, match="Full_LoRA"):
        suite_report([tmp_path / "suite"], tmp_path / "out2", full_dir=FULL_RUN, figures=False)
    make_suite(tmp_path / "no_u0", {"FA-JOINT": "Full_LoRA"}, with_u0=False)
    with pytest.raises(ValueError, match="U0"):
        suite_report([tmp_path / "no_u0"], tmp_path / "out3", figures=False)
