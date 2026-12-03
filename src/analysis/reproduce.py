"""Regenerate the analyses committed under experiments/ and compare them with the committed files.

Text outputs must be identical, or equal up to floating-point rounding (a different CPU or
numpy can change the last digit of a sum). Figures are compared pixel by pixel when the
running matplotlib is the version that drew the committed figure (recorded in each PNG).
"""
from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path

from ..data import LEGACY_PREPARED_DIR, PREPARED_DIR, REPO_ROOT
from .runs import full_lora_report, preliminary_report, random_lora_report
from .u0_test import u0_test_matching_report, u0_test_report

FULL_RUN = REPO_ROOT / "experiments/full_lora/full_2250_12epochs/artifacts"
RANDOM_RUNS = REPO_ROOT / "experiments/random_lora"
U0_TEST = REPO_ROOT / "experiments/u0_full_test"
VAL = PREPARED_DIR / "val/structures.extxyz"

# name: (committed directory, regeneration into out)
REPORTS = {
    "full_lora": (FULL_RUN.parent / "analysis",
                  lambda out, figures: full_lora_report(FULL_RUN, VAL, out, figures=figures)),
    "random_lora": (RANDOM_RUNS / "analysis",
                    lambda out, figures: random_lora_report(RANDOM_RUNS, FULL_RUN, VAL, out, figures=figures)),
    "random_lora_preliminary": (REPO_ROOT / "experiments/random_lora_preliminary/analysis",
                                lambda out, figures: preliminary_report(
                                    REPO_ROOT / "experiments/random_lora_preliminary",
                                    LEGACY_PREPARED_DIR / "val/structures.extxyz", out, figures=figures)),
    "u0_test": (U0_TEST / "analysis", lambda out, figures: u0_test_report(U0_TEST, out, figures=figures)),
    "u0_test_matching": (U0_TEST / "Matching_Analysis",
                         lambda out, figures: u0_test_matching_report(U0_TEST, out, figures=figures)),
}
ROUNDING = 1e-12  # largest relative difference accepted as floating-point rounding


def _relative(a, b) -> float | None:
    """Largest relative difference of two JSON values; None if they differ in anything but numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return 0.0 if a == b else None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
            return 0.0
        return abs(a - b) / max(abs(a), abs(b))
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            return None
        parts = [_relative(a[k], b[k]) for k in a]
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return None
        parts = [_relative(x, y) for x, y in zip(a, b)]
    else:
        return 0.0 if a == b else None
    return None if None in parts else max(parts, default=0.0)


def _cells(text: str) -> list:
    def value(cell):
        try:
            return float(cell)
        except ValueError:
            return cell
    return [[value(c) for c in row] for row in csv.reader(io.StringIO(text))]


def compare_file(committed: Path, produced: Path) -> tuple[str, str]:
    """(status, detail): status is identical, rounding, skipped or DIFFERENT."""
    if committed.suffix == ".png":
        import matplotlib
        import matplotlib.image as mpimg
        import numpy as np
        from PIL import Image

        made_with = Image.open(committed).info.get("Software", "")
        if f"version{matplotlib.__version__}," not in made_with:
            return "skipped", f"drawn by {made_with.split(',')[0] or 'unknown'}, running matplotlib {matplotlib.__version__}"
        a, b = mpimg.imread(committed), mpimg.imread(produced)
        if a.shape != b.shape:
            return "DIFFERENT", f"size {a.shape} vs {b.shape}"
        n = int((np.abs(a - b).max(axis=-1) > 0).sum())
        return ("identical", "pixels") if n == 0 else ("DIFFERENT", f"{n} pixels differ")
    if committed.read_bytes() == produced.read_bytes():
        return "identical", "bytes"
    rel = None
    if committed.suffix == ".json":
        rel = _relative(json.loads(committed.read_text()), json.loads(produced.read_text()))
    elif committed.suffix == ".csv":
        rel = _relative(_cells(committed.read_text()), _cells(produced.read_text()))
    if rel is not None and rel <= ROUNDING:
        return "rounding", f"max relative difference {rel:.1e}"
    return "DIFFERENT", "content" if rel is None else f"max relative difference {rel:.1e}"


def reproduce(out, names=None, figures: bool = True) -> list[tuple[str, str, str, str]]:
    """Regenerate each report into out/<name> and compare it file by file with the committed one.

    Returns (report, file, status, detail) rows; committed files no report writes (written by
    hand, e.g. ANALYSIS_FINDINGS.md) are listed as "not generated".
    """
    out, rows = Path(out), []
    for name in names or REPORTS:
        committed, run = REPORTS[name]
        run(out / name, figures)
        produced = {p.name for p in (out / name).iterdir()}
        for path in sorted(committed.iterdir()):
            if path.suffix == ".py" or path.is_dir():
                continue
            if path.name not in produced:
                if path.suffix != ".png" or figures:
                    rows.append((name, path.name, "not generated", ""))
                continue
            rows.append((name, path.name, *compare_file(path, out / name / path.name)))
    return rows
