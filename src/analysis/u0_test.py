"""Analyses of the frozen U0 evaluation on all 1,035 test-family frames (experiments/u0_full_test).

They read only the stored predictions, labels and metrics; no model is run.
"""
from __future__ import annotations

import csv
import json
import shlex
from itertools import product
from pathlib import Path

import numpy as np

from .common import pyplot, save


def u0_test_report(results, out, figures: bool = True) -> dict:
    """experiments/u0_full_test/analysis: energy residuals by composition, force statistics and plots."""
    from ase.io import read

    results, out = Path(results), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frames = read(results / "test_full.extxyz", ":")
    with np.load(results / "test_predictions.npz") as q:
        e, force, indices = q["energy"].copy(), q["forces"].copy(), q["source_index"].copy()
    if not np.array_equal(indices, [int(x.info["source_index"]) for x in frames]):
        raise ValueError("Predictions are not in the order of test_full.extxyz")
    metrics = json.loads((results / "metrics.json").read_text())
    dft_e = np.array([x.get_potential_energy() for x in frames])
    dft_f = np.concatenate([x.get_forces(apply_constraint=False) for x in frames])
    z = np.concatenate([x.numbers for x in frames])
    species = np.array([x.get_chemical_formula() for x in frames])
    correction = np.array([metrics["energy_offsets_eV"][s] for s in species])
    raw = e - dft_e
    aligned = raw - correction
    stats = {}
    for label in ["Cu54", "H2Cu54"]:
        mask = species == label
        stats[label] = {"n": int(mask.sum()), "raw_mean_signed_error": float(np.mean(raw[mask])),
                        "raw_mae": float(np.mean(abs(raw[mask]))),
                        "aligned_mean_signed_error": float(np.mean(aligned[mask])),
                        "aligned_mae": float(np.mean(abs(aligned[mask])))}
    for label, mask in [("H", z == 1), ("Cu", z == 29)]:
        err = (force[mask] - dft_f[mask]).ravel()
        stats[label + "_force"] = {"mae": float(np.mean(abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
                                   "p90_abs_error": float(np.percentile(abs(err), 90)),
                                   "p99_abs_error": float(np.percentile(abs(err), 99)),
                                   "max_abs_error": float(np.max(abs(err)))}
    (out / "analysis_statistics.json").write_text(json.dumps(stats, indent=2) + "\n")
    if not figures:
        return stats

    plt = pyplot()
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
        for ax, values, title in [(axes[0], raw, "Raw energy error"), (axes[1], aligned, "Aligned energy error")]:
            for comp, col in [("Cu54", "#3172a6"), ("H2Cu54", "#e17b38")]:
                ax.hist(values[species == comp], bins=45, alpha=.58, label=f"{comp} (n={sum(species == comp)})",
                        color=col)
            ax.axvline(0, color="black", lw=1)
            ax.set(xlabel="U0 − DFT energy (eV/configuration)", ylabel="Configurations", title=title)
            ax.legend(fontsize=9)
        fig.suptitle("Frozen U0 — energy residuals on 1,035 test-family configurations")
        save(fig, out, "01_energy_residuals.png", dpi=190, tight=False)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
        for ax, (label, mask, col) in zip(axes, [("H", z == 1, "#db762f"), ("Cu", z == 29, "#2472a5")]):
            x, y = dft_f[mask].ravel(), force[mask].ravel()
            bounds = [min(x.min(), y.min()), max(x.max(), y.max())]
            if label == "Cu":
                im = ax.hexbin(x, y, gridsize=65, mincnt=1, bins="log", cmap="Blues")
                fig.colorbar(im, ax=ax, label="Component count (log color)")
            else:
                ax.scatter(x, y, s=7, color=col, alpha=.38, rasterized=True)
            ax.plot(bounds, bounds, color="#333", lw=1, ls="--")
            ax.set(xlabel="DFT force (eV/Å)", ylabel="U0 predicted force (eV/Å)",
                   title=f"{label} force components · MAE {stats[label + '_force']['mae']:.4f} eV/Å")
        fig.suptitle("Force parity — dashed line indicates agreement")
        save(fig, out, "02_force_parity.png", dpi=190, tight=False)

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), layout="constrained")
        for ax, (label, mask, col) in zip(axes, [("H", z == 1, "#db762f"), ("Cu", z == 29, "#2472a5")]):
            err = np.abs((force[mask] - dft_f[mask]).ravel())
            x = np.sort(err)
            ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=col, lw=2)
            ax.axhline(.9, color="#777", lw=.8, ls="--")
            ax.axvline(np.percentile(err, 90), color="#777", lw=.8, ls="--")
            ax.set(xlim=(0, np.quantile(err, .995)), ylim=(0, 1.02), xlabel="Absolute force component error (eV/Å)",
                   ylabel="Fraction of components", title=f"{label} · 90th percentile {np.percentile(err, 90):.4f} eV/Å")
            ax.grid(alpha=.2)
        fig.suptitle("Cumulative force errors · x-axis limited at 99.5th percentile")
        save(fig, out, "03_force_error_distribution.png", dpi=190, tight=False)
    return stats


# --- per-configuration matching analysis -------------------------------------------------------

def _load_xyz(path):
    """The pinned Cu/H export's extxyz (Properties=species:S:1:pos:R:3:forces:R:3), with cell and pbc."""
    frames = []
    with open(path, encoding="utf-8") as fh:
        while True:
            first = fh.readline()
            if not first:
                break
            n = int(first.strip())
            header = {}
            for token in shlex.split(fh.readline()):
                if "=" in token:
                    key, value = token.split("=", 1)
                    header[key] = value
            if header.get("Properties") != "species:S:1:pos:R:3:forces:R:3":
                raise ValueError(f"Unsupported EXTXYZ Properties layout: {header.get('Properties')}")
            symbols, coords, forces = [], [], []
            for _ in range(n):
                fields = fh.readline().split()
                symbols.append(fields[0])
                coords.append([float(x) for x in fields[1:4]])
                forces.append([float(x) for x in fields[4:7]])
            frames.append({"source_index": int(header["source_index"]), "symbols": np.asarray(symbols),
                           "coords": np.asarray(coords), "forces": np.asarray(forces),
                           "energy": float(header["energy"]),
                           "cell": np.asarray([float(x) for x in header["Lattice"].split()]).reshape(3, 3),
                           "pbc": tuple(s.upper() == "T" for s in header["pbc"].split())})
    return frames


def _distance_pbc(a, b, cell, pbc) -> float:
    """Shortest image distance with a local 3x3x3 lattice-image search."""
    frac = (np.asarray(a) - np.asarray(b)) @ np.linalg.inv(cell)
    center = np.rint(frac)
    centers = [(-1, 0, 1) if periodic else (0,) for periodic in pbc]
    distances = []
    for shift in product(*centers):
        n = center * np.asarray(pbc, dtype=int) + np.asarray(shift)
        distances.append(np.linalg.norm((frac - n) @ cell))
    return float(min(distances))


def _parity(ax, actual, predicted, title, unit, density=False):
    if density:
        ax.hexbin(actual, predicted, gridsize=58, mincnt=1, bins="log", linewidths=0)
    else:
        ax.scatter(actual, predicted, s=14, alpha=0.55, rasterized=True)
    lo, hi = float(min(np.min(actual), np.min(predicted))), float(max(np.max(actual), np.max(predicted)))
    pad = 0.04 * (hi - lo) if hi > lo else 1.0
    lo, hi = lo - pad, hi + pad
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"DFT ({unit})")
    ax.set_ylabel(f"UMA U0 ({unit})")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.13)


def u0_test_matching_report(results, out, figures: bool = True) -> dict:
    """experiments/u0_full_test/Matching_Analysis: per-configuration errors, H geometry, relative energies."""
    from ase.geometry import find_mic

    results, out = Path(results), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frames = _load_xyz(results / "test_full.extxyz")
    with np.load(results / "test_predictions.npz") as pred:
        Euma, Fuma = pred["energy"].copy(), pred["forces"].copy()
        offsets, source_ids = pred["offsets"].copy(), pred["source_index"].copy()
    metrics = json.loads((results / "metrics.json").read_text())
    n = len(frames)
    if not (n == len(Euma) == len(source_ids) == int(metrics["n_configurations"])
            and np.array_equal(source_ids, [f["source_index"] for f in frames])
            and np.array_equal(offsets, np.r_[0, np.cumsum([len(f["symbols"]) for f in frames])])
            and len(Fuma) == int(offsets[-1])):
        raise ValueError("Predictions do not match test_full.extxyz")

    E_dft = np.array([f["energy"] for f in frames])
    compositions = np.array(["H2Cu54" if np.count_nonzero(f["symbols"] == "H") == 2 else "Cu54" for f in frames])
    offset_train = np.array([metrics["energy_offsets_eV"][s] for s in compositions])
    Ealigned = Euma - offset_train
    residual = Euma - E_dft
    residual_aligned = Ealigned - E_dft

    h_err, cu_err, hh, hcu = [], [], [], []
    hdf, hpr, cdf, cpr = [], [], [], []
    rows = []
    for i, frame in enumerate(frames):
        lo, hi = offsets[i:i + 2]
        F_ref, F_pred = frame["forces"], Fuma[lo:hi]
        mask_h = frame["symbols"] == "H"
        if not np.array_equal(frame["symbols"][~mask_h], np.repeat("Cu", np.count_nonzero(~mask_h))):
            raise ValueError("Unexpected non-Cu/non-H species")
        df = F_pred - F_ref
        cu_err_i = float(np.mean(np.abs(df[~mask_h])))
        cu_rmse_i = float(np.sqrt(np.mean(df[~mask_h] ** 2)))
        cdf.extend(F_ref[~mask_h].ravel())
        cpr.extend(F_pred[~mask_h].ravel())
        cu_err.append(cu_err_i)
        if mask_h.any():
            h_err_i = float(np.mean(np.abs(df[mask_h])))
            h_rmse_i = float(np.sqrt(np.mean(df[mask_h] ** 2)))
            hdf.extend(F_ref[mask_h].ravel())
            hpr.extend(F_pred[mask_h].ravel())
            h_coords, cu_coords = frame["coords"][mask_h], frame["coords"][~mask_h]
            d_hh = _distance_pbc(h_coords[0], h_coords[1], frame["cell"], frame["pbc"])
            _, distances = find_mic((h_coords[:, None, :] - cu_coords[None, :, :]).reshape(-1, 3), frame["cell"],
                                    pbc=frame["pbc"])
            d_hcu = float(np.min(distances))
        else:
            h_err_i = h_rmse_i = d_hh = d_hcu = float("nan")
        h_err.append(h_err_i)
        hh.append(d_hh)
        hcu.append(d_hcu)
        rows.append({"source_index": int(frame["source_index"]), "composition": str(compositions[i]),
                     "E_DFT_eV": E_dft[i], "E_UMA_eV": Euma[i], "energy_residual_raw_eV": residual[i],
                     "energy_residual_train_aligned_eV": residual_aligned[i], "H_force_MAE_eV_per_A": h_err_i,
                     "H_force_RMSE_eV_per_A": h_rmse_i, "Cu_force_MAE_eV_per_A": cu_err_i,
                     "Cu_force_RMSE_eV_per_A": cu_rmse_i, "H_H_distance_A": d_hh, "nearest_H_Cu_distance_A": d_hcu})
    h_err, cu_err, hh, hcu = map(np.asarray, (h_err, cu_err, hh, hcu))
    hf = np.isfinite(h_err)
    hdf, hpr, cdf, cpr = map(np.asarray, (hdf, hpr, cdf, cpr))
    for mine, key in [(np.mean(np.abs(hdf - hpr)), metrics["forces"]["H"]["mae_eV_per_A"]),
                      (np.mean(np.abs(cdf - cpr)), metrics["forces"]["Cu"]["mae_eV_per_A"]),
                      (np.mean(np.abs(residual)), metrics["raw_energy_mae_eV_per_configuration"]),
                      (np.mean(np.abs(residual_aligned)),
                       metrics["train_offset_aligned_energy_mae_eV_per_configuration"])]:
        if not np.isclose(mine, key, rtol=1e-7):
            raise ValueError(f"Recomputed metric {mine} differs from metrics.json {key}")

    with open(out / "per_configuration.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    bins, bin_labels = [0, 0.9, 1.6, np.inf], ["<0.9", "0.9–1.6", "≥1.6"]
    bin_means, counts = [], []
    for x, y in zip(bins[:-1], bins[1:]):
        use = hf & (hh >= x) & (hh < y)
        bin_means.append(np.mean(h_err[use]) if use.any() else np.nan)
        counts.append(int(use.sum()))
    pairs = {}
    for s in ("H2Cu54", "Cu54"):
        sel = compositions == s
        ref, pre = E_dft[sel], Euma[sel]
        ids = np.triu_indices(len(ref), 1)
        pairs[s] = ((ref[None, :] - ref[:, None])[ids], (pre[None, :] - pre[:, None])[ids])

    if figures:
        _matching_figures(out, frames, compositions, E_dft, Euma, Ealigned, residual, residual_aligned,
                          (hdf, hpr, cdf, cpr), h_err, cu_err, hf, hh, hcu, bin_labels, bin_means, counts, pairs, n)

    summary = {
        "evaluation_split": metrics["split"],
        "n_configurations": n,
        "H_containing_frames": int(hf.sum()),
        "Cu_only_frames": int((~hf).sum()),
        "raw_total_energy_mae_eV_per_config": float(np.mean(np.abs(residual))),
        "train_aligned_total_energy_mae_eV_per_config": float(np.mean(np.abs(residual_aligned))),
        "force_H_component_mae_eV_per_A": float(np.mean(np.abs(hdf - hpr))),
        "force_Cu_component_mae_eV_per_A": float(np.mean(np.abs(cdf - cpr))),
        "H_force_mae_per_frame_median": float(np.median(h_err[hf])),
        "H_force_mae_per_frame_p90": float(np.percentile(h_err[hf], 90)),
        "H_force_mae_top10_share_of_total_H_error": float(np.sum(np.sort(h_err[hf])[-10:]) / np.sum(h_err[hf])),
        "H_H_distance_vs_H_mae_pearson": float(np.corrcoef(hh[hf], h_err[hf])[0, 1]),
        "H_Cu_distance_vs_H_mae_pearson": float(np.corrcoef(hcu[hf], h_err[hf])[0, 1]),
        "H_bond_distance_bins_A": {lab: {"n": c, "mean_H_component_mae_eV_per_A": float(v)}
                                   for lab, c, v in zip(bin_labels, counts, bin_means)},
        "composition": {},
        "relative_energy_definition": "All unordered pairs of distinct test-family configurations WITHIN each "
                                      "composition, ΔE=E_B-E_A; pairs share configurations and are NOT independent "
                                      "observations",
        "geometry_definition": "H-H distance and closest H-Cu distance use minimum-image convention on the stored "
                               "periodic cell",
    }
    for s in ["H2Cu54", "Cu54"]:
        sel = compositions == s
        r, p = pairs[s]
        summary["composition"][s] = {
            "n": int(sel.sum()),
            "raw_E_MAE_eV": float(np.mean(np.abs(residual[sel]))),
            "aligned_E_MAE_eV": float(np.mean(np.abs(residual_aligned[sel]))),
            "raw_E_mean_signed_error_eV": float(np.mean(residual[sel])),
            "aligned_E_mean_signed_error_eV": float(np.mean(residual_aligned[sel])),
            "raw_E_residual_std_eV": float(np.std(residual[sel])),
            "pair_count": len(r),
            "pairwise_deltaE_MAE_eV": float(np.mean(np.abs(p - r))),
            "pairwise_deltaE_RMSE_eV": float(np.sqrt(np.mean((p - r) ** 2))),
            "pairwise_deltaE_pearson_correlation": float(np.corrcoef(r, p)[0, 1]),
        }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def _matching_figures(out, frames, compositions, E_dft, Euma, Ealigned, residual, residual_aligned, forces,
                      h_err, cu_err, hf, hh, hcu, bin_labels, bin_means, counts, pairs, n):
    plt = pyplot()
    hdf, hpr, cdf, cpr = forces

    def savefig(fig, name):
        save(fig, out, name, dpi=210)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), layout="constrained")
    for s in ["H2Cu54", "Cu54"]:
        sel = compositions == s
        axes[0].scatter(E_dft[sel], Euma[sel], s=25, alpha=0.7, label=f"{s} (n={sel.sum()})")
        axes[1].scatter(E_dft[sel], Ealigned[sel], s=25, alpha=0.7, label=s)
        axes[2].scatter(np.repeat(s, sel.sum()), residual[sel], s=21, alpha=.6)
        axes[2].scatter(np.repeat(s + " aligned", sel.sum()), residual_aligned[sel], s=21, alpha=.6)
    for ax, predx, title in [(axes[0], Euma, "Raw UMA energy"), (axes[1], Ealigned, "Training-offset-aligned UMA energy")]:
        lo, hi = min(E_dft.min(), predx.min()), max(E_dft.max(), predx.max())
        pad = .035 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1)
        ax.set(xlim=(lo - pad, hi + pad), ylim=(lo - pad, hi + pad), xlabel="DFT energy (eV)", ylabel="UMA energy (eV)",
               title=title)
        ax.legend(fontsize=8)
        ax.grid(alpha=.13)
    axes[2].axhline(0, color="k", ls="--", lw=1)
    axes[2].set(title="Signed energy residual (UMA - DFT)", ylabel="Residual (eV)")
    axes[2].tick_params(axis="x", labelrotation=40, labelsize=8)
    axes[2].grid(alpha=.13)
    savefig(fig, "01_energy_parity.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.15), layout="constrained")
    _parity(axes[0], hdf, hpr, f"H Cartesian forces | MAE {np.mean(abs(hdf - hpr)):.4f} eV/Å", "eV/Å")
    _parity(axes[1], cdf, cpr, f"Cu Cartesian forces | MAE {np.mean(abs(cdf - cpr)):.4f} eV/Å", "eV/Å", density=True)
    savefig(fig, "02_force_parity.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    axes[0].hist(h_err[hf], bins=17, alpha=.7, label=f"H ({int(hf.sum())} frames)")
    axes[0].hist(cu_err, bins=17, alpha=.7, label=f"Cu ({n} frames)")
    axes[0].set(xlabel="Per-frame component force MAE (eV/Å)", ylabel="Count", title="Force MAE distributions")
    axes[0].legend(fontsize=9)
    s = np.sort(h_err[hf])
    axes[1].scatter(np.arange(1, len(s) + 1), s, s=20)
    axes[1].axhline(np.mean(s), ls="--", color="k", lw=1, label=f"Mean {np.mean(s):.4f}")
    axes[1].set(title="H force MAE, sorted by configuration", xlabel="Sorted H-containing configuration",
                ylabel="H MAE (eV/Å)")
    axes[1].legend(fontsize=9)
    top = np.argsort(-h_err[hf])[:10]
    idx = np.where(hf)[0][top]
    axes[2].barh([str(frames[i]["source_index"]) for i in idx[::-1]], h_err[idx[::-1]])
    axes[2].set(title="Largest H force-error configurations", xlabel="H force MAE (eV/Å)",
                ylabel="Original source index")
    for ax in axes:
        ax.grid(alpha=.13)
    savefig(fig, "03_force_outliers.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    axes[0].scatter(hh[hf], h_err[hf], alpha=.7, s=28)
    axes[0].set(xlabel="H–H minimum-image distance (Å)", ylabel="H force MAE (eV/Å)",
                title="Force error vs H–H separation")
    axes[1].scatter(hcu[hf], h_err[hf], alpha=.7, s=28)
    axes[1].set(xlabel="Closest H–Cu distance (Å)", ylabel="H force MAE (eV/Å)", title="Force error vs nearest Cu")
    axes[2].bar(bin_labels, bin_means)
    for j, (v, nj) in enumerate(zip(bin_means, counts)):
        axes[2].text(j, v + .0006, f"n={nj}", ha="center", fontsize=9)
    axes[2].set(title="H force error by H–H distance bin", xlabel="H–H distance (Å)",
                ylabel="Mean H force MAE (eV/Å)")
    for ax in axes:
        ax.grid(alpha=.13)
    savefig(fig, "04_H_geometry_dependence.png")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), layout="constrained")
    for s in ("H2Cu54", "Cu54"):
        r, p = pairs[s]
        axes[0].scatter(r, p, s=2, alpha=.08, label=f"{s}: {len(r)} pairs", rasterized=True)
        axes[1].hist(p - r, bins=45, alpha=.60, label=f"{s}: MAE {np.mean(abs(p - r)):.3f} eV")
        axes[2].scatter(r, p - r, s=2, alpha=.08, label=s, rasterized=True)
    for ax in axes:
        ax.grid(alpha=.13)
    lo = min(min(r.min(), p.min()) for r, p in pairs.values())
    hi = max(max(r.max(), p.max()) for r, p in pairs.values())
    axes[0].plot([lo, hi], [lo, hi], "k--", lw=1)
    axes[0].set(xlabel="DFT ΔE(B−A) (eV)", ylabel="UMA ΔE(B−A) (eV)", title="Pairwise relative-energy parity")
    axes[0].legend(fontsize=8)
    axes[1].axvline(0, ls="--", color="k", lw=1)
    axes[1].set(xlabel="Error in ΔE (eV)", ylabel="Pair count", title="Error in relative energies")
    axes[1].legend(fontsize=8)
    axes[2].axhline(0, ls="--", color="k", lw=1)
    axes[2].set(xlabel="DFT ΔE(B−A) (eV)", ylabel="UMA ΔE − DFT ΔE (eV)", title="Pair error vs reference energy")
    savefig(fig, "05_relative_energy.png")
