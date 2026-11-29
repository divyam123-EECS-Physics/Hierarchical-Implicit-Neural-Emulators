#!/usr/bin/env python3
"""Plots and the regime table for the kf=5 Fourier-shell run."""

from __future__ import annotations

import csv
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, SymLogNorm

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "eval"
for entry in (_REPO, _EVAL):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from energy_metric import EnergyMetric
from fourier_channel_shells import BANDS, reduce_bands

IMG = 256
COARSE = 32
FIRST_EXIT = 56127
LAST_ENTRY = 65815
FORCING_K = 5
# Jacobian blocks, not the P/Q projectors. A=∂u/∂u, B=∂u/∂z, C=∂z/∂u, K=∂z/∂z.
GROUPS = (
    (
        "A",
        "fine",
        (
            ("E_self", r"$E_k(Ae)$", False),
            ("E_cross", r"$E_k(B\eta)$", False),
            ("I_sx", r"$I_k(Ae,B\eta)$", True),
            ("cos", r"$\cos_k(Ae,B\eta)$", False),
            ("cancellation", r"$-I_k(Ae,B\eta)/(E_k(Ae)+E_k(B\eta))$", True),
            ("delta_E", r"$E_k(B\eta)+I_k(Ae,B\eta)$", True),
            ("R", r"$E_k(Ae+B\eta)/E_k(Ae)$", False),
        ),
        (
            ("L_self", r"$I_k(u_{n+1},Ae)$", True),
            ("L_cross", r"$I_k(u_{n+1},B\eta)$", True),
            ("E_self", r"$E_k(Ae)$", False),
            ("E_cross", r"$E_k(B\eta)$", False),
            ("I_sx", r"$I_k(Ae,B\eta)$", True),
            ("delta_signed", r"$I_k(u_{n+1},B\eta)+E_k(B\eta)+I_k(Ae,B\eta)$", True),
        ),
        (r"$E_k(Ae)$", r"$E_k(B\eta)$"),
    ),
    (
        "B",
        "coarse",
        (
            ("E_self", r"$E_k(K\eta)$", False),
            ("E_cross", r"$E_k(Ce)$", False),
            ("I_sx", r"$I_k(K\eta,Ce)$", True),
            ("cos", r"$\cos_k(K\eta,Ce)$", False),
            ("cancellation", r"$-I_k(K\eta,Ce)/(E_k(K\eta)+E_k(Ce))$", True),
            ("delta_E", r"$E_k(Ce)+I_k(K\eta,Ce)$", True),
            ("R", r"$E_k(K\eta+Ce)/E_k(K\eta)$", False),
        ),
        (
            ("L_self", r"$I_k(Du_{n+2},K\eta)$", True),
            ("L_cross", r"$I_k(Du_{n+2},Ce)$", True),
            ("E_self", r"$E_k(K\eta)$", False),
            ("E_cross", r"$E_k(Ce)$", False),
            ("I_sx", r"$I_k(K\eta,Ce)$", True),
            ("delta_signed", r"$I_k(Du_{n+2},Ce)+E_k(Ce)+I_k(K\eta,Ce)$", True),
        ),
        (r"$E_k(K\eta)$", r"$E_k(Ce)$"),
    ),
)
VIEWS = (
    ("full", "every 100 leads", lambda lead: (lead % 100) == 0),
    ("zoom", "instability window", lambda lead: (lead >= 54120) & (lead <= 67000) & ((lead % 10) == 0)),
)
REGIMES = (
    ("before", 10000, 56126, 100),
    ("inside", 56127, 65815, 10),
    ("after", 65816, 75000, 100),
)


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as blob:
        return {key: np.array(blob[key]) for key in blob.files}


def _marks(ax) -> None:
    ax.axvline(FIRST_EXIT, color="C3", lw=0.9, label="first exit 56127")
    ax.axvline(LAST_ENTRY, color="C2", lw=0.9, label="last entry 65815")


def _norm(values: np.ndarray, signed: bool, cosine: bool, ratio: bool):
    finite = values[np.isfinite(values)]
    if cosine:
        return Normalize(vmin=-1.0, vmax=1.0)
    if finite.size == 0:
        return Normalize(vmin=-1.0, vmax=1.0)
    if ratio:
        positive = finite[finite > 0.0]
        if positive.size == 0:
            return Normalize(vmin=-1.0, vmax=1.0)
        span = np.percentile(np.abs(np.log10(positive)), 98)
        span = max(float(span), 0.1)
        return Normalize(vmin=-span, vmax=span)
    limit = max(float(np.percentile(np.abs(finite), 98)), 1e-12)
    if signed:
        return SymLogNorm(linthresh=limit / 50.0, vmin=-limit, vmax=limit)
    return Normalize(vmin=0.0, vmax=limit)


def _heatmap(path: Path, lead: np.ndarray, values: np.ndarray, k: np.ndarray, title: str, signed: bool, cosine: bool, ratio: bool) -> None:
    shown = np.log10(values) if ratio else values
    shown = np.where(np.isfinite(values) & ((values > 0.0) | ~ratio), shown, np.nan)
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    mesh = np.ma.masked_invalid(shown.T)
    image = ax.imshow(
        mesh,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="coolwarm" if signed or cosine or ratio else "viridis",
        norm=_norm(shown, signed, cosine, ratio),
        extent=(float(lead[0]), float(lead[-1]), float(k[0]) - 0.5, float(k[-1]) + 0.5),
    )
    ax.axhline(FORCING_K, color="k", lw=0.7, ls="--")
    _marks(ax)
    ax.set_xlabel("arrival lead")
    ax.set_ylabel("Fourier shell")
    ax.set_title(title + (", log10" if ratio else ""))
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _smooth(values: np.ndarray, window: int = 5) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=np.float64)
    kernel = np.ones(window, dtype=np.float64)
    finite = np.isfinite(values).astype(np.float64)
    total = np.convolve(np.where(np.isfinite(values), values, 0.0), kernel, mode="same")
    count = np.convolve(finite, kernel, mode="same")
    ok = count > 0.0
    out[ok] = total[ok] / count[ok]
    return out


def _band_matrix(metric: EnergyMetric, bundle: dict[str, np.ndarray], grid: str, mask: np.ndarray) -> dict[str, np.ndarray]:
    available = bundle["fine_count"] > 0 if grid == "fine" else bundle["coarse_count"] > 0
    if grid == "coarse":
        available = available.copy()
        available[metric.n_shells :] = False
        available = available[: metric.n_shells]
    names = [name for name, _lo, _hi in BANDS]
    columns = {name: [] for name in names}
    leads = bundle["arrival_lead"][mask]
    index = np.flatnonzero(mask)
    for row in index:
        shells = {
            key: bundle[f"{grid}_{key}"][row][: metric.n_shells]
            for key in ("I_self", "I_cross", "I_sx", "E_self", "E_cross", "E_sum")
        }
        reduced = reduce_bands(metric, shells, available[: metric.n_shells], relative=False)
        for name in names:
            columns[name].append(reduced[name])
    return {"lead": leads, "rows": columns}


def _series(path: Path, lead: np.ndarray, columns: dict, key: str, title: str, ylabel: str, smooth: bool) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    for name, rows in columns.items():
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        ax.plot(lead, values, lw=0.7, alpha=0.35 if smooth else 0.9, label=name)
        if smooth:
            ax.plot(lead, _smooth(values), lw=1.3)
    _marks(ax)
    ax.set_xlabel("arrival lead")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=4, frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _spectrum(path: Path, k: np.ndarray, bundle: dict, grid: str, mask: np.ndarray, title: str, self_label: str, cross_label: str) -> None:
    metric_n = IMG if grid == "fine" else COARSE
    self_energy = bundle[f"{grid}_E_self"][mask][:, :metric_n]
    cross_energy = bundle[f"{grid}_E_cross"][mask][:, :metric_n]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.plot(k[:metric_n], np.nanmean(self_energy, axis=0), label=self_label)
    ax.plot(k[:metric_n], np.nanmean(cross_energy, axis=0), label=cross_label)
    ax.axvline(FORCING_K, color="k", lw=0.7, ls="--", label="forcing k=5")
    ax.set_xlabel("Fourier shell")
    ax.set_ylabel("time-averaged energy")
    ax.set_title(title)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _regime_rows(bundle: dict[str, np.ndarray]) -> list[dict]:
    metrics = {"fine": EnergyMetric(IMG, IMG), "coarse": EnergyMetric(COARSE, COARSE)}
    rows = []
    for regime, lo, hi, stride in REGIMES:
        for grid, metric in metrics.items():
            available = bundle["fine_count"] > 0 if grid == "fine" else bundle["coarse_count"][: metric.n_shells] > 0
            if grid == "fine":
                available = available[: metric.n_shells]
            lead = bundle["arrival_lead"]
            chosen = (lead >= lo) & (lead <= hi) & (((lead - 1) % stride) == 0)
            if not np.any(chosen):
                continue
            collected: dict[str, list] = {}
            total_self = 0.0
            for row in np.flatnonzero(chosen):
                shells = {
                    key: bundle[f"{grid}_{key}"][row][: metric.n_shells]
                    for key in ("I_self", "I_cross", "I_sx", "E_self", "E_cross", "E_sum")
                }
                total_self += float(np.nansum(shells["E_self"]))
                reduced = reduce_bands(metric, shells, available, relative=False)
                relative = reduce_bands(metric, shells, available, relative=True)
                for kind, table in (("physical", reduced), ("relative", relative)):
                    for name, values in table.items():
                        collected.setdefault((kind, name), []).append(values)
            for (kind, name), samples in collected.items():
                i_ss = np.asarray([item["I_self"] for item in samples], dtype=np.float64)
                i_xx = np.asarray([item["I_cross"] for item in samples], dtype=np.float64)
                i_sx = np.asarray([item["I_sx"] for item in samples], dtype=np.float64)
                e_s = np.asarray([item["E_self"] for item in samples], dtype=np.float64)
                e_x = np.asarray([item["E_cross"] for item in samples], dtype=np.float64)
                e_sum = np.asarray([item["E_sum"] for item in samples], dtype=np.float64)
                valid = np.isfinite(i_ss) & np.isfinite(i_xx) & np.isfinite(i_sx) & ((e_s + e_x) > 0.0)
                cos = np.nan
                cancel = np.nan
                if np.any(valid):
                    cos = float(np.sum(i_sx[valid]) / np.sqrt(np.sum(i_ss[valid]) * np.sum(i_xx[valid]))) if np.sum(i_ss[valid]) > 0 and np.sum(i_xx[valid]) > 0 else np.nan
                    cancel = float(-np.sum(i_sx[valid]) / (np.sum(e_s[valid]) + np.sum(e_x[valid])))
                self_sum = float(np.nansum(e_s))
                rows.append(
                    {
                        "regime": regime,
                        "grid": grid,
                        "coordinates": kind,
                        "band": name,
                        "n": int(np.count_nonzero(valid)),
                        "mean_self": float(np.nanmean(e_s)),
                        "median_self": float(np.nanmedian(e_s)),
                        "mean_cross": float(np.nanmean(e_x)),
                        "median_cross": float(np.nanmedian(e_x)),
                        "mean_interaction": float(np.nanmean(i_sx)),
                        "mean_abs_interaction": float(np.nanmean(np.abs(i_sx))),
                        "cosine": cos,
                        "cancellation": cancel,
                        "fraction_destructive": float(np.mean(i_sx[valid] < 0.0)) if np.any(valid) else np.nan,
                        "fraction_energy_reduced": float(np.mean(e_sum[valid] < e_s[valid])) if np.any(valid) else np.nan,
                        "energy_ratio": float(np.nansum(e_sum) / self_sum) if self_sum > 0.0 else np.nan,
                        "self_energy_fraction": float(self_sum / total_self) if total_self > 0.0 else np.nan,
                    }
                )
    return rows


def _report(rows: list[dict], path: Path) -> None:
    names = {name for name, _lo, _hi in BANDS}
    inside = [
        row for row in rows
        if row["regime"] == "inside" and row["grid"] == "fine" and row["coordinates"] == "physical" and row["band"] in names
    ]
    lines = [
        "# Fourier-shell interference, kf=5 stem 96085",
        "",
        "The Jacobian is the model step at the ground-truth state `(u_n, D u_{n+1})`. The direction is the free-rollout error. These are realized-error interference diagnostics. They do not show that the cross channel caused the return to the energy band, and they do not measure transfer between input and output shells.",
        "",
        "Inside the instability, on the fine grid, every physical band has a negative cancellation and an energy ratio above 1. The cross channel adds perturbation energy. It does not cancel the self channel in aggregate.",
        "",
        "Fine-grid physical bands inside 56127–65815, largest share of self energy first:",
        "",
    ]
    for row in sorted(inside, key=lambda item: item["self_energy_fraction"], reverse=True):
        lines.append(
            f"- `{row['band']}`: self-energy share {row['self_energy_fraction']:.3f}, "
            f"cosine {row['cosine']:.3f}, cancellation {row['cancellation']:.3f}, "
            f"energy ratio {row['energy_ratio']:.3f}, fraction of samples with R<1 {row['fraction_energy_reduced']:.3f}."
        )
    lines.extend(
        [
            "",
            "The 1–3 band holds most of the fine self-channel energy and has the strongest constructive alignment. The forcing band 4–5 has the same sign. No sampled lead in this window has R<1 in these bands.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def plot_case(npz_path: Path, plot_dir: Path, zip_path: Path) -> None:
    bundle = _load(npz_path)
    plot_dir.mkdir(parents=True, exist_ok=True)
    k = bundle["shell_k"]
    fine_metric = EnergyMetric(IMG, IMG)
    coarse_metric = EnergyMetric(COARSE, COARSE)
    metrics = {"fine": fine_metric, "coarse": coarse_metric}
    names = []
    for prefix, grid, heat, signed_rows, spectrum_labels in GROUPS:
        metric = metrics[grid]
        n_shell = metric.n_shells
        shells = k[:n_shell]
        for view, view_label, select in VIEWS:
            mask = select(bundle["input_lead"])
            lead = bundle["arrival_lead"][mask]
            for key, title, signed in heat:
                values = bundle[f"{grid}_{key}"][mask][:, :n_shell]
                filename = f"{prefix}_{key}_{view}.png"
                _heatmap(
                    plot_dir / filename,
                    lead,
                    values,
                    shells,
                    f"{title}, {view_label}",
                    signed=signed,
                    cosine=key == "cos",
                    ratio=key == "R",
                )
                names.append(filename)
            for key, title, signed in signed_rows:
                values = bundle[f"{grid}_{key}"][mask][:, :n_shell]
                filename = f"E_{prefix}_{key}_{view}.png"
                _heatmap(
                    plot_dir / filename,
                    lead,
                    values,
                    shells,
                    f"{title}, {view_label}",
                    signed=signed,
                    cosine=False,
                    ratio=False,
                )
                names.append(filename)
            bands = _band_matrix(metric, bundle, grid, mask)
            reduced_key = {
                "E_self": "E_self",
                "E_cross": "E_cross",
                "I_sx": "I_sx",
                "cos": "cos",
                "cancellation": "cancellation",
                "delta_E": "delta_E",
                "R": "R",
            }
            for key, title, _signed in heat:
                filename = f"{prefix}_band_{key}_{view}.png"
                _series(
                    plot_dir / filename,
                    bands["lead"],
                    bands["rows"],
                    reduced_key[key],
                    f"{title}, {view_label}",
                    title,
                    smooth=view == "zoom",
                )
                names.append(filename)
            filename = f"{prefix}_spectrum_{view}.png"
            _spectrum(
                plot_dir / filename,
                shells,
                bundle,
                grid,
                mask,
                f"{spectrum_labels[0]} and {spectrum_labels[1]}, {view_label}",
                spectrum_labels[0],
                spectrum_labels[1],
            )
            names.append(filename)
    rows = [row for row in _regime_rows(bundle) if row["n"] > 0 and np.isfinite(row["cancellation"])]
    csv_path = npz_path.parent / "comparison.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = npz_path.parent / "REPORT.md"
    _report(rows, report)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(plot_dir / name, name)
        archive.write(csv_path, csv_path.name)
        archive.write(report, report.name)
    print(f"wrote {len(names)} plots and {zip_path}", flush=True)
