#!/usr/bin/env python3
"""Smoothed copies of the stem-96085 cosine series.

Reads the finished error-cosine archive. Does not recompute a rollout and does
not touch the three field-alignment cosines. Each cosine is a centered
NaN-aware moving mean at 201, 501, and 2001 leads. Every sheet is drawn twice:
the full horizon, and the instability window with a y-axis fit to that window.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = Path(__file__).resolve().parent
for _path in (_REPO, _EVAL):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import eval_l2_injection_cosines as inj
import eval_stem91620_forward_pq as pq

ROOT = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end/error_cosines")
SERIES = ROOT / "series.npz"
SUM_RHO = ROOT / "cos_sum_rho.npz"
OUT = ROOT / "smoothed_cosines.npz"
PLOT_DIR = ROOT / "smoothed_plots"
ZIP_PATH = Path("/global/homes/d/divyam/stem96085_cosine_smoothed.zip")
WINDOWS = (201, 501, 2001)
FIRST_EXIT = 56127
LAST_ENTRY = 65815
BAND_X = (52000, 70000)
N_TOTAL = 77336

SUM_RHO_ROWS = (
    ("cos_sum_rho", r"$\cos(\sum\epsilon^u,\rho)$", "cos_sum_rho.png"),
    ("cos_Psum_Prho", r"$\cos(P\sum\epsilon^u,P\rho)$", "cos_Psum_Prho.png"),
    ("cos_Qsum_Qrho", r"$\cos(Q\sum\epsilon^u,Q\rho)$", "cos_Qsum_Qrho.png"),
)
SHEETS = (
    ("injections", "injection cosines", inj.COS_ROWS),
    ("within_p", r"within $P$", pq.WITHIN_P),
    ("within_q", r"within $Q$", pq.WITHIN_Q),
    ("cross_pq", r"$P$ against $Q$", pq.CROSS),
    ("downsample", "downsampled fine field against the coarse list", pq.PART2),
    ("sum_rho", r"$\sum\epsilon^u$ against $\rho$", SUM_RHO_ROWS),
)


def moving_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Centered mean. Missing samples are left out of both the sum and the count."""
    series = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(series)
    kernel = np.ones(int(window), dtype=np.float64)
    total = np.convolve(np.where(finite, series, 0.0), kernel, mode="same")
    count = np.convolve(finite.astype(np.float64), kernel, mode="same")
    out = np.full(series.shape, np.nan, dtype=np.float64)
    ok = count > 0.0
    out[ok] = total[ok] / count[ok]
    return out


def load_series() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with np.load(SERIES) as stored:
        lead = np.asarray(stored["lead"], dtype=np.int64)
        data = {
            key: np.asarray(stored[key], dtype=np.float64)
            for key in stored.files
            if key.startswith("cos_")
        }
    with np.load(SUM_RHO) as stored:
        extra_lead = np.asarray(stored["lead"], dtype=np.int64)
        if extra_lead.shape != lead.shape or not np.array_equal(extra_lead, lead):
            raise RuntimeError("cos_sum_rho lead does not match series.npz")
        data["cos_sum_rho"] = np.asarray(stored["cos_sum_rho"], dtype=np.float64)
    if int(lead[1]) != 1 or int(lead[-1]) != N_TOTAL:
        raise RuntimeError(f"unexpected lead span {lead[1]}..{lead[-1]}")
    return lead, data


def smooth_all(data: dict[str, np.ndarray]) -> dict[tuple[str, int], np.ndarray]:
    smoothed: dict[tuple[str, int], np.ndarray] = {}
    for key, values in data.items():
        for window in WINDOWS:
            smoothed[(key, window)] = moving_mean(values, window)
    return smoothed


def save_smoothed(lead: np.ndarray, smoothed: dict[tuple[str, int], np.ndarray]) -> None:
    payload: dict[str, np.ndarray] = {"lead": lead, "windows": np.asarray(WINDOWS, dtype=np.int64)}
    for (key, window), values in smoothed.items():
        payload[f"{key}_w{window}"] = values
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **payload)
    print(f"wrote {OUT} ({len(smoothed)} series)", flush=True)


def _full_ylim(values: np.ndarray, lead: np.ndarray) -> tuple[float, float]:
    finite = values[(lead >= 1) & np.isfinite(values)]
    if finite.size == 0:
        return -1.05, 1.05
    lo, hi = np.percentile(finite, [1, 99])
    pad = 0.12 * max(float(hi - lo), 1e-3)
    lo = max(-1.05, float(lo - pad))
    hi = min(1.05, float(hi + pad))
    if hi - lo < 1e-4:
        mid = 0.5 * (lo + hi)
        lo = max(-1.05, mid - 5e-4)
        hi = min(1.05, mid + 5e-4)
    return lo, hi


def _band_ylim(values: np.ndarray, lead: np.ndarray) -> tuple[float, float]:
    finite = values[(lead >= FIRST_EXIT) & (lead <= LAST_ENTRY) & np.isfinite(values)]
    if finite.size == 0:
        return -1.05, 1.05
    lo = float(np.min(finite))
    hi = float(np.max(finite))
    pad = 0.12 * max(hi - lo, 1e-6)
    return lo - pad, hi + pad


def _mark(ax) -> None:
    ax.axvline(FIRST_EXIT, color="C3", lw=1.0, label="first exit 56127")
    ax.axvline(LAST_ENTRY, color="C2", lw=1.0, label="last entry 65815")


def draw_sheet(
    lead: np.ndarray,
    smoothed: dict[tuple[str, int], np.ndarray],
    rows: tuple,
    window: int,
    band: bool,
    title: str,
    name: str,
) -> None:
    if band:
        show = (lead >= BAND_X[0]) & (lead <= BAND_X[1])
        ylim_of = _band_ylim
    else:
        show = lead >= 1
        ylim_of = _full_ylim
    x = lead[show]
    fig, axes = plt.subplots(len(rows), 1, figsize=(11.2, 2.35 * len(rows)), sharex=True)
    if len(rows) == 1:
        axes = [axes]
    for ax, (key, label, _filename) in zip(axes, rows):
        if (key, window) not in smoothed:
            raise KeyError(key)
        y = smoothed[(key, window)]
        lo, hi = ylim_of(y, lead)
        ax.plot(x, y[show], color="C0", lw=0.9, label=label)
        ax.axhline(0.0, color="0.45", lw=0.5)
        _mark(ax)
        ax.set_ylim(lo, hi)
        ax.set_ylabel("cosine")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7, frameon=False)
    axes[-1].set_xlim(int(x[0]), int(x[-1]))
    axes[-1].set_xlabel("lead")
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOT_DIR / name, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {PLOT_DIR / name}", flush=True)


def plot(lead: np.ndarray, smoothed: dict[tuple[str, int], np.ndarray]) -> None:
    names = []
    for stem, subtitle, rows in SHEETS:
        for window in WINDOWS:
            heading = f"stem 96085, {subtitle}, {window}-lead mean"
            draw_sheet(lead, smoothed, rows, window, False, heading, f"{stem}_w{window}.png")
            names.append(f"{stem}_w{window}.png")
            draw_sheet(
                lead,
                smoothed,
                rows,
                window,
                True,
                heading + ", instability window",
                f"{stem}_w{window}_band.png",
            )
            names.append(f"{stem}_w{window}_band.png")
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(PLOT_DIR / name, name)
    print(f"wrote {ZIP_PATH} ({len(names)} figures)", flush=True)


def main() -> None:
    lead, data = load_series()
    smoothed = smooth_all(data)
    save_smoothed(lead, smoothed)
    plot(lead, smoothed)
    print("STEM96085_COSINE_SMOOTH_DONE", flush=True)


if __name__ == "__main__":
    main()
