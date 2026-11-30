#!/usr/bin/env python3
"""Predicted fields around the stem 96085 kinetic-energy exit and return.

Column n shows the co-saved pair without a latent time shift:
û_n, D û_n, and ẑ_{n+1}. DNS is not loaded.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

_EVAL = Path(__file__).resolve().parent
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from coarse_lift_ops import D_numpy

SAVED = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off/unstable/stem_96085")
BASE = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end")
OUT_DIR = BASE / "error_cosines" / "plots"
ZIP_PATH = Path("/global/homes/d/divyam/stem96085_instability_fields.zip")
LEADS = (56125, 56126, 56127, 56128, 57742, 59356, 60971, 62586, 64200, 65814, 65815, 65816, 65817)
EXIT = 56127
RETURN = 65815
FACTOR = 8
N_SAVED = 62336


def _field(saved: np.ndarray, tail: np.ndarray, lead: int) -> np.ndarray:
    # pred_*[n-1] stores the field at lead n. Coarse slot is ẑ_{n+1}.
    if lead <= N_SAVED:
        return np.asarray(saved[lead - 1, 0], dtype=np.float64)
    index = lead - N_SAVED - 1
    if index < 0 or index >= tail.shape[0]:
        raise IndexError(f"lead {lead} is outside the saved rollout and its tail")
    return np.asarray(tail[index, 0], dtype=np.float64)


def _symmetric_limit(*fields: np.ndarray) -> float:
    peak = max(float(np.max(np.abs(field))) for field in fields)
    if peak <= 0:
        return 1.0
    return peak


def main() -> None:
    high = np.load(SAVED / "pred_high.npy", mmap_mode="r")
    coarse = np.load(SAVED / "pred_coarse0.npy", mmap_mode="r")
    high_tail = np.load(BASE / "pred_high_tail.npy", mmap_mode="r")
    coarse_tail = np.load(BASE / "pred_coarse0_tail.npy", mmap_mode="r")

    fine = [_field(high, high_tail, lead) for lead in LEADS]
    latent = [_field(coarse, coarse_tail, lead) for lead in LEADS]
    pooled = [D_numpy(field, FACTOR) for field in fine]
    for lead, down, z in zip(LEADS, pooled, latent):
        if down.shape != z.shape:
            raise RuntimeError(f"lead {lead}: D û shape {down.shape} != ẑ shape {z.shape}")

    fine_lim = _symmetric_limit(*fine)
    coarse_lim = _symmetric_limit(*pooled, *latent)
    rows = (
        (fine, fine_lim, r"$\hat{u}_n$"),
        (pooled, coarse_lim, r"$D\hat{u}_n$"),
        (latent, coarse_lim, r"$\hat{z}_{n+1}$"),
    )

    fig, axes = plt.subplots(3, len(LEADS), figsize=(24.0, 6.4), constrained_layout=True)
    for row, (fields, limit, label) in enumerate(rows):
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
        for col, (lead, field) in enumerate(zip(LEADS, fields)):
            ax = axes[row, col]
            image = ax.imshow(field, cmap="RdBu_r", norm=norm, origin="lower", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if lead == EXIT:
                color = "C3"
            elif lead == RETURN:
                color = "C2"
            else:
                color = "0.15"
            for spine in ax.spines.values():
                spine.set_color(color)
                spine.set_linewidth(1.6 if lead in {EXIT, RETURN} else 0.4)
            if row == 0:
                ax.set_title(str(lead), color=color, fontsize=9, pad=3)
            if col == 0:
                ax.set_ylabel(label, fontsize=11)
        fig.colorbar(image, ax=axes[row, :].tolist(), fraction=0.012, pad=0.008)

    fig.suptitle(
        r"stem 96085 free rollout, model units. Column $n$ is $(\hat{u}_n,\ D\hat{u}_n,\ \hat{z}_{n+1})$; coarse is not shifted.",
        fontsize=11,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / "instability_fields.png"
    pdf = OUT_DIR / "instability_fields.pdf"
    fig.savefig(png, dpi=160)
    fig.savefig(pdf)
    plt.close(fig)
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(png, png.name)
        archive.write(pdf, pdf.name)
    print(f"[plot] {png}", flush=True)
    print(f"[plot] {pdf}", flush=True)
    print(f"[zip] {ZIP_PATH}", flush=True)


if __name__ == "__main__":
    main()
