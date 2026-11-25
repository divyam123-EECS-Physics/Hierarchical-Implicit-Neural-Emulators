#!/usr/bin/env python3
"""Pooled-forecast panel for wavenumber-5 L=2 stem 91620.

Same quantities as eval_l2_pooled_forecast.py, on the one saved trajectory.
The coarse output at step j and the high output at step j+1 share the DNS
frame at stem 91620 + 5*(j+2). No new rollout.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch
from torch.nn import functional as F
from tqdm import tqdm

RUN = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off")
DATA = Path("/global/homes/d/divyam/TACSLAB/k5_data")
STEM = 91620
STRIDE = 5
NORM = 10.0
DS = 8
EXIT_LEAD = 27995
BATCH = 64
COLOR = "#1f77b4"


def dns_path(stem: int) -> Path:
    if stem <= 91015:
        split = "train"
    elif stem <= 91620:
        split = "validation"
    else:
        split = "eval"
    return DATA / split / f"{stem}.mat"


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = RUN / "unstable" / f"stem_{STEM}"
    errors = np.load(out_dir / "errors.npz")
    saved_latent = np.asarray(errors["mse_coarse"][0], dtype=np.float64)
    pred_h = np.load(out_dir / "pred_high.npy", mmap_mode="r")
    pred_c = np.load(out_dir / "pred_coarse0.npy", mmap_mode="r")
    n = int(saved_latent.shape[0])
    if pred_h.shape[0] != n or pred_c.shape[0] != n:
        raise RuntimeError(f"length mismatch latent {n} high {pred_h.shape} coarse {pred_c.shape}")
    n_pair = n - 1
    target_lead = np.arange(2, n_pair + 2, dtype=np.int64)
    latent = np.empty(n_pair, dtype=np.float64)
    pooled = np.empty(n_pair, dtype=np.float64)
    print(f"device={device} pairs={n_pair}", flush=True)

    with torch.no_grad():
        for start in tqdm(range(0, n_pair, BATCH), desc="pooled forecast"):
            stop = min(start + BATCH, n_pair)
            stems = STEM + STRIDE * (np.arange(start, stop) + 2)
            dns = np.stack(
                [
                    np.asarray(scipy.io.loadmat(dns_path(int(s)))["Omega"], dtype=np.float32) / NORM
                    for s in stems
                ]
            )
            dns_t = torch.from_numpy(dns).to(device).unsqueeze(1)
            fine = torch.from_numpy(np.asarray(pred_h[start + 1 : stop + 1, 0], dtype=np.float32)).to(device).unsqueeze(1)
            coarse = torch.from_numpy(np.asarray(pred_c[start:stop, 0], dtype=np.float32)).to(device).unsqueeze(1)
            eta = coarse - F.avg_pool2d(dns_t, DS, DS)
            de = F.avg_pool2d(fine - dns_t, DS, DS)
            latent[start:stop] = eta.square().mean(dim=(1, 2, 3)).double().cpu().numpy()
            pooled[start:stop] = de.square().mean(dim=(1, 2, 3)).double().cpu().numpy()

    gap = float(np.max(np.abs(latent - saved_latent[:-1])))
    if gap > 1e-5:
        raise RuntimeError(f"recomputed latent MSE disagrees with saved mse_coarse by {gap:.3e}")

    fraction = np.full(n_pair, np.nan, dtype=np.float64)
    defined = latent != 0.0
    fraction[defined] = 1.0 - pooled[defined] / latent[defined]
    np.savez_compressed(
        out_dir / "pooled_forecast.npz",
        target_lead=target_lead,
        latent_mse=latent,
        pooled_fine_mse=pooled,
        removed_fraction=fraction,
    )

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True)
    axes[0].plot(target_lead, latent, color=COLOR, lw=1.2, label=r"$\|\eta_n\|^2/M$")
    axes[0].plot(target_lead, pooled, color="0.25", lw=1.2, label=r"$\|De_{n+1}\|^2/M$")
    axes[0].axvline(EXIT_LEAD, color="C3", ls=":", lw=1.0)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("spatial MSE")
    axes[0].set_title(rf"L=2, $k_f=5$, stem {STEM}")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].plot(target_lead, fraction, color=COLOR, lw=1.0)
    axes[1].axhline(0.0, color="0.6", lw=0.6)
    axes[1].axvline(EXIT_LEAD, color="C3", ls=":", lw=1.0, label=f"first exit {EXIT_LEAD}")
    axes[1].set_yscale("symlog", linthresh=1e-3)
    axes[1].set_xlabel("target lead")
    axes[1].set_ylabel(r"$1-\sum\|De_{n+1}\|^2/\sum\|\eta_n\|^2$")
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out = out_dir / "pooled_forecast_vs_lead.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    finite = fraction[np.isfinite(fraction)]
    print(
        f"latent_mse_gap={gap:.3e} fraction_median={float(np.median(finite)):.6g} "
        f"fraction_mean={float(np.mean(finite)):.6g}",
        flush=True,
    )
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
