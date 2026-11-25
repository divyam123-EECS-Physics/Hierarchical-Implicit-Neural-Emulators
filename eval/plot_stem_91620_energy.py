#!/usr/bin/env python3
"""Band and downsample energy-error ratio for wavenumber-5 L=2 stem 91620.

Reads the finished rollout. Does not roll the model again and does not touch
the data loader.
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

from eval.eval_kinetic_energy_survival import kinetic_energy_torch, make_wavenumber_tensors

RUN = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off")
DATA = Path("/global/homes/d/divyam/TACSLAB/k5_data")
STEM = 91620
STRIDE = 5
NORM = 10.0
DS = 8
FLOOR = 1e-4
EXIT_LEAD = 27995
BATCH = 64


def dns_path(stem: int) -> Path:
    if stem <= 91015:
        split = "train"
    elif stem <= 91620:
        split = "validation"
    else:
        split = "eval"
    return DATA / split / f"{stem}.mat"


def energies(omega: torch.Tensor, waves) -> np.ndarray:
    return kinetic_energy_torch(omega, *waves).double().cpu().numpy()


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    screen = np.load(RUN / "kinetic_energy_survival.npz")
    stems = np.asarray(screen["ic_stem"], dtype=np.int64)
    row = int(np.where(stems == STEM)[0][0])
    high_E = np.asarray(screen["ar_E"][row], dtype=np.float64)
    mu = float(np.asarray(screen["mu_E"]))
    sigma = float(np.asarray(screen["sigma_E"]))
    lead = np.asarray(screen["lead"], dtype=np.int64)
    errors = np.load(RUN / "unstable" / f"stem_{STEM}" / "errors.npz")
    coarse_E = np.asarray(errors["ke_coarse"][0], dtype=np.float64)
    if high_E.shape != coarse_E.shape or high_E.shape != lead.shape:
        raise RuntimeError(f"shape mismatch high {high_E.shape} coarse {coarse_E.shape} lead {lead.shape}")

    out_dir = RUN / "unstable" / f"stem_{STEM}"
    pred = np.load(out_dir / "pred_high.npy", mmap_mode="r")
    n = high_E.size
    target = STEM + STRIDE * lead
    e_dns = np.empty(n, dtype=np.float64)
    e_pool_pred = np.empty(n, dtype=np.float64)
    e_pool_dns = np.empty(n, dtype=np.float64)
    waves_256 = make_wavenumber_tensors(256, 256, device)[:3]
    waves_32 = make_wavenumber_tensors(32, 32, device)[:3]
    print(f"device={device} n={n} stem_row={row}", flush=True)

    with torch.no_grad():
        for start in tqdm(range(0, n, BATCH), desc="energy errors"):
            stop = min(start + BATCH, n)
            dns = np.stack(
                [
                    np.asarray(scipy.io.loadmat(dns_path(int(s)))["Omega"], dtype=np.float32)
                    for s in target[start:stop]
                ]
            )
            dns_t = torch.from_numpy(dns).to(device)
            pred_t = torch.from_numpy(np.asarray(pred[start:stop, 0], dtype=np.float32)).to(device)
            pred_phys = pred_t * NORM
            e_dns[start:stop] = energies(dns_t, waves_256)
            e_pool_pred[start:stop] = energies(
                F.avg_pool2d(pred_phys.unsqueeze(1), DS, DS)[:, 0], waves_32
            )
            e_pool_dns[start:stop] = energies(
                F.avg_pool2d(dns_t.unsqueeze(1), DS, DS)[:, 0], waves_32
            )

    e_h = high_E - e_dns
    e_d = e_pool_pred - e_pool_dns
    ratio = np.full(n, np.nan, dtype=np.float64)
    ok = np.abs(e_h) >= FLOOR
    ratio[ok] = 1.0 - e_d[ok] / e_h[ok]
    np.savez_compressed(
        out_dir / "downsample_energy_ratio.npz",
        lead=lead,
        e_H=e_h,
        e_D=e_d,
        ratio=ratio,
        E_pred=high_E,
        E_dns=e_dns,
        E_pool_pred=e_pool_pred,
        E_pool_dns=e_pool_dns,
        floor=np.asarray(FLOOR),
    )

    lo, hi = mu - 5.0 * sigma, mu + 5.0 * sigma
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.axhline(mu, color="k", lw=1.2, label=r"$\mu_E$")
    ax.axhline(lo, color="k", ls="--", lw=1.0, label=r"$\mu_E \pm 5\sigma_E$")
    ax.axhline(hi, color="k", ls="--", lw=1.0)
    ax.plot(lead, high_E, color="C0", lw=0.8, label="high-field $E$")
    ax.plot(lead, coarse_E, color="C1", lw=0.8, label="coarse-field $E$")
    ax.axvline(EXIT_LEAD, color="C3", ls=":", lw=1.2, label=f"first exit {EXIT_LEAD}")
    ax.set_xlabel("lead (autoregressive step)")
    ax.set_ylabel("kinetic energy $E$")
    ax.set_title(f"wavenumber-5 L=2 stem {STEM}")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    band_path = out_dir / "energy_band_vs_lead.png"
    fig.savefig(band_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.plot(lead, ratio, color="C0", lw=0.8)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.axvline(EXIT_LEAD, color="C3", ls=":", lw=1.2, label=f"first exit {EXIT_LEAD}")
    ax.set_xlabel("lead (autoregressive step)")
    ax.set_ylabel(r"$1 - e_D/e_H$")
    ax.set_title(rf"stem {STEM}: blank where $|e_H| < {FLOOR:g}$")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    ratio_path = out_dir / "downsample_energy_ratio_vs_lead.png"
    fig.savefig(ratio_path, dpi=150)
    plt.close(fig)
    finite = ratio[np.isfinite(ratio)]
    print(
        f"outside={int(np.sum((high_E < lo) | (high_E > hi)))} "
        f"ratio_finite={finite.size} ratio_median={float(np.median(finite)):.6g}",
        flush=True,
    )
    print(f"wrote {band_path}", flush=True)
    print(f"wrote {ratio_path}", flush=True)


if __name__ == "__main__":
    main()
