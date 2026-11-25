#!/usr/bin/env python3
"""Compare the coarse latent forecast with the downsampled fine forecast.

Both forecasts are scored at the same physical target time. The archive
stores a fine output at lead k+1 beside a coarse output at lead k+2, so the
coarse series is shifted one step earlier than the fine series.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_EVAL = Path(__file__).resolve().parent
_REPO = _EVAL.parent
for p in (_REPO, _EVAL):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from l2_fd_jvp import apply_D

TRUTH_RTOL = 1e-5
TRUTH_ATOL = 1e-6
MSE_RTOL = 1e-5
MSE_ATOL = 1e-8


def infer_ds(fine: np.ndarray, coarse: np.ndarray) -> int:
    """Downsampling factor from saved fine and coarse spatial shapes."""
    if fine.ndim != 5 or coarse.ndim != 5:
        raise ValueError(f"expected (B, T, C, H, W), got {fine.shape} and {coarse.shape}")
    fine_h, fine_w = int(fine.shape[-2]), int(fine.shape[-1])
    coarse_h, coarse_w = int(coarse.shape[-2]), int(coarse.shape[-1])
    if coarse_h < 1 or coarse_w < 1:
        raise ValueError(f"coarse spatial size must be positive, got {coarse_h}x{coarse_w}")
    if fine_h % coarse_h or fine_w % coarse_w:
        raise ValueError(
            f"fine {fine_h}x{fine_w} is not an integer multiple of coarse {coarse_h}x{coarse_w}"
        )
    ds_h = fine_h // coarse_h
    ds_w = fine_w // coarse_w
    if ds_h != ds_w:
        raise ValueError(f"downsampling differs by axis: height {ds_h}, width {ds_w}")
    if ds_h < 1:
        raise ValueError(f"downsampling factor must be positive, got {ds_h}")
    return ds_h


def pool_fields(fields: np.ndarray, ds: int) -> np.ndarray:
    """Nonoverlapping average pool over the last two axes."""
    import torch

    batch, steps, channels, height, width = fields.shape
    flat = torch.from_numpy(np.ascontiguousarray(fields)).reshape(
        batch * steps, channels, height, width
    )
    pooled = apply_D(flat, int(ds))
    return pooled.reshape(batch, steps, channels, pooled.shape[-2], pooled.shape[-1]).numpy()


def spatial_mse(error: np.ndarray) -> np.ndarray:
    """Mean square over channel and coarse cells. Shape (B, T)."""
    return np.mean(np.square(error.astype(np.float64)), axis=(2, 3, 4))


def _require_match(name: str, left: np.ndarray, right: np.ndarray, rtol: float, atol: float) -> None:
    if left.shape != right.shape:
        raise ValueError(f"{name} shape {left.shape} != {right.shape}")
    if not np.allclose(left, right, rtol=rtol, atol=atol, equal_nan=False):
        gap = np.max(np.abs(left.astype(np.float64) - right.astype(np.float64)))
        raise RuntimeError(f"{name} disagrees by max abs {gap:.3e}")


def compare_rollout(data: dict) -> dict:
    """Shifted latent and pooled-fine MSEs at each shared target lead."""
    latent_prediction = np.asarray(data["ar_pred_coarse_0"][:, :-1])
    fine_prediction = np.asarray(data["ar_pred_high"][:, 1:])
    fine_truth = np.asarray(data["gt_high"][:, 1:])
    target_lead = np.asarray(data["lead"][1:])
    target_file_stem = np.asarray(data["target_stem"][:, 1:])
    gt_coarse = np.asarray(data["gt_coarse_0"][:, :-1])
    saved_latent_mse = np.asarray(data["ar_mse_coarse_0"][:, :-1])
    if latent_prediction.shape[1] != fine_prediction.shape[1]:
        raise ValueError("shifted latent and fine series have different lengths")
    if target_lead.shape[0] != fine_prediction.shape[1]:
        raise ValueError("target lead length does not match the shifted series")
    if target_file_stem.shape[:2] != fine_prediction.shape[:2]:
        raise ValueError("target stems do not match the shifted windows")

    ds = infer_ds(fine_truth, latent_prediction)
    coarse_truth = pool_fields(fine_truth, ds)
    _require_match("coarse_truth", coarse_truth, gt_coarse, TRUTH_RTOL, TRUTH_ATOL)

    eta = latent_prediction.astype(np.float64) - coarse_truth.astype(np.float64)
    pooled_fine_error = pool_fields(fine_prediction - fine_truth, ds)
    latent_mse = spatial_mse(eta)
    pooled_fine_mse = spatial_mse(pooled_fine_error)
    _require_match("latent_mse", latent_mse, saved_latent_mse, MSE_RTOL, MSE_ATOL)

    removed = removed_fraction(latent_mse, pooled_fine_mse)
    norm = np.asarray(data["norm"], dtype=np.float64).reshape(())
    return {
        "latent_mse": latent_mse,
        "pooled_fine_mse": pooled_fine_mse,
        "removed_fraction": removed,
        "target_lead": target_lead.astype(np.int64),
        "target_file_stem": target_file_stem.astype(np.int64),
        "norm": norm,
        "ds": np.int64(ds),
        "coarse_cells": np.int64(np.prod(latent_prediction.shape[2:])),
    }


def removed_fraction(latent_mse: np.ndarray, pooled_fine_mse: np.ndarray) -> np.ndarray:
    """Fraction of latent squared error removed, summed over windows at each lead."""
    denominator = np.sum(latent_mse, axis=0)
    numerator = np.sum(pooled_fine_mse, axis=0)
    fraction = np.full(denominator.shape, np.nan, dtype=np.float64)
    defined = denominator != 0.0
    fraction[defined] = 1.0 - numerator[defined] / denominator[defined]
    return fraction


def same_index_coarse_truth(gt_high: np.ndarray, ds: int) -> np.ndarray:
    """D(gt_high) with no time shift. Used to show that index pairing is wrong."""
    return pool_fields(np.asarray(gt_high), ds)


def plot_comparison(name: str, label: str, color: str, result: dict, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    lead = np.asarray(result["target_lead"])
    latent = np.asarray(result["latent_mse"], dtype=np.float64)
    pooled = np.asarray(result["pooled_fine_mse"], dtype=np.float64)
    fraction = np.asarray(result["removed_fraction"], dtype=np.float64)

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True)
    axes[0].plot(lead, latent.mean(axis=0), color=color, lw=2.0, label=r"$\|\eta_n\|^2/M$")
    axes[0].plot(lead, pooled.mean(axis=0), color="0.25", lw=2.0, label=r"$\|De_{n+1}\|^2/M$")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("spatial MSE")
    axes[0].set_title(label)
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].plot(lead, fraction, color=color, lw=2.0)
    axes[1].axhline(0.0, color="0.6", lw=0.6)
    axes[1].set_yscale("symlog", linthresh=1e-3)
    axes[1].set_xlabel("target lead")
    axes[1].set_ylabel(r"$1-\sum\|De_{n+1}\|^2/\sum\|\eta_n\|^2$")
    fig.tight_layout()
    fig.savefig(out_dir / "mse_vs_lead.png", dpi=140)
    plt.close(fig)

    x = latent.reshape(-1)
    y = pooled.reshape(-1)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    positive = (x > 0.0) & (y > 0.0)
    x = x[positive]
    y = y[positive]
    lo = float(min(x.min(), y.min()))
    hi = float(max(x.max(), y.max()))
    lo = lo / 1.2
    hi = hi * 1.2
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    ax.scatter(x, y, s=8, c=color, alpha=0.35, linewidths=0)
    ax.plot([lo, hi], [lo, hi], color="0.4", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"latent MSE, $\|\eta_n\|^2/M$")
    ax.set_ylabel(r"pooled fine MSE, $\|De_{n+1}\|^2/M$")
    ax.set_title(label)
    fig.tight_layout()
    fig.savefig(out_dir / "scatter.png", dpi=140)
    plt.close(fig)
    np.savez_compressed(out_dir / "metrics.npz", name=np.asarray(name), **result)
    print(out_dir / "mse_vs_lead.png", flush=True)
    print(out_dir / "scatter.png", flush=True)
    print(out_dir / "metrics.npz", flush=True)


def load_rollout(path: Path) -> dict:
    archive = np.load(path, allow_pickle=True)
    needed = (
        "ar_pred_coarse_0",
        "ar_pred_high",
        "gt_high",
        "gt_coarse_0",
        "ar_mse_coarse_0",
        "lead",
        "target_stem",
        "norm",
    )
    missing = [key for key in needed if key not in archive.files]
    if missing:
        raise KeyError(f"{path} is missing {missing}")
    return {key: archive[key] for key in needed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-npz", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--color", default="#c51b8a")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    result = compare_rollout(load_rollout(Path(args.rollout_npz)))
    label = args.label or args.name
    plot_comparison(args.name, label, args.color, result, Path(args.out_dir) / args.name)
    print(
        f"{args.name} leads={result['target_lead'].tolist()[:3]}... "
        f"ds={int(result['ds'])} norm={float(result['norm'])} "
        f"mean_removed={float(np.nanmean(result['removed_fraction'])):.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
