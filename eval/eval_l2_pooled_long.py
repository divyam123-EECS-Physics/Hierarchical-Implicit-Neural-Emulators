#!/usr/bin/env python3
"""Long autoregressive comparison of latent and downsampled-fine forecasts.

The full fields are not stored. At each target time the coarse forecast from
the previous step is scored against the fine forecast made for that same time.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.io
import torch
from torch.nn import functional as F

_EVAL = Path(__file__).resolve().parent
_REPO = _EVAL.parent
for p in (_REPO, _EVAL):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_jacobian_manual_mse_plus import load_kept_paths, load_model, spatial_mse
from eval_l2_pooled_forecast import plot_comparison, removed_fraction


@torch.no_grad()
def rollout_pooled(ema, model, frames_np: np.ndarray, n_steps: int, device: torch.device):
    """Return latent and pooled-fine MSE at target leads 2..n_steps."""
    if int(model.num_coarse) != 1:
        raise RuntimeError(f"expected one coarse level, found {model.num_coarse}")
    ds = int(model.ds_factors[0])
    batch = torch.from_numpy(frames_np).to(device).unsqueeze(2)
    count = batch.shape[0]
    if batch.shape[1] < n_steps + 2:
        raise ValueError(f"need {n_steps + 2} frames, got {batch.shape[1]}")
    high = batch[:, 0]
    coarse = torch.zeros(
        count, 1, model.latent_res[0], model.latent_res[0], device=device, dtype=high.dtype
    )
    t0 = torch.zeros(count, device=device, dtype=high.dtype)
    _, outs = ema(high, [coarse], t0)
    coarse = outs[0]
    t1 = torch.ones(count, device=device, dtype=high.dtype)
    latent_mse = np.zeros((count, n_steps - 1), dtype=np.float64)
    pooled_fine_mse = np.zeros((count, n_steps - 1), dtype=np.float64)
    prev_coarse = None
    for step in range(n_steps):
        high, outs = ema(high, [coarse], t1)
        coarse = outs[0]
        if prev_coarse is not None:
            truth = batch[:, step + 1]
            coarse_truth = F.avg_pool2d(truth, kernel_size=ds, stride=ds)
            fine_error = F.avg_pool2d(high - truth, kernel_size=ds, stride=ds)
            latent_mse[:, step - 1] = spatial_mse(prev_coarse, coarse_truth)
            pooled_fine_mse[:, step - 1] = spatial_mse(
                torch.zeros_like(fine_error), fine_error
            )
        prev_coarse = coarse
        if step % 500 == 0:
            print(f"step {step}", flush=True)
    return latent_mse, pooled_fine_mse, ds


def load_windows(kept, n_windows: int, horizon: int, norm: float) -> tuple[np.ndarray, np.ndarray]:
    first = np.asarray(scipy.io.loadmat(kept[0][1])["Omega"], dtype=np.float32)
    frames = np.empty((n_windows, horizon, *first.shape), dtype=np.float32)
    stems = np.empty((n_windows, horizon), dtype=np.int64)
    frames[0, 0] = first
    stems[0, 0] = int(kept[0][0])
    for window in range(n_windows):
        start = window * horizon
        for index in range(0 if window else 1, horizon):
            stem, path = kept[start + index]
            frames[window, index] = np.asarray(scipy.io.loadmat(path)["Omega"], dtype=np.float32)
            stems[window, index] = int(stem)
        print(f"loaded window {window} stem {int(stems[window, 0])}", flush=True)
    frames /= np.float32(norm)
    return frames, stems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--color", default="#c51b8a")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-steps", type=int, default=10000)
    parser.add_argument("--n-windows", type=int, default=6)
    parser.add_argument("--norm", type=float, default=10.0)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    horizon = args.n_steps + 2
    kept = load_kept_paths(args.eval_dir, 5, "mod")
    available = len(kept) // horizon
    if available < 1:
        raise RuntimeError(f"only {len(kept)} kept frames, need {horizon}")
    n_windows = min(args.n_windows, available)
    print(
        f"{args.name} kept={len(kept)} available={available} using={n_windows} steps={args.n_steps}",
        flush=True,
    )
    frames, stems = load_windows(kept, n_windows, horizon, args.norm)
    model, ema = load_model(args.checkpoint, device)
    ema.eval()
    latent_mse, pooled_fine_mse, ds = rollout_pooled(ema, model, frames, args.n_steps, device)
    lead = np.arange(2, args.n_steps + 1, dtype=np.int64)
    result = {
        "latent_mse": latent_mse,
        "pooled_fine_mse": pooled_fine_mse,
        "removed_fraction": removed_fraction(latent_mse, pooled_fine_mse),
        "target_lead": lead,
        "target_file_stem": stems[:, 2 : args.n_steps + 1],
        "norm": np.float64(args.norm),
        "ds": np.int64(ds),
        "coarse_cells": np.int64(model.latent_res[0] ** 2),
    }
    plot_comparison(args.name, args.label, args.color, result, Path(args.out_dir) / args.name)
    print(
        f"{args.name} windows={n_windows} leads={lead[0]}..{lead[-1]} "
        f"mean_removed={float(np.nanmean(result['removed_fraction'])):.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
