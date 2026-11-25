#!/usr/bin/env python3
"""Long rollout of every coarse scale against the fine forecast.

At each target time the coarse forecast made for that time is compared with
the fine forecast pooled onto the same grid. Kinetic energy of the fine field
and of each latent grid is recorded alongside. Fields are not stored.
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

from eval.eval_kinetic_energy_survival import kinetic_energy_torch, make_wavenumber_tensors
from eval_jacobian_manual_mse_plus import load_kept_paths, load_model, spatial_mse
from eval_l2_pooled_forecast import removed_fraction

IMG = 256


def energies(field: torch.Tensor, norm: float, waves) -> np.ndarray:
    omega = field[:, 0] * float(norm)
    return kinetic_energy_torch(omega, *waves).double().cpu().numpy()


@torch.no_grad()
def rollout_scales(ema, model, frames_np: np.ndarray, n_steps: int, norm: float, device: torch.device):
    k = int(model.num_coarse)
    ds = [int(d) for d in model.ds_factors]
    res = [int(r) for r in model.latent_res]
    batch = torch.from_numpy(frames_np).to(device).unsqueeze(2)
    count = batch.shape[0]
    need = n_steps + k + 1
    if batch.shape[1] < need:
        raise ValueError(f"need {need} frames, got {batch.shape[1]}")
    high = batch[:, 0]
    coarses = [
        torch.zeros(count, 1, res[i], res[i], device=device, dtype=high.dtype) for i in range(k)
    ]
    for level in range(k):
        indicator = float(level) * torch.ones(count, device=device, dtype=high.dtype)
        _, outs = ema(high, coarses, indicator)
        coarses[level] = outs[level]
    indicator = float(k) * torch.ones(count, device=device, dtype=high.dtype)
    fine_waves = make_wavenumber_tensors(IMG, IMG, device)[:3]
    coarse_waves = [make_wavenumber_tensors(res[i], res[i], device)[:3] for i in range(k)]
    pairs = [n_steps - 1 - level for level in range(k)]
    latent_mse = [np.zeros((count, pairs[level]), dtype=np.float64) for level in range(k)]
    pooled_mse = [np.zeros((count, pairs[level]), dtype=np.float64) for level in range(k)]
    fine_mse = np.zeros((count, n_steps), dtype=np.float64)
    ke_fine_pred = np.zeros((count, n_steps), dtype=np.float64)
    ke_fine_true = np.zeros((count, n_steps), dtype=np.float64)
    ke_latent_pred = [np.zeros((count, n_steps), dtype=np.float64) for _ in range(k)]
    ke_latent_true = [np.zeros((count, n_steps), dtype=np.float64) for _ in range(k)]
    history = [[] for _ in range(k)]
    for step in range(n_steps):
        high, outs = ema(high, coarses, indicator)
        coarses = list(outs)
        truth = batch[:, step + 1]
        fine_mse[:, step] = spatial_mse(high, truth)
        ke_fine_pred[:, step] = energies(high, norm, fine_waves)
        ke_fine_true[:, step] = energies(truth, norm, fine_waves)
        for level in range(k):
            ke_latent_pred[level][:, step] = energies(coarses[level], norm, coarse_waves[level])
            target = F.avg_pool2d(
                batch[:, step + 2 + level], kernel_size=ds[level], stride=ds[level]
            )
            ke_latent_true[level][:, step] = energies(target, norm, coarse_waves[level])
            history[level].append(coarses[level])
            if step >= 1 + level:
                latent = history[level].pop(0)
                coarse_truth = F.avg_pool2d(truth, kernel_size=ds[level], stride=ds[level])
                fine_error = F.avg_pool2d(high - truth, kernel_size=ds[level], stride=ds[level])
                column = step - (1 + level)
                latent_mse[level][:, column] = spatial_mse(latent, coarse_truth)
                pooled_mse[level][:, column] = spatial_mse(torch.zeros_like(fine_error), fine_error)
        if step % 500 == 0:
            print(f"step {step}", flush=True)
    return {
        "latent_mse": latent_mse,
        "pooled_mse": pooled_mse,
        "fine_mse": fine_mse,
        "ke_fine_pred": ke_fine_pred,
        "ke_fine_true": ke_fine_true,
        "ke_latent_pred": ke_latent_pred,
        "ke_latent_true": ke_latent_true,
        "ds": ds,
        "res": res,
    }


def load_windows(kept, n_windows: int, horizon: int, norm: float):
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


def plot_scales(label: str, color: str, result: dict, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    levels = len(result["res"])
    fine_lead = np.arange(1, result["fine_mse"].shape[1] + 1)
    fig, axes = plt.subplots(levels + 1, 1, figsize=(8.2, 2.4 * (levels + 1)), sharex=True)
    axes[0].plot(fine_lead, result["fine_mse"].mean(axis=0), color=color, lw=1.6)
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"fine $\|e\|^2/N$")
    axes[0].set_title(label)
    for level in range(levels):
        lead = np.arange(2 + level, 2 + level + result["latent_mse"][level].shape[1])
        axes[level + 1].plot(
            lead, result["latent_mse"][level].mean(axis=0), color=color, lw=1.6,
            label=rf"$\|\eta\|^2/M$, {result['res'][level]}$^2$",
        )
        axes[level + 1].plot(
            lead, result["pooled_mse"][level].mean(axis=0), color="0.25", lw=1.6,
            label=rf"$\|De\|^2/M$",
        )
        axes[level + 1].set_yscale("log")
        axes[level + 1].legend(frameon=False, fontsize=8)
        axes[level + 1].set_ylabel(f"{result['res'][level]}$^2$")
    axes[-1].set_xlabel("target lead")
    fig.tight_layout()
    fig.savefig(out_dir / "mse_vs_lead.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(levels, 1, figsize=(8.2, 2.2 * levels), sharex=True)
    if levels == 1:
        axes = [axes]
    for level in range(levels):
        lead = np.arange(2 + level, 2 + level + result["latent_mse"][level].shape[1])
        fraction = removed_fraction(result["latent_mse"][level], result["pooled_mse"][level])
        axes[level].plot(lead, fraction, color=color, lw=1.4)
        axes[level].axhline(0.0, color="0.6", lw=0.6)
        axes[level].set_yscale("symlog", linthresh=1e-3)
        axes[level].set_ylabel(f"{result['res'][level]}$^2$")
    axes[0].set_title(label)
    axes[-1].set_xlabel("target lead")
    fig.tight_layout()
    fig.savefig(out_dir / "removed_vs_lead.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, levels, figsize=(4.4 * levels, 4.4))
    if levels == 1:
        axes = [axes]
    for level, ax in enumerate(axes):
        x = result["latent_mse"][level].reshape(-1)
        y = result["pooled_mse"][level].reshape(-1)
        keep = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        x, y = x[keep], y[keep]
        lo = float(min(x.min(), y.min())) / 1.2
        hi = float(max(x.max(), y.max())) * 1.2
        ax.scatter(x, y, s=6, c=color, alpha=0.25, linewidths=0)
        ax.plot([lo, hi], [lo, hi], color="0.4", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{result['res'][level]}$^2$")
        ax.set_xlabel(r"latent $\|\eta\|^2/M$")
        ax.set_ylabel(r"pooled fine $\|De\|^2/M$")
    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(out_dir / "scatter.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(levels + 1, 1, figsize=(8.2, 2.3 * (levels + 1)), sharex=True)
    axes[0].plot(fine_lead, result["ke_fine_pred"].mean(axis=0), color=color, lw=1.6, label="forecast")
    axes[0].plot(fine_lead, result["ke_fine_true"].mean(axis=0), color="0.25", lw=1.4, label="truth")
    axes[0].set_ylabel("fine $E$")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title(label)
    for level in range(levels):
        axes[level + 1].plot(
            fine_lead, result["ke_latent_pred"][level].mean(axis=0), color=color, lw=1.4, label="forecast"
        )
        axes[level + 1].plot(
            fine_lead, result["ke_latent_true"][level].mean(axis=0), color="0.25", lw=1.2, label="pooled truth"
        )
        axes[level + 1].set_ylabel(f"{result['res'][level]}$^2$ $E$")
        axes[level + 1].legend(frameon=False, fontsize=8)
    axes[-1].set_xlabel("lead")
    fig.tight_layout()
    fig.savefig(out_dir / "energy_vs_lead.png", dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--color", default="#c51b8a")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-steps", type=int, default=10000)
    parser.add_argument("--n-windows", type=int, default=6)
    parser.add_argument("--norm", type=float, default=10.0)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model, ema = load_model(args.checkpoint, device)
    ema.eval()
    k = int(model.num_coarse)
    horizon = args.n_steps + k + 1
    kept = load_kept_paths(args.eval_dir, 5, "mod")
    available = len(kept) // horizon
    if available < 1:
        raise RuntimeError(f"only {len(kept)} kept frames, need {horizon}")
    n_windows = min(args.n_windows, available)
    print(
        f"kept={len(kept)} available={available} using={n_windows} "
        f"steps={args.n_steps} K={k} latent={list(model.latent_res)}",
        flush=True,
    )
    frames, stems = load_windows(kept, n_windows, horizon, args.norm)
    result = rollout_scales(ema, model, frames, args.n_steps, args.norm, device)
    out_dir = Path(args.out_dir)
    plot_scales(args.label, args.color, result, out_dir)
    payload = {
        "norm": np.float64(args.norm),
        "latent_res": np.asarray(result["res"], dtype=np.int64),
        "ds_factors": np.asarray(result["ds"], dtype=np.int64),
        "file_stem": stems,
        "fine_mse": result["fine_mse"],
        "fine_lead": np.arange(1, args.n_steps + 1, dtype=np.int64),
        "ke_fine_pred": result["ke_fine_pred"],
        "ke_fine_true": result["ke_fine_true"],
    }
    for level in range(k):
        payload[f"latent_mse_{level}"] = result["latent_mse"][level]
        payload[f"pooled_fine_mse_{level}"] = result["pooled_mse"][level]
        payload[f"removed_{level}"] = removed_fraction(
            result["latent_mse"][level], result["pooled_mse"][level]
        )
        payload[f"lead_{level}"] = np.arange(
            2 + level, 2 + level + result["latent_mse"][level].shape[1], dtype=np.int64
        )
        payload[f"ke_latent_pred_{level}"] = result["ke_latent_pred"][level]
        payload[f"ke_latent_true_{level}"] = result["ke_latent_true"][level]
    np.savez_compressed(out_dir / "metrics.npz", **payload)
    print(f"SCALE_LONG_DONE {out_dir}", flush=True)


if __name__ == "__main__":
    main()
