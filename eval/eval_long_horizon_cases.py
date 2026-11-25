#!/usr/bin/env python3
"""62,336-step rollout on the 20 shared validation and eval stems.

The screen stores high-field and coarse-field kinetic energy for every initial
condition and does not write fields. A trajectory is unstable when its
high-field energy leaves the long ±5σ band. Only those initial conditions are
rolled again. That second pass writes the model outputs and the vorticity,
coarse, and consistency errors.
"""

from __future__ import annotations

import argparse
import os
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

torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
    torch.backends.cuda.matmul.fp32_precision = "ieee"
if hasattr(getattr(torch.backends.cudnn, "conv", None), "fp32_precision"):
    torch.backends.cudnn.conv.fp32_precision = "ieee"

from eval.eval_jacobian_manual_mse import load_model as load_l3
from eval.eval_jacobian_manual_mse import spatial_mse
from eval.eval_jacobian_manual_mse_plus import load_model as load_l2
from eval.eval_ke_long_rollout import choose_ics
from eval.eval_kinetic_energy_survival import (
    SIGMA_MULT,
    kinetic_energy_torch,
    make_wavenumber_tensors,
    survival_curve,
)
from eval.eval_long_ar_ke_evalspan import load_high
from eval.ke_horizon import LONG_LEAD, LONG_STEM_MAX, MODEL_STRIDE

VAL_LO, VAL_HI = 91016, 91620
EVAL_LO, EVAL_HI = 91621, 105000
TRAIN_MAX = 91015
N_PER_SPLIT = 10
IMG = 256
NORM = 10.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=["l3", "l2"], required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--ref-cache", type=Path, required=True)
    p.add_argument("--save-dir", type=Path, required=True)
    p.add_argument("--n-steps", type=int, default=LONG_LEAD)
    p.add_argument("--batch-ics", type=int, default=10)
    p.add_argument("--flush-every", type=int, default=1000)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    return p.parse_args()


def grid_stems(lo: int, hi: int, every: int = MODEL_STRIDE) -> np.ndarray:
    start = lo + (every - lo % every) % every
    return np.arange(start, hi + 1, every, dtype=np.int64)


def shared_stems() -> tuple[np.ndarray, np.ndarray]:
    """Ten evenly spaced loader frames from validation and ten from eval."""
    validation = grid_stems(VAL_LO, VAL_HI)[choose_ics(len(grid_stems(VAL_LO, VAL_HI)), N_PER_SPLIT)]
    evaluation = grid_stems(EVAL_LO, EVAL_HI)[choose_ics(len(grid_stems(EVAL_LO, EVAL_HI)), N_PER_SPLIT)]
    expect_val = np.asarray(
        [91020, 91085, 91155, 91220, 91285, 91355, 91420, 91485, 91555, 91620],
        dtype=np.int64,
    )
    expect_eval = np.asarray(
        [91625, 93110, 94595, 96085, 97570, 99055, 100540, 102030, 103515, 105000],
        dtype=np.int64,
    )
    if not np.array_equal(validation, expect_val) or not np.array_equal(evaluation, expect_eval):
        raise RuntimeError(
            f"shared stems drifted: validation {validation.tolist()} eval {evaluation.tolist()}"
        )
    return validation, evaluation


def frame_path(root: Path, stem: int) -> Path:
    if stem <= TRAIN_MAX:
        split = "train"
    elif stem <= VAL_HI:
        split = "validation"
    else:
        split = "eval"
    return root / split / f"{int(stem)}.mat"


def load_reference(path: Path) -> tuple[float, float, np.ndarray]:
    with np.load(path) as z:
        mu = float(np.asarray(z["mu_E"]))
        sigma = float(np.asarray(z["sigma_E"]))
        stems = np.asarray(z["stems"], dtype=np.int64)
    if stems.size == 0 or int(stems[0]) != 10000 or int(stems[-1]) != LONG_STEM_MAX:
        raise ValueError(f"{path} is not the long reference 10000..{LONG_STEM_MAX}")
    if not np.isfinite(mu) or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"bad reference mu={mu} sigma={sigma}")
    return mu, sigma, stems


def first_exit(energies: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    bad = ~np.isfinite(energies) | (np.abs(energies - mu) > SIGMA_MULT * sigma)
    seen = bad.any(axis=1)
    idx = np.argmax(bad, axis=1).astype(np.int64)
    idx[~seen] = -1
    return idx


def levels_for(kind: str, model) -> list[dict]:
    if kind == "l3":
        return [
            {"name": "mid", "res": int(model.ds_res), "ds": int(model.ds_factor), "gt_ahead": 2, "lag": 1},
            {
                "name": "low",
                "res": int(model.low_res),
                "ds": int(model.ds_factor_low),
                "gt_ahead": 3,
                "lag": 2,
            },
        ]
    return [
        {
            "name": f"coarse{i}",
            "res": int(model.latent_res[i]),
            "ds": int(model.ds_factors[i]),
            "gt_ahead": 2 + i,
            "lag": 1 + i,
        }
        for i in range(int(model.num_coarse))
    ]


def init_latents(kind: str, ema, model, high: torch.Tensor) -> dict:
    b = high.shape[0]
    if kind == "l3":
        mid0 = torch.zeros(b, 1, model.ds_res, model.ds_res, device=high.device, dtype=high.dtype)
        low0 = torch.zeros(b, 1, model.low_res, model.low_res, device=high.device, dtype=high.dtype)
        _, mid, _ = ema(high, mid0, low0, torch.zeros(b, device=high.device, dtype=high.dtype))
        _, _, low = ema(high, mid, low0, torch.ones(b, device=high.device, dtype=high.dtype))
        t = 2 * torch.ones(b, device=high.device, dtype=high.dtype)
        return {"high": high, "mid": mid, "low": low, "t": t}
    coarses = [
        torch.zeros(b, 1, model.latent_res[i], model.latent_res[i], device=high.device, dtype=high.dtype)
        for i in range(int(model.num_coarse))
    ]
    for c in range(int(model.num_coarse)):
        tt = float(c) * torch.ones(b, device=high.device, dtype=high.dtype)
        _, outs = ema(high, coarses, tt)
        coarses[c] = outs[c]
    t = float(model.num_coarse) * torch.ones(b, device=high.device, dtype=high.dtype)
    return {"high": high, "coarses": coarses, "t": t}


def step_latents(kind: str, ema, state: dict) -> list[torch.Tensor]:
    if kind == "l3":
        high, mid, low = ema(state["high"], state["mid"], state["low"], state["t"])
        state["high"], state["mid"], state["low"] = high, mid, low
        return [mid, low]
    high, coarses = ema(state["high"], state["coarses"], state["t"])
    state["high"], state["coarses"] = high, coarses
    return list(coarses)


def field_energy(field: torch.Tensor, norm: float, waves) -> np.ndarray:
    omega = field[:, 0] * float(norm)
    return kinetic_energy_torch(omega, *waves).double().cpu().numpy()


def wave_cache(device: torch.device) -> dict[int, tuple]:
    cache: dict[int, tuple] = {}

    def get(res: int):
        if res not in cache:
            cache[res] = make_wavenumber_tensors(res, res, device)[:3]
        return cache[res]

    return {"get": get}


def load_norm_frame(path: Path, norm: float, device: torch.device) -> torch.Tensor:
    omega = np.asarray(scipy.io.loadmat(path)["Omega"], dtype=np.float32)
    if omega.shape != (IMG, IMG):
        raise ValueError(f"{path}: expected {(IMG, IMG)}, got {omega.shape}")
    return torch.from_numpy(omega).div_(float(norm)).to(device).view(1, 1, IMG, IMG)


def load_physical(path: Path) -> torch.Tensor:
    omega = np.asarray(scipy.io.loadmat(path)["Omega"], dtype=np.float32)
    return torch.from_numpy(omega)


def plot_stride(lead: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    stride = max(1, lead.shape[0] // 2000)
    return lead[::stride], values[..., ::stride]


def screen_is_done(path: Path, n_steps: int, n_ics: int) -> bool:
    if not path.is_file():
        return False
    with np.load(path) as z:
        done = int(np.asarray(z["n_steps_done"]))
        return done >= n_steps and tuple(z["ar_E"].shape) == (n_ics, n_steps)


def save_group(path: Path, done: int, high_E: np.ndarray, coarse_E: np.ndarray, state: dict, kind: str) -> None:
    payload = {
        "done": done,
        "high_E": high_E,
        "coarse_E": coarse_E,
        "kind": kind,
        "high": state["high"].detach().cpu(),
    }
    if kind == "l3":
        payload["mid"] = state["mid"].detach().cpu()
        payload["low"] = state["low"].detach().cpu()
    else:
        payload["coarses"] = [c.detach().cpu() for c in state["coarses"]]
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_group(path: Path, device: torch.device) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = {"high": payload["high"].to(device), "t": None}
    if payload["kind"] == "l3":
        state["mid"] = payload["mid"].to(device)
        state["low"] = payload["low"].to(device)
    else:
        state["coarses"] = [c.to(device) for c in payload["coarses"]]
    return payload, state


def restore_time(kind: str, state: dict, model, batch: int) -> None:
    high = state["high"]
    if kind == "l3":
        state["t"] = 2 * torch.ones(batch, device=high.device, dtype=high.dtype)
    else:
        state["t"] = float(model.num_coarse) * torch.ones(batch, device=high.device, dtype=high.dtype)


def run_group(
    kind: str,
    ema,
    model,
    levels: list[dict],
    stems: np.ndarray,
    root: Path,
    n_steps: int,
    norm: float,
    device: torch.device,
    waves_of,
    ckpt: Path,
    flush_every: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_levels = len(levels)
    if ckpt.is_file():
        payload, state = load_group(ckpt, device)
        done = int(payload["done"])
        high_E = np.asarray(payload["high_E"], dtype=np.float64)
        coarse_E = np.asarray(payload["coarse_E"], dtype=np.float64)
        if done >= n_steps:
            print(f"group {ckpt.name} already finished", flush=True)
            return high_E, coarse_E
        restore_time(kind, state, model, stems.size)
        print(f"resume {ckpt.name} at step {done}", flush=True)
    else:
        high = torch.cat(
            [load_high(str(frame_path(root, int(s))), norm, device) for s in stems], dim=0
        )
        state = init_latents(kind, ema, model, high)
        high_E = np.full((stems.size, n_steps), np.nan, dtype=np.float64)
        coarse_E = np.full((stems.size, n_levels, n_steps), np.nan, dtype=np.float64)
        done = 0
    high_waves = waves_of(IMG)
    coarse_waves = [waves_of(int(level["res"])) for level in levels]
    for step in tqdm(range(done, n_steps), desc=f"screen {ckpt.stem}"):
        emitted = step_latents(kind, ema, state)
        if step == 0:
            for i, field in enumerate(emitted):
                got = tuple(field.shape[-2:])
                expect = (int(levels[i]["res"]), int(levels[i]["res"]))
                if got != expect:
                    raise RuntimeError(f"{levels[i]['name']} emitted {got}, expected {expect}")
        high_E[:, step] = field_energy(state["high"], norm, high_waves)
        for i, field in enumerate(emitted):
            coarse_E[:, i, step] = field_energy(field, norm, coarse_waves[i])
        done = step + 1
        if done == n_steps or done % flush_every == 0:
            save_group(ckpt, done, high_E, coarse_E, state, kind)
            print(f"checkpoint {ckpt.name} {done}/{n_steps}", flush=True)
    return high_E, coarse_E


def plot_screen(save_dir: Path, lead, high_E, coarse_E, names, mu, sigma, exits, split) -> None:
    lo, hi = mu - SIGMA_MULT * sigma, mu + SIGMA_MULT * sigma
    x, traces = plot_stride(lead, high_E)
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for i in range(traces.shape[0]):
        color = "C3" if int(exits[i]) >= 0 else ("C0" if split[i] == "validation" else "C1")
        ax.plot(x, traces[i], color=color, alpha=0.75, lw=0.9)
    ax.axhline(mu, color="k", lw=1.2, label=r"$\mu_E$")
    ax.axhline(lo, color="k", ls="--", lw=1.0, label=fr"$\mu_E \pm {SIGMA_MULT:g}\sigma_E$")
    ax.axhline(hi, color="k", ls="--", lw=1.0)
    ax.plot([], [], color="C0", label="validation, inside band")
    ax.plot([], [], color="C1", label="eval, inside band")
    ax.plot([], [], color="C3", label="left the band")
    ax.set_xlabel("lead (autoregressive step)")
    ax.set_ylabel("kinetic energy $E$")
    ax.set_title(f"high-field kinetic energy, {high_E.shape[0]} initial conditions")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.savefig(save_dir / "kinetic_energy_vs_lead.png", dpi=150)
    plt.close(fig)

    s_ar = survival_curve(high_E, mu, sigma, SIGMA_MULT)
    _, s_plot = plot_stride(lead, s_ar)
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.plot(x, s_plot, color="C0", lw=2.2)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("lead (autoregressive step)")
    ax.set_ylabel(r"stability rate $S(n)$")
    ax.set_title(fr"stability ($|E-\mu_E|\leq {SIGMA_MULT:g}\sigma_E$; once failed stays failed)")
    ax.grid(True, alpha=0.3)
    fig.savefig(save_dir / "stability_rate_vs_lead.png", dpi=150)
    plt.close(fig)

    n_levels = coarse_E.shape[1]
    fig, axes = plt.subplots(n_levels, 1, figsize=(9, 3.2 * n_levels), sharex=True, constrained_layout=True)
    if n_levels == 1:
        axes = [axes]
    for level, ax in enumerate(axes):
        _, curves = plot_stride(lead, coarse_E[:, level, :])
        for i in range(curves.shape[0]):
            color = "C0" if split[i] == "validation" else "C1"
            ax.plot(x, curves[i], color=color, alpha=0.7, lw=0.8)
        ax.set_ylabel(f"{names[level]} $E$")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("lead (autoregressive step)")
    axes[0].set_title("coarse-field kinetic energy")
    fig.savefig(save_dir / "coarse_kinetic_energy_vs_lead.png", dpi=150)
    plt.close(fig)


def open_memmap(path: Path, shape: tuple[int, ...]) -> np.memmap:
    if path.is_file():
        mm = np.lib.format.open_memmap(path, mode="r+")
        if tuple(mm.shape) != tuple(shape):
            raise RuntimeError(f"{path} shape {mm.shape} != {shape}")
        return mm
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)


def target_stem(ic: int, step: int, ahead: int) -> int:
    return int(ic) + MODEL_STRIDE * (step + ahead)


def reroll_one(
    kind: str,
    ema,
    model,
    levels: list[dict],
    ic: int,
    n_steps: int,
    norm: float,
    device: torch.device,
    root: Path,
    out_dir: Path,
    waves_of,
    flush_every: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    errors_path = out_dir / "errors.npz"
    if errors_path.is_file():
        with np.load(errors_path) as z:
            if int(np.asarray(z["done"])) >= n_steps:
                print(f"skip stem {ic}: outputs already saved", flush=True)
                return
    n_levels = len(levels)
    mse_high = np.full(n_steps, np.nan, dtype=np.float64)
    mse_coarse = np.full((n_levels, n_steps), np.nan, dtype=np.float64)
    consist = np.full((n_levels, n_steps), np.nan, dtype=np.float64)
    ke_coarse = np.full((n_levels, n_steps), np.nan, dtype=np.float64)
    ke_gt = np.full((n_levels, n_steps), np.nan, dtype=np.float64)
    state_path = out_dir / "state.pt"
    high0 = load_high(str(frame_path(root, ic)), norm, device)
    if state_path.is_file():
        payload, state = load_group(state_path, device)
        done = int(payload["done"])
        mse_high[:done] = np.asarray(payload["mse_high"])[:done]
        mse_coarse[:, :done] = np.asarray(payload["mse_coarse"])[:, :done]
        consist[:, :done] = np.asarray(payload["consist"])[:, :done]
        ke_coarse[:, :done] = np.asarray(payload["ke_coarse"])[:, :done]
        ke_gt[:, :done] = np.asarray(payload["ke_gt"])[:, :done]
        held_high = [t.to(device) for t in payload["held_high"]]
        held_coarse = [[c.to(device) for c in step_c] for step_c in payload["held_coarse"]]
        restore_time(kind, state, model, 1)
        print(f"resume unstable stem {ic} at step {done}", flush=True)
    else:
        state = init_latents(kind, ema, model, high0)
        done = 0
        held_high = []
        held_coarse = []
    max_lag = max(int(level["lag"]) for level in levels)
    pred_high = open_memmap(out_dir / "pred_high.npy", (n_steps, 1, IMG, IMG))
    pred_c = [
        open_memmap(out_dir / f"pred_{level['name']}.npy", (n_steps, 1, int(level["res"]), int(level["res"])))
        for level in levels
    ]
    coarse_waves = [waves_of(int(level["res"])) for level in levels]
    for step in tqdm(range(done, n_steps), desc=f"unstable {ic}"):
        emitted = step_latents(kind, ema, state)
        pred_high[step] = state["high"].detach().float().cpu().numpy()[0]
        for i, field in enumerate(emitted):
            pred_c[i][step] = field.detach().float().cpu().numpy()[0]
            ke_coarse[i, step] = float(field_energy(field, norm, coarse_waves[i])[0])
        high_stem = target_stem(ic, step, 1)
        high_gt = frame_path(root, high_stem)
        if high_gt.is_file():
            true_h = load_norm_frame(high_gt, norm, device)
            mse_high[step] = float(spatial_mse(state["high"], true_h)[0])
        for i, level in enumerate(levels):
            gt_stem = target_stem(ic, step, int(level["gt_ahead"]))
            gt_path = frame_path(root, gt_stem)
            if gt_path.is_file():
                physical = load_physical(gt_path).to(device).view(1, 1, IMG, IMG)
                pooled = F.avg_pool2d(physical, kernel_size=int(level["ds"]), stride=int(level["ds"]))
                if tuple(pooled.shape[-2:]) != (int(level["res"]), int(level["res"])):
                    raise RuntimeError(
                        f"pool ds={level['ds']} produced {tuple(pooled.shape)} "
                        f"for {level['name']} res {level['res']}"
                    )
                mse_coarse[i, step] = float(spatial_mse(emitted[i], pooled / float(norm))[0])
                ke_gt[i, step] = float(field_energy(pooled / float(norm), norm, coarse_waves[i])[0])
        held_high.append(state["high"].detach())
        held_coarse.append([field.detach() for field in emitted])
        while len(held_high) > max_lag + 1:
            held_high.pop(0)
            held_coarse.pop(0)
        for i, level in enumerate(levels):
            lag = int(level["lag"])
            if step >= lag:
                pooled_pred = F.avg_pool2d(
                    held_high[-1], kernel_size=int(level["ds"]), stride=int(level["ds"])
                )
                consist[i, step - lag] = float(
                    spatial_mse(held_coarse[-1 - lag][i], pooled_pred)[0]
                )
        done = step + 1
        if done == n_steps or done % flush_every == 0:
            pred_high.flush()
            for mm in pred_c:
                mm.flush()
            blob = {
                "done": done,
                "kind": kind,
                "high": state["high"].detach().cpu(),
                "mse_high": mse_high,
                "mse_coarse": mse_coarse,
                "consist": consist,
                "ke_coarse": ke_coarse,
                "ke_gt": ke_gt,
                "held_high": [t.detach().cpu() for t in held_high],
                "held_coarse": [[c.detach().cpu() for c in step_c] for step_c in held_coarse],
            }
            if kind == "l3":
                blob["mid"] = state["mid"].detach().cpu()
                blob["low"] = state["low"].detach().cpu()
            else:
                blob["coarses"] = [c.detach().cpu() for c in state["coarses"]]
            tmp = state_path.with_suffix(".tmp.pt")
            torch.save(blob, tmp)
            os.replace(tmp, state_path)
            print(f"unstable stem {ic} step {done}/{n_steps}", flush=True)
    lead = np.arange(1, n_steps + 1, dtype=np.int64)
    tmp = errors_path.with_name("errors.tmp.npz")
    np.savez_compressed(
        tmp,
        done=np.asarray(n_steps, dtype=np.int64),
        stem=np.asarray(ic, dtype=np.int64),
        lead=lead,
        mse_high=mse_high,
        mse_coarse=mse_coarse,
        consist=consist,
        ke_coarse=ke_coarse,
        ke_coarse_gt=ke_gt,
        level_names=np.asarray([level["name"] for level in levels]),
    )
    os.replace(tmp, errors_path)
    if state_path.exists():
        state_path.unlink()
    plot_one_unstable(out_dir, lead, mse_high, mse_coarse, consist, ke_coarse, ke_gt, levels, ic)


def plot_one_unstable(out_dir, lead, mse_high, mse_coarse, consist, ke_coarse, ke_gt, levels, ic: int) -> None:
    x, mh = plot_stride(lead, mse_high)
    n_levels = len(levels)
    fig, axes = plt.subplots(n_levels + 1, 1, figsize=(9, 2.6 * (n_levels + 1)), sharex=True, constrained_layout=True)
    axes[0].semilogy(x, np.clip(mh, 1e-16, None), color="C0")
    axes[0].set_ylabel("high MSE")
    for i, level in enumerate(levels):
        _, mc = plot_stride(lead, mse_coarse[i])
        _, cc = plot_stride(lead, consist[i])
        axes[i + 1].semilogy(x, np.clip(mc, 1e-16, None), color="C0", label="vs pooled DNS")
        axes[i + 1].semilogy(x, np.clip(cc, 1e-16, None), color="C1", label="consistency")
        axes[i + 1].set_ylabel(level["name"])
        axes[i + 1].legend(loc="best", fontsize=8)
        axes[i + 1].grid(True, alpha=0.3)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title(f"stem {ic} vorticity error")
    axes[-1].set_xlabel("lead (autoregressive step)")
    fig.savefig(out_dir / "mse_vs_lead.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(n_levels, 1, figsize=(9, 2.8 * n_levels), sharex=True, constrained_layout=True)
    if n_levels == 1:
        axes = [axes]
    for i, level in enumerate(levels):
        _, pred = plot_stride(lead, ke_coarse[i])
        _, truth = plot_stride(lead, ke_gt[i])
        axes[i].plot(x, pred, color="C0", label="predicted")
        axes[i].plot(x, truth, color="C1", ls="--", label="pooled DNS")
        axes[i].set_ylabel(f"{level['name']} $E$")
        axes[i].legend(loc="best", fontsize=8)
        axes[i].grid(True, alpha=0.3)
    axes[-1].set_xlabel("lead (autoregressive step)")
    axes[0].set_title(f"stem {ic} coarse kinetic energy")
    fig.savefig(out_dir / "coarse_kinetic_energy_vs_lead.png", dpi=150)
    plt.close(fig)


def plot_unstable_overlay(save_dir: Path, rows: list[tuple[int, Path]]) -> None:
    if not rows:
        return
    loaded = []
    for stem, path in rows:
        with np.load(path) as z:
            loaded.append((stem, np.asarray(z["lead"]), np.asarray(z["mse_high"]), list(z["level_names"])))
    names = loaded[0][3]
    lead = loaded[0][1]
    x, _ = plot_stride(lead, loaded[0][2])
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for stem, _, mse, _ in loaded:
        _, curve = plot_stride(lead, mse)
        ax.semilogy(x, np.clip(curve, 1e-16, None), lw=1.2, label=str(stem))
    ax.set_xlabel("lead (autoregressive step)")
    ax.set_ylabel("high vorticity MSE")
    ax.set_title("unstable initial conditions")
    ax.legend(loc="best", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.savefig(save_dir / "unstable_mse_vs_lead.png", dpi=150)
    plt.close(fig)
    del names


def main() -> None:
    args = parse_args()
    if "ke_100k" in args.save_dir.parts:
        raise RuntimeError(f"refusing to write into a ke_100k directory: {args.save_dir}")
    if args.n_steps < 1:
        raise ValueError(f"n-steps must be >= 1, got {args.n_steps}")
    if args.batch_ics < 1:
        raise ValueError(f"batch-ics must be >= 1, got {args.batch_ics}")
    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    validation, evaluation = shared_stems()
    stems = np.concatenate([validation, evaluation])
    split = np.asarray(["validation"] * validation.size + ["eval"] * evaluation.size)
    for stem in stems:
        last = int(stem) + MODEL_STRIDE * args.n_steps
        if last > LONG_STEM_MAX:
            raise RuntimeError(f"stem {int(stem)} step {args.n_steps} ends at {last}, past {LONG_STEM_MAX}")
        path = frame_path(args.data_root, int(stem))
        if not path.is_file():
            raise FileNotFoundError(path)
        end = frame_path(args.data_root, last)
        if not end.is_file():
            raise FileNotFoundError(end)
    mu, sigma, _ = load_reference(args.ref_cache)
    save_dir = args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"host={os.uname().nodename} kind={args.kind} n_steps={args.n_steps} "
        f"stems={stems.tolist()} mu={mu:.8g} sigma={sigma:.8g} device={device} "
        f"tf32_matmul={torch.backends.cuda.matmul.allow_tf32} "
        f"tf32_cudnn={torch.backends.cudnn.allow_tf32} "
        f"precision={torch.get_float32_matmul_precision()}",
        flush=True,
    )
    screen_path = save_dir / "kinetic_energy_survival.npz"
    if args.kind == "l3":
        model, ema = load_l3(str(args.checkpoint), device)
    else:
        model, ema = load_l2(str(args.checkpoint), device)
    levels = levels_for(args.kind, model)
    names = [level["name"] for level in levels]
    cache = wave_cache(device)
    waves_of = cache["get"]
    if not screen_is_done(screen_path, args.n_steps, stems.size):
        parts_h = []
        parts_c = []
        for start in range(0, stems.size, args.batch_ics):
            group = stems[start : start + args.batch_ics]
            high_E, coarse_E = run_group(
                args.kind,
                ema,
                model,
                levels,
                group,
                args.data_root,
                args.n_steps,
                NORM,
                device,
                waves_of,
                save_dir / f"screen_group{start}.pt",
                args.flush_every,
            )
            parts_h.append(high_E)
            parts_c.append(coarse_E)
        high_E = np.concatenate(parts_h, axis=0)
        coarse_E = np.concatenate(parts_c, axis=0)
        lead = np.arange(1, args.n_steps + 1, dtype=np.int64)
        exits = first_exit(high_E, mu, sigma)
        tmp = screen_path.with_name("kinetic_energy_survival.tmp.npz")
        np.savez_compressed(
            tmp,
            lead=lead,
            ar_E=high_E,
            coarse_E=coarse_E,
            level_names=np.asarray(names),
            S_ar=survival_curve(high_E, mu, sigma, SIGMA_MULT),
            mu_E=np.asarray(mu),
            sigma_E=np.asarray(sigma),
            sigma_mult=np.asarray(SIGMA_MULT),
            ic_stem=stems,
            split=split,
            first_exit=exits,
            n_steps_done=np.asarray(args.n_steps, dtype=np.int64),
            n_steps_requested=np.asarray(args.n_steps, dtype=np.int64),
            checkpoint=np.asarray(str(args.checkpoint)),
            kind=np.asarray(args.kind),
        )
        os.replace(tmp, screen_path)
        for start in range(0, stems.size, args.batch_ics):
            ckpt = save_dir / f"screen_group{start}.pt"
            if ckpt.exists():
                ckpt.unlink()
        print(f"wrote {screen_path}", flush=True)
    with np.load(screen_path) as z:
        high_E = np.asarray(z["ar_E"], dtype=np.float64)
        coarse_E = np.asarray(z["coarse_E"], dtype=np.float64)
        lead = np.asarray(z["lead"], dtype=np.int64)
        stored_stems = np.asarray(z["ic_stem"], dtype=np.int64)
        exits = np.asarray(z["first_exit"], dtype=np.int64)
        stored_split = np.asarray(z["split"])
    if not np.array_equal(stored_stems, stems):
        raise RuntimeError(f"{screen_path} stems do not match the shared list")
    plot_screen(save_dir, lead, high_E, coarse_E, names, mu, sigma, exits, stored_split)
    unstable = stems[exits >= 0]
    unstable_exit = exits[exits >= 0]
    np.savez_compressed(
        save_dir / "unstable_ics.npz",
        ic_stem=unstable,
        first_exit=unstable_exit,
        lead_at_exit=np.where(unstable_exit >= 0, unstable_exit + 1, -1),
    )
    print(
        f"unstable {unstable.tolist()} first_exit={unstable_exit.tolist()} "
        f"S(end)={float(survival_curve(high_E, mu, sigma, SIGMA_MULT)[-1]):.3%}",
        flush=True,
    )
    rows = []
    for stem in unstable.tolist():
        out_dir = save_dir / "unstable" / f"stem_{int(stem)}"
        reroll_one(
            args.kind,
            ema,
            model,
            levels,
            int(stem),
            args.n_steps,
            NORM,
            device,
            args.data_root,
            out_dir,
            waves_of,
            args.flush_every,
        )
        rows.append((int(stem), out_dir / "errors.npz"))
    plot_unstable_overlay(save_dir, rows)
    print(f"LONG_HORIZON_CASES_DONE kind={args.kind} unstable={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
