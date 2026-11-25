#!/usr/bin/env python3
"""Forward-only injection, accumulation, and retention for L=4 and L=5.

No Jacobian and no Jacobian-vector product. Sums start at lead 0. Each lead
takes a free rollout step, for the errors, and a teacher-forced step, for the
injections. Every coarse level is kept.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = Path(__file__).resolve().parent
for _p in (_REPO, _EVAL):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch
from torch.nn import functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.set_float32_matmul_precision("highest")
if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
    torch.backends.cuda.matmul.fp32_precision = "ieee"
if hasattr(getattr(torch.backends.cudnn, "conv", None), "fp32_precision"):
    torch.backends.cudnn.conv.fp32_precision = "ieee"

from eval_jacobian_manual_mse_plus import load_model
from l2_retention import _cos, _norm

STEM = 91620
STRIDE = 5
NORM = 10.0
N_STEPS = 62336
IMG = 256
TRAIN_MAX = 91015
VAL_HI = 91620

CASES = {
    "k4_l4": {
        "title": r"wavenumber 4, L=4",
        "checkpoint": "/pscratch/sd/d/divyam/hine_runs/plus_L4_m64_32_8/checkpoint-last.pth",
        "data": "/pscratch/sd/d/divyam/training_data/paper_nx256_from10000",
        "screen": "/pscratch/sd/d/divyam/hine_runs/plus_L4_m64_32_8/ke_long_20/kinetic_energy_survival.npz",
        "out": "/pscratch/sd/d/divyam/hine_runs/plus_L4_m64_32_8/ke_long_20/stem_91620/task1_forward_only",
    },
    "k4_l5": {
        "title": r"wavenumber 4, L=5",
        "checkpoint": "/pscratch/sd/d/divyam/hine_runs/plus_L5_m128_64_32_8/checkpoint-last.pth",
        "data": "/pscratch/sd/d/divyam/training_data/paper_nx256_from10000",
        "screen": "/pscratch/sd/d/divyam/hine_runs/plus_L5_m128_64_32_8/ke_long_20/kinetic_energy_survival.npz",
        "out": "/pscratch/sd/d/divyam/hine_runs/plus_L5_m128_64_32_8/ke_long_20/stem_91620/task1_forward_only",
    },
    "k5_l4": {
        "title": r"wavenumber 5, L=4",
        "checkpoint": "/pscratch/sd/d/divyam/hine_runs/k5/l4/checkpoint-last.pth",
        "data": "/pscratch/sd/d/divyam/training_data/paper_nx256_fkx5",
        "screen": "/pscratch/sd/d/divyam/hine_runs/k5/l4/ke_long_20/kinetic_energy_survival.npz",
        "out": "/pscratch/sd/d/divyam/hine_runs/k5/l4/ke_long_20/stem_91620/task1_forward_only",
    },
    "k5_l5": {
        "title": r"wavenumber 5, L=5",
        "checkpoint": "/pscratch/sd/d/divyam/hine_runs/k5/l5/checkpoint-last.pth",
        "data": "/pscratch/sd/d/divyam/training_data/paper_nx256_fkx5",
        "screen": "/pscratch/sd/d/divyam/hine_runs/k5/l5/ke_long_20/kinetic_energy_survival.npz",
        "out": "/pscratch/sd/d/divyam/hine_runs/k5/l5/ke_long_20/stem_91620/task1_forward_only",
    },
}

FINE_KEYS = (
    "e_norm",
    "eps_u_norm",
    "sum_u_norm",
    "rho_norm",
    "R",
    "cos_e_rho",
    "cos_e_sum_u",
)


def frame_path(root: Path, stem: int) -> Path:
    if stem <= TRAIN_MAX:
        split = "train"
    elif stem <= VAL_HI:
        split = "validation"
    else:
        split = "eval"
    return root / split / f"{int(stem)}.mat"


def pnorm(x: torch.Tensor) -> float:
    return _norm(x * NORM)


class Frames:
    def __init__(self, root: Path, device, dtype) -> None:
        self.root = root
        self.device = device
        self.dtype = dtype
        self._cache: dict[int, torch.Tensor] = {}

    def field(self, index: int) -> torch.Tensor:
        hit = self._cache.get(index)
        if hit is None:
            path = frame_path(self.root, STEM + STRIDE * index)
            if not path.is_file():
                raise FileNotFoundError(path)
            omega = np.asarray(scipy.io.loadmat(path)["Omega"], dtype=np.float32)
            if omega.shape != (IMG, IMG):
                raise RuntimeError(f"{path} shape {omega.shape}")
            hit = (
                torch.from_numpy(np.ascontiguousarray(omega))
                .to(device=self.device, dtype=self.dtype)
                .view(1, 1, IMG, IMG)
                / float(NORM)
            )
            self._cache[index] = hit
            for key in list(self._cache):
                if key < index - 8:
                    del self._cache[key]
        return hit


def pool(field: torch.Tensor, ds: int) -> torch.Tensor:
    return F.avg_pool2d(field, kernel_size=int(ds), stride=int(ds))


def level_keys(n_levels: int) -> tuple[str, ...]:
    keys = []
    for i in range(n_levels):
        keys.extend(
            (
                f"eta_norm_{i}",
                f"eps_z_norm_{i}",
                f"xi_norm_{i}",
                f"nu_norm_{i}",
                f"sum_z_norm_{i}",
                f"sum_xi_norm_{i}",
                f"rho_eta_norm_{i}",
                f"R_eta_{i}",
                f"cos_eta_rho_{i}",
                f"cos_eta_sum_{i}",
                f"cos_nu_sum_xi_{i}",
            )
        )
    return tuple(keys)


def empty_series(n_levels: int) -> dict[str, np.ndarray]:
    keys = FINE_KEYS + level_keys(n_levels)
    return {key: np.full(N_STEPS + 1, np.nan, dtype=np.float64) for key in keys}


def init_free(ema, model, high: torch.Tensor) -> dict:
    k = int(model.num_coarse)
    coarses = [
        torch.zeros(1, 1, int(model.latent_res[i]), int(model.latent_res[i]), device=high.device, dtype=high.dtype)
        for i in range(k)
    ]
    with torch.inference_mode():
        for c in range(k):
            tt = float(c) * torch.ones(1, device=high.device, dtype=high.dtype)
            _, outs = ema(high, coarses, tt)
            coarses[c] = outs[c].detach()
    t = float(k) * torch.ones(1, device=high.device, dtype=high.dtype)
    return {"high": high.detach(), "coarses": [c.detach() for c in coarses], "t": t}


def free_step(ema, state: dict) -> None:
    with torch.inference_mode():
        high, coarses = ema(state["high"], state["coarses"], state["t"])
    state["high"] = high.detach()
    state["coarses"] = [c.detach() for c in coarses]


def teacher_step(ema, model, frames: Frames, n: int, ds: list[int]):
    k = len(ds)
    high = frames.field(n)
    coarses = [pool(frames.field(n + 1 + i), ds[i]) for i in range(k)]
    t = float(k) * torch.ones(1, device=high.device, dtype=high.dtype)
    with torch.inference_mode():
        pred_high, pred_coarses = ema(high, coarses, t)
    eps_u = (pred_high - frames.field(n + 1)).detach()
    eps_z = [
        (pred_coarses[i] - pool(frames.field(n + 2 + i), ds[i])).detach()
        for i in range(k)
    ]
    return eps_u, eps_z


def record(store, index, e, eps_u, sum_u, etas, eps_zs, sum_zs, sum_xis, ds) -> None:
    rho = e - sum_u
    e_norm = pnorm(e)
    sum_u_norm = pnorm(sum_u)
    store["e_norm"][index] = e_norm
    store["eps_u_norm"][index] = pnorm(eps_u)
    store["sum_u_norm"][index] = sum_u_norm
    store["rho_norm"][index] = pnorm(rho)
    store["R"][index] = e_norm - sum_u_norm
    store["cos_e_rho"][index] = _cos(e, rho)
    store["cos_e_sum_u"][index] = _cos(e, sum_u)
    for i, ds_i in enumerate(ds):
        eta = etas[i]
        eps_z = eps_zs[i]
        xi = eps_z - pool(eps_u, ds_i)
        nu = eta - pool(e, ds_i)
        rho_eta = eta - sum_zs[i]
        eta_norm = pnorm(eta)
        sum_z_norm = pnorm(sum_zs[i])
        store[f"eta_norm_{i}"][index] = eta_norm
        store[f"eps_z_norm_{i}"][index] = pnorm(eps_z)
        store[f"xi_norm_{i}"][index] = pnorm(xi)
        store[f"nu_norm_{i}"][index] = pnorm(nu)
        store[f"sum_z_norm_{i}"][index] = sum_z_norm
        store[f"sum_xi_norm_{i}"][index] = pnorm(sum_xis[i])
        store[f"rho_eta_norm_{i}"][index] = pnorm(rho_eta)
        store[f"R_eta_{i}"][index] = eta_norm - sum_z_norm
        store[f"cos_eta_rho_{i}"][index] = _cos(eta, rho_eta)
        store[f"cos_eta_sum_{i}"][index] = _cos(eta, sum_zs[i])
        store[f"cos_nu_sum_xi_{i}"][index] = _cos(nu, sum_xis[i])


def save_checkpoint(out: Path, steps_done, store, state, sum_u, sum_z, sum_xi, res, ds) -> None:
    out.mkdir(parents=True, exist_ok=True)
    blob = {
        "steps_done": int(steps_done),
        "n_steps": int(N_STEPS),
        "res": [int(r) for r in res],
        "ds": [int(d) for d in ds],
        "series": {key: np.asarray(val) for key, val in store.items()},
        "free_high": state["high"].detach().cpu(),
        "free_coarses": [c.detach().cpu() for c in state["coarses"]],
        "sum_u": sum_u.detach().cpu(),
        "sum_z": [z.detach().cpu() for z in sum_z],
        "sum_xi": [z.detach().cpu() for z in sum_xi],
    }
    tmp = out / "state.tmp.pt"
    torch.save(blob, tmp)
    os.replace(tmp, out / "state.pt")
    arrays = {key: np.asarray(val) for key, val in store.items()}
    arrays["steps_done"] = np.asarray(steps_done, dtype=np.int64)
    arrays["n_steps"] = np.asarray(N_STEPS, dtype=np.int64)
    arrays["lead"] = np.arange(N_STEPS + 1, dtype=np.int64)
    arrays["res"] = np.asarray(res, dtype=np.int64)
    arrays["ds"] = np.asarray(ds, dtype=np.int64)
    arrays["stem"] = np.asarray(STEM, dtype=np.int64)
    tmp_np = out / "series.tmp.npz"
    np.savez_compressed(tmp_np, **arrays)
    os.replace(tmp_np, out / "series.npz")


def load_checkpoint(out: Path, device, dtype, n_levels: int):
    path = out / "state.pt"
    store = empty_series(n_levels)
    if not path.is_file():
        return 0, store, None, None, None, None
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    if int(blob["n_steps"]) != N_STEPS or len(blob["free_coarses"]) != n_levels:
        raise RuntimeError(
            f"checkpoint n_steps {blob['n_steps']} levels {len(blob['free_coarses'])} "
            f"!= {N_STEPS} levels {n_levels}"
        )
    for key, val in blob["series"].items():
        store[key] = np.asarray(val, dtype=np.float64)
    state = {
        "high": blob["free_high"].to(device=device, dtype=dtype),
        "coarses": [c.to(device=device, dtype=dtype) for c in blob["free_coarses"]],
        "t": None,
    }
    sum_u = blob["sum_u"].to(device=device, dtype=dtype)
    sum_z = [z.to(device=device, dtype=dtype) for z in blob["sum_z"]]
    sum_xi = [z.to(device=device, dtype=dtype) for z in blob["sum_xi"]]
    print(f"resume at step {int(blob['steps_done'])}", flush=True)
    return int(blob["steps_done"]), store, state, sum_u, sum_z, sum_xi


def run_stream(case: dict, device) -> None:
    out = Path(case["out"])
    model, ema = load_model(case["checkpoint"], device)
    dtype = next(ema.parameters()).dtype
    if dtype != torch.float32:
        raise RuntimeError(f"expected float32 weights, got {dtype}")
    k = int(model.num_coarse)
    ds = [int(d) for d in model.ds_factors]
    res = [int(r) for r in model.latent_res]
    if len(ds) != k or len(res) != k:
        raise RuntimeError(f"coarse metadata ds {ds} res {res} num {k}")
    frames = Frames(Path(case["data"]), device, dtype)
    # The last teacher target is two frames past the last lead, plus one per coarser level.
    frames.field(N_STEPS + 1 + (k - 1))
    steps_done, store, state, sum_u, sum_z, sum_xi = load_checkpoint(out, device, dtype, k)
    if steps_done >= N_STEPS:
        print("forward pass already complete", flush=True)
        return
    if state is None:
        state = init_free(ema, model, frames.field(0))
        sum_u = torch.zeros_like(state["high"])
        sum_z = [torch.zeros_like(c) for c in state["coarses"]]
        sum_xi = [torch.zeros_like(c) for c in state["coarses"]]
        zero_e = torch.zeros_like(state["high"])
        zero_z = [torch.zeros_like(c) for c in state["coarses"]]
        record(store, 0, zero_e, zero_e, sum_u, zero_z, zero_z, sum_z, sum_xi, ds)
        save_checkpoint(out, 0, store, state, sum_u, sum_z, sum_xi, res, ds)
    state["t"] = float(k) * torch.ones(1, device=device, dtype=dtype)
    t0 = time.time()
    started = steps_done
    for n in range(steps_done, N_STEPS):
        eps_u, eps_z = teacher_step(ema, model, frames, n, ds)
        free_step(ema, state)
        sum_u = (sum_u + eps_u).detach()
        sum_z = [(sum_z[i] + eps_z[i]).detach() for i in range(k)]
        sum_xi = [(sum_xi[i] + (eps_z[i] - pool(eps_u, ds[i]))).detach() for i in range(k)]
        e = (state["high"] - frames.field(n + 1)).detach()
        etas = [
            (state["coarses"][i] - pool(frames.field(n + 2 + i), ds[i])).detach()
            for i in range(k)
        ]
        record(store, n + 1, e, eps_u, sum_u, etas, eps_z, sum_z, sum_xi, ds)
        steps_done = n + 1
        if steps_done % 200 == 0 or steps_done == N_STEPS:
            save_checkpoint(out, steps_done, store, state, sum_u, sum_z, sum_xi, res, ds)
        if steps_done == started + 1 or steps_done % 50 == 0:
            rate = (steps_done - started) / max(time.time() - t0, 1e-6)
            print(
                f"{case['title']} step {steps_done}/{N_STEPS} {rate:.2f} step/s "
                f"e={store['e_norm'][steps_done]:.4e} R={store['R'][steps_done]:.4e}",
                flush=True,
            )
    print(f"wrote {out / 'series.npz'}", flush=True)


def _exit_lead(screen_path: Path) -> int | None:
    with np.load(screen_path) as z:
        stems = np.asarray(z["ic_stem"], dtype=np.int64)
        row = int(np.where(stems == STEM)[0][0])
        exit_index = int(np.asarray(z["first_exit"])[row])
    if exit_index < 0:
        return None
    return exit_index + 1


def run_plot(case: dict) -> None:
    out = Path(case["out"])
    with np.load(out / "series.npz") as z:
        done = int(np.asarray(z["steps_done"]))
        n_steps = int(np.asarray(z["n_steps"]))
        lead = np.asarray(z["lead"])
        res = [int(r) for r in np.asarray(z["res"])]
        data = {
            key: np.asarray(z[key], dtype=np.float64)
            for key in z.files
            if np.asarray(z[key]).shape == lead.shape and key != "lead"
        }
    if done < n_steps:
        raise RuntimeError(f"{case['title']} stopped at {done}/{n_steps}")
    plot_dir = out / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    show = lead >= 1
    exit_lead = _exit_lead(Path(case["screen"]))

    def mark(ax) -> None:
        if exit_lead is not None:
            ax.axvline(exit_lead, color="C3", ls="--", lw=1.0, label=f"first exit {exit_lead}")

    def panel(name, title, rows, ylabel, ylim=None) -> None:
        fig, ax = plt.subplots(figsize=(8.6, 4.6))
        for key, label in rows:
            ax.plot(lead[show], data[key][show], lw=0.8, label=label)
        mark(ax)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_xlabel("lead")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8, frameon=False)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(plot_dir / name, dpi=140)
        plt.close(fig)

    def cosine_plots(plot_dir, lead, show, data, title, rows, stack_name) -> None:
        fig, axes = plt.subplots(len(rows), 1, figsize=(8.6, 3.1 * len(rows)), sharex=True)
        if len(rows) == 1:
            axes = [axes]
        for ax, (key, label, name) in zip(axes, rows):
            y = data[key][show]
            one, ax_one = plt.subplots(figsize=(8.6, 3.2))
            body = y[lead[show] >= 500]
            finite = body[np.isfinite(body)]
            ylim = None
            if finite.size:
                lo, hi = np.percentile(finite, [1, 99])
                pad = 0.12 * max(float(hi - lo), 1e-3)
                ylim = (float(lo - pad), float(hi + pad))
            for target in (ax, ax_one):
                target.plot(lead[show], y, lw=0.7, color="C0", label=label)
                target.axhline(0.0, color="0.4", lw=0.6)
                mark(target)
                target.set_ylabel("cosine")
                target.grid(True, alpha=0.25)
                target.legend(fontsize=8, frameon=False)
                if ylim is not None:
                    target.set_ylim(*ylim)
            ax_one.set_xlabel("lead")
            ax_one.set_title(f"{title}, {label}, axis scaled to leads after 500")
            one.tight_layout()
            one.savefig(plot_dir / name, dpi=140)
            plt.close(one)
        axes[-1].set_xlabel("lead")
        fig.suptitle(title, y=1.0)
        fig.tight_layout()
        fig.savefig(plot_dir / stack_name, dpi=140)
        plt.close(fig)

    title = f"stem {STEM}, {case['title']}, sums from lead 0"
    panel(
        "retention.png",
        title,
        (
            ("e_norm", r"$\|e\|$"),
            ("sum_u_norm", r"$\|\sum\epsilon^u\|$"),
            ("rho_norm", r"$\|\rho\|$"),
            ("R", r"$R=\|e\|-\|\sum\epsilon^u\|$"),
        ),
        "norm",
    )
    panel(
        "injections.png",
        title,
        (("eps_u_norm", r"$\|\epsilon^u\|$"),),
        "norm",
    )
    panel(
        "accumulations.png",
        title,
        (("sum_u_norm", r"$\|\sum\epsilon^u\|$"),),
        "norm",
    )
    cosine_plots(
        plot_dir,
        lead,
        show,
        data,
        title,
        (
            ("cos_e_rho", r"$\cos(e,\rho)$", "cos_e_rho.png"),
            ("cos_e_sum_u", r"$\cos(e,\sum\epsilon^u)$", "cos_e_sum_u.png"),
        ),
        "cosines.png",
    )
    for i, grid in enumerate(res):
        panel(
            f"level{i}_retention.png",
            f"{title}, {grid}$^2$",
            (
                (f"eta_norm_{i}", r"$\|\eta\|$"),
                (f"sum_z_norm_{i}", r"$\|\sum\epsilon^z\|$"),
                (f"rho_eta_norm_{i}", r"$\|\rho^{\eta}\|$"),
                (f"R_eta_{i}", r"$R^{\eta}$"),
            ),
            "norm",
        )
        panel(
            f"level{i}_injections.png",
            f"{title}, {grid}$^2$",
            (
                (f"eps_z_norm_{i}", r"$\|\epsilon^z\|$"),
                (f"xi_norm_{i}", r"$\|\xi\|$"),
                (f"nu_norm_{i}", r"$\|\nu\|$"),
            ),
            "norm",
        )
        panel(
            f"level{i}_accumulations.png",
            f"{title}, {grid}$^2$",
            (
                (f"sum_z_norm_{i}", r"$\|\sum\epsilon^z\|$"),
                (f"sum_xi_norm_{i}", r"$\|\sum\xi\|$"),
            ),
            "norm",
        )
        level_title = f"{title}, {grid}$^2$"
        cosine_plots(
            plot_dir,
            lead,
            show,
            data,
            level_title,
            (
                (f"cos_eta_rho_{i}", r"$\cos(\eta,\rho^{\eta})$", f"level{i}_cos_eta_rho.png"),
                (f"cos_eta_sum_{i}", r"$\cos(\eta,\sum\epsilon^z)$", f"level{i}_cos_eta_sum.png"),
                (f"cos_nu_sum_xi_{i}", r"$\cos(\nu,\sum\xi)$", f"level{i}_cos_nu_sum_xi.png"),
            ),
            f"level{i}_cosines.png",
        )

    with np.load(case["screen"]) as screen:
        stems = np.asarray(screen["ic_stem"], dtype=np.int64)
        row = int(np.where(stems == STEM)[0][0])
        high_e = np.asarray(screen["ar_E"][row], dtype=np.float64)
        coarse_e = np.asarray(screen["coarse_E"][row], dtype=np.float64)
        mu = float(np.asarray(screen["mu_E"]))
        sigma = float(np.asarray(screen["sigma_E"]))
        elead = np.asarray(screen["lead"], dtype=np.int64)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.plot(elead, high_e, lw=0.8, label="high-field kinetic energy")
    for i, grid in enumerate(res):
        ax.plot(elead, coarse_e[i], lw=0.8, label=f"{grid}$^2$ kinetic energy")
    ax.axhline(mu, color="0.3", lw=0.8, label=r"$\mu$")
    ax.axhline(mu + 5 * sigma, color="0.5", ls=":", lw=0.8, label=r"$\mu\pm 5\sigma$")
    ax.axhline(mu - 5 * sigma, color="0.5", ls=":", lw=0.8)
    mark(ax)
    ax.set_xlabel("lead")
    ax.set_ylabel("kinetic energy")
    ax.set_title(title)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "energy_band.png", dpi=140)
    plt.close(fig)
    print(f"wrote {plot_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", required=True, choices=tuple(CASES))
    p.add_argument("--mode", choices=("stream", "plot", "all"), default="all")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    case = CASES[args.case]
    if args.mode == "plot":
        run_plot(case)
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is not available")
    device = torch.device(args.device)
    if args.mode in ("stream", "all"):
        run_stream(case, device)
    if args.mode == "all":
        run_plot(case)


if __name__ == "__main__":
    main()
