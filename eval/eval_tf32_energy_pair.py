#!/usr/bin/env python3
"""One free energy rollout of wavenumber-5 L=2 stem 91620, TF32 on or off.

The two processes are launched separately so the flag is set before any CUDA
work. --mode plot draws both finished energies on one axis.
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
import torch

from eval.eval_kinetic_energy_survival import kinetic_energy_torch, make_wavenumber_tensors
from eval.eval_long_horizon_cases import frame_path, init_latents, load_norm_frame, step_latents
from eval.eval_jacobian_manual_mse_plus import load_model as load_l2

STEM = 91620
N_STEPS = 62336
IMG = 256
NORM = 10.0
CKPT = "/pscratch/sd/d/divyam/hine_runs/k5/l2/checkpoint-last.pth"
DATA = Path("/pscratch/sd/d/divyam/training_data/paper_nx256_fkx5")
SCREEN = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off/kinetic_energy_survival.npz")
OUT = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/tf32_pair_stem91620")


def configure(tf32_on: bool) -> None:
    torch.backends.cudnn.benchmark = False
    if tf32_on:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    print(
        f"tf32_on={tf32_on} matmul={torch.backends.cuda.matmul.allow_tf32} "
        f"cudnn={torch.backends.cudnn.allow_tf32} "
        f"precision={torch.get_float32_matmul_precision()}",
        flush=True,
    )


def dest(name: str) -> Path:
    return OUT / name


def save_checkpoint(name: str, done: int, energy: np.ndarray, state, tf32_on: bool) -> None:
    folder = dest(name)
    folder.mkdir(parents=True, exist_ok=True)
    blob = {
        "done": int(done),
        "n_steps": int(N_STEPS),
        "tf32_on": bool(tf32_on),
        "energy": np.asarray(energy),
        "high": state["high"].detach().cpu(),
        "coarses": [c.detach().cpu() for c in state["coarses"]],
    }
    tmp = folder / "state.tmp.pt"
    torch.save(blob, tmp)
    os.replace(tmp, folder / "state.pt")
    tmp_np = folder / "energy.tmp.npz"
    np.savez_compressed(
        tmp_np,
        lead=np.arange(1, N_STEPS + 1, dtype=np.int64),
        energy=np.asarray(energy, dtype=np.float64),
        done=np.asarray(done, dtype=np.int64),
        n_steps=np.asarray(N_STEPS, dtype=np.int64),
        tf32_on=np.asarray(tf32_on),
        stem=np.asarray(STEM, dtype=np.int64),
    )
    os.replace(tmp_np, folder / "energy.npz")


def load_checkpoint(name: str, device, dtype):
    path = dest(name) / "state.pt"
    energy = np.full(N_STEPS, np.nan, dtype=np.float64)
    if not path.is_file():
        return 0, energy, None
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    energy[: int(blob["done"])] = np.asarray(blob["energy"], dtype=np.float64)[: int(blob["done"])]
    state = {
        "high": blob["high"].to(device=device, dtype=dtype),
        "coarses": [c.to(device=device, dtype=dtype) for c in blob["coarses"]],
        "t": None,
    }
    print(f"{name} resume at {int(blob['done'])}", flush=True)
    return int(blob["done"]), energy, state


def roll(name: str, tf32_on: bool, device_name: str) -> None:
    configure(tf32_on)
    device = torch.device(device_name)
    model, ema = load_l2(CKPT, device)
    dtype = next(ema.parameters()).dtype
    done, energy, state = load_checkpoint(name, device, dtype)
    if done >= N_STEPS:
        print(f"{name} already complete", flush=True)
        return
    if state is None:
        state = init_latents("l2", ema, model, load_norm_frame(frame_path(DATA, STEM), NORM, device))
    state["t"] = float(model.num_coarse) * torch.ones(1, device=device, dtype=dtype)
    waves = make_wavenumber_tensors(IMG, IMG, device)[:3]
    t0 = time.time()
    started = done
    for step in range(done, N_STEPS):
        step_latents("l2", ema, state)
        omega = state["high"][:, 0] * NORM
        energy[step] = float(kinetic_energy_torch(omega, *waves).double().cpu()[0])
        done = step + 1
        if done % 200 == 0 or done == N_STEPS:
            save_checkpoint(name, done, energy, state, tf32_on)
        if done == started + 1 or done % 50 == 0:
            rate = (done - started) / max(time.time() - t0, 1e-6)
            print(f"{name} {done}/{N_STEPS} {rate:.2f} step/s E={energy[step]:.4f}", flush=True)
    print(f"wrote {dest(name) / 'energy.npz'}", flush=True)


def plot() -> None:
    off_path = dest("tf32_off") / "energy.npz"
    on_path = dest("tf32_on") / "energy.npz"
    with np.load(off_path) as z:
        if int(z["done"]) < N_STEPS:
            raise RuntimeError(f"tf32_off stopped at {int(z['done'])}")
        lead = np.asarray(z["lead"])
        off = np.asarray(z["energy"], dtype=np.float64)
    with np.load(on_path) as z:
        if int(z["done"]) < N_STEPS:
            raise RuntimeError(f"tf32_on stopped at {int(z['done'])}")
        on = np.asarray(z["energy"], dtype=np.float64)
    with np.load(SCREEN) as z:
        mu = float(np.asarray(z["mu_E"]))
        sigma = float(np.asarray(z["sigma_E"]))
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.plot(lead, off, lw=0.7, label="TF32 off, float32 mantissa")
    ax.plot(lead, on, lw=0.7, label="TF32 on")
    ax.axhline(mu, color="0.2", lw=0.8, label=r"$\mu$")
    ax.axhline(mu + 5 * sigma, color="0.45", ls=":", lw=0.8, label=r"$\mu\pm 5\sigma$")
    ax.axhline(mu - 5 * sigma, color="0.45", ls=":", lw=0.8)
    ax.set_xlabel("lead")
    ax.set_ylabel("kinetic energy")
    ax.set_title("wavenumber 5, L=2, stem 91620, same initial condition")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    plot_path = OUT / "energy_tf32_on_off.png"
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)
    gap = float(np.max(np.abs(on - off)))
    print(f"wrote {plot_path} max |on-off|={gap:.6e}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tf32", choices=("on", "off"))
    p.add_argument("--mode", choices=("roll", "plot"), default="roll")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    if args.mode == "plot":
        plot()
        return
    if args.tf32 is None:
        raise SystemExit("--tf32 on|off is required for a rollout")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is not available")
    roll("tf32_off" if args.tf32 == "off" else "tf32_on", args.tf32 == "on", args.device)


if __name__ == "__main__":
    main()
