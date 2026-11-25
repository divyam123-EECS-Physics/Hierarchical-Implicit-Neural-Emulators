#!/usr/bin/env python3
"""Kinetic energy of P and Q applied to the saved high-resolution predictions.

Wavenumber 5, L=2, TensorFloat-32 off screen. Stems are the ones that left
the band. P = D+ D and Q = I - P, with D the factor-8 block average.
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

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.set_float32_matmul_precision("highest")

from eval.eval_kinetic_energy_survival import kinetic_energy_torch, make_wavenumber_tensors
from l2_fd_jvp import apply_D, apply_Dplus

NORM = 10.0
N_STEPS = 62336
IMG = 256
DS = 8
ROOT = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off")
SCREEN = ROOT / "kinetic_energy_survival.npz"
STEMS = (91220, 96085)


def waves(device):
    return make_wavenumber_tensors(IMG, IMG, device)[:3]


def ke(field, w):
    return kinetic_energy_torch(field[:, 0] * NORM, *w).double().cpu().numpy()


def project(high):
    lifted = apply_Dplus(apply_D(high, DS), DS)
    return lifted, high - lifted


def series_path(stem: int) -> Path:
    return ROOT / "unstable" / f"stem_{stem}" / "pq_energy.npz"


def save_series(stem, done, e_high, e_p, e_q) -> None:
    path = series_path(stem)
    tmp = path.with_name("pq_energy.tmp.npz")
    np.savez_compressed(
        tmp,
        lead=np.arange(1, N_STEPS + 1, dtype=np.int64),
        done=np.asarray(done, dtype=np.int64),
        n_steps=np.asarray(N_STEPS, dtype=np.int64),
        E_high=np.asarray(e_high, dtype=np.float64),
        E_P=np.asarray(e_p, dtype=np.float64),
        E_Q=np.asarray(e_q, dtype=np.float64),
        stem=np.asarray(stem, dtype=np.int64),
    )
    os.replace(tmp, path)


def load_series(stem):
    e_high = np.full(N_STEPS, np.nan, dtype=np.float64)
    e_p = np.full(N_STEPS, np.nan, dtype=np.float64)
    e_q = np.full(N_STEPS, np.nan, dtype=np.float64)
    path = series_path(stem)
    if not path.is_file():
        return 0, e_high, e_p, e_q
    with np.load(path) as z:
        done = int(np.asarray(z["done"]))
        e_high[:done] = np.asarray(z["E_high"], dtype=np.float64)[:done]
        e_p[:done] = np.asarray(z["E_P"], dtype=np.float64)[:done]
        e_q[:done] = np.asarray(z["E_Q"], dtype=np.float64)[:done]
    print(f"stem {stem} resume at {done}", flush=True)
    return done, e_high, e_p, e_q


def run_stem(stem: int, device) -> None:
    done, e_high, e_p, e_q = load_series(stem)
    if done >= N_STEPS:
        print(f"stem {stem} already complete", flush=True)
        return
    pred = np.load(ROOT / "unstable" / f"stem_{stem}" / "pred_high.npy", mmap_mode="r")
    if pred.shape[0] < N_STEPS:
        raise RuntimeError(f"stem {stem} pred_high has {pred.shape[0]} steps")
    w = waves(device)
    batch = 8 if device.type == "cpu" else 32
    t0 = time.time()
    started = done
    while done < N_STEPS:
        stop = min(done + batch, N_STEPS)
        high = torch.from_numpy(np.array(pred[done:stop], dtype=np.float32, copy=True)).to(device)
        lifted, residual = project(high)
        e_high[done:stop] = ke(high, w)
        e_p[done:stop] = ke(lifted, w)
        e_q[done:stop] = ke(residual, w)
        done = stop
        if done == N_STEPS or done % 400 == 0:
            save_series(stem, done, e_high, e_p, e_q)
        if done == started + batch or done % 800 == 0 or done == N_STEPS:
            rate = (done - started) / max(time.time() - t0, 1e-6)
            print(f"stem {stem} {done}/{N_STEPS} {rate:.1f} step/s E_P={e_p[done-1]:.4f} E_Q={e_q[done-1]:.4f}", flush=True)
    print(f"wrote {series_path(stem)}", flush=True)


def exits() -> dict[int, int]:
    with np.load(SCREEN) as z:
        stems = np.asarray(z["ic_stem"])
        first = np.asarray(z["first_exit"])
        mu = float(np.asarray(z["mu_E"]))
        sigma = float(np.asarray(z["sigma_E"]))
    found = {int(s): int(e) + 1 for s, e in zip(stems, first) if int(e) >= 0}
    return found, mu, sigma


def plot_all() -> None:
    found, mu, sigma = exits()
    fig, axes = plt.subplots(len(STEMS), 2, figsize=(11.2, 3.5 * len(STEMS)), sharex=True)
    for row, stem in enumerate(STEMS):
        with np.load(series_path(stem)) as z:
            if int(z["done"]) < N_STEPS:
                raise RuntimeError(f"stem {stem} stopped at {int(z['done'])}")
            lead = np.asarray(z["lead"])
            e_p = np.asarray(z["E_P"], dtype=np.float64)
            e_q = np.asarray(z["E_Q"], dtype=np.float64)
            e_high = np.asarray(z["E_high"], dtype=np.float64)
        exit_lead = found[stem]
        left, right = axes[row]
        left.plot(lead, e_high, lw=0.6, color="0.55", label=r"$E(\hat u)$")
        left.plot(lead, e_p, lw=0.7, label=r"$E(P\hat u)$")
        left.axhline(mu, color="0.25", lw=0.7)
        left.axhline(mu + 5 * sigma, color="0.45", ls=":", lw=0.7)
        left.axhline(mu - 5 * sigma, color="0.45", ls=":", lw=0.7)
        right.plot(lead, e_q, lw=0.7, color="C1", label=r"$E(Q\hat u)$")
        for ax in (left, right):
            ax.axvline(exit_lead, color="C3", ls="--", lw=0.9, label=f"first exit {exit_lead}")
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8, frameon=False)
            ax.set_ylabel("kinetic energy")
        left.set_title(f"wavenumber 5, L=2, stem {stem}, coarse piece")
        right.set_title(f"stem {stem}, fine residual")
        print(
            f"stem {stem} P [{e_p.min():.3f}, {e_p.max():.3f}] Q [{e_q.min():.4f}, {e_q.max():.4f}]",
            flush=True,
        )
    axes[-1, 0].set_xlabel("lead")
    axes[-1, 1].set_xlabel("lead")
    fig.tight_layout()
    out = ROOT / "unstable_pq_energy.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("run", "plot", "all"), default="all")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    if args.mode in ("run", "all"):
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested and is not available")
        device = torch.device(args.device)
        for stem in STEMS:
            run_stem(stem, device)
    if args.mode in ("plot", "all"):
        plot_all()


if __name__ == "__main__":
    main()
