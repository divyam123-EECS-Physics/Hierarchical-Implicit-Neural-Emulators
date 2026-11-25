#!/usr/bin/env python3
"""300,000-step kinetic-energy rollout of wavenumber-5 L=2 stem 91620.

Free AR, energy only. No field dumps and no DNS after the initial condition.
The band is the long-horizon reference already used for this stem.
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
import torch
from tqdm import tqdm

from eval.eval_jacobian_manual_mse_plus import load_model as load_l2
from eval.eval_kinetic_energy_survival import SIGMA_MULT, kinetic_energy_torch, make_wavenumber_tensors
from eval.eval_long_ar_ke_evalspan import load_high
from eval.eval_long_horizon_cases import field_energy, frame_path, init_latents, step_latents

STEM = 91620
N_STEPS = 300_000
IMG = 256
NORM = 10.0
FLUSH = 1000
PREFIX = 62336
PREFIX_TOL = 1e-4
ACF_MAX_LAG = 100_000

CHECKPOINT = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/checkpoint-last.pth")
DATA = Path("/global/homes/d/divyam/TACSLAB/k5_data")
SCREEN = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off/kinetic_energy_survival.npz")
OUT = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_300k_stem91620")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-steps", type=int, default=N_STEPS)
    p.add_argument("--flush-every", type=int, default=FLUSH)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--save-dir", type=Path, default=OUT)
    p.add_argument("--mode", choices=("roll", "analyze", "all"), default="all")
    return p.parse_args()


def load_band() -> tuple[float, float]:
    with np.load(SCREEN) as z:
        mu = float(np.asarray(z["mu_E"]))
        sigma = float(np.asarray(z["sigma_E"]))
        stems = np.asarray(z["ic_stem"], dtype=np.int64)
        row = int(np.where(stems == STEM)[0][0])
        prefix = np.asarray(z["ar_E"][row], dtype=np.float64)
    if prefix.shape[0] != PREFIX:
        raise RuntimeError(f"screen row has {prefix.shape[0]} leads, expected {PREFIX}")
    return mu, sigma


def screen_prefix() -> np.ndarray:
    with np.load(SCREEN) as z:
        stems = np.asarray(z["ic_stem"], dtype=np.int64)
        row = int(np.where(stems == STEM)[0][0])
        return np.asarray(z["ar_E"][row], dtype=np.float64)


def save_state(path: Path, done: int, energies: np.ndarray, state: dict, model) -> None:
    payload = {
        "done": int(done),
        "energies": np.asarray(energies, dtype=np.float64),
        "high": state["high"].detach().cpu(),
        "coarses": [c.detach().cpu() for c in state["coarses"]],
        "stem": int(STEM),
        "n_steps": int(energies.shape[0]),
    }
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_state(path: Path, device: torch.device, model) -> tuple[int, np.ndarray, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    energies = np.asarray(payload["energies"], dtype=np.float64)
    done = int(payload["done"])
    state = {
        "high": payload["high"].to(device),
        "coarses": [c.to(device) for c in payload["coarses"]],
        "t": float(model.num_coarse)
        * torch.ones(1, device=device, dtype=payload["high"].dtype),
    }
    return done, energies, state


@torch.no_grad()
def roll(args: argparse.Namespace) -> Path:
    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    out = Path(args.save_dir)
    out.mkdir(parents=True, exist_ok=True)
    mu, sigma = load_band()
    model, ema = load_l2(str(CHECKPOINT), device)
    waves = make_wavenumber_tensors(IMG, IMG, device)[:3]
    state_path = out / "state.pt"
    energy_path = out / "kinetic_energy.npz"
    n_steps = int(args.n_steps)
    if state_path.is_file():
        done, energies, state = load_state(state_path, device, model)
        if energies.shape[0] != n_steps:
            raise RuntimeError(f"checkpoint n_steps {energies.shape[0]} != {n_steps}")
        print(f"resume at step {done}/{n_steps}", flush=True)
    else:
        high = load_high(str(frame_path(DATA, STEM)), NORM, device)
        state = init_latents("l2", ema, model, high)
        energies = np.full(n_steps, np.nan, dtype=np.float64)
        done = 0
    print(
        f"host={os.uname().nodename} stem={STEM} n_steps={n_steps} "
        f"mu={mu:.8g} sigma={sigma:.8g} device={device}",
        flush=True,
    )
    for step in tqdm(range(done, n_steps), desc=f"ke {STEM}"):
        step_latents("l2", ema, state)
        energies[step] = float(field_energy(state["high"], NORM, waves)[0])
        done = step + 1
        if done == n_steps or done % int(args.flush_every) == 0:
            save_state(state_path, done, energies, state, model)
            np.savez_compressed(
                energy_path,
                lead=np.arange(1, n_steps + 1, dtype=np.int64),
                ar_E=energies,
                mu_E=np.asarray(mu),
                sigma_E=np.asarray(sigma),
                sigma_mult=np.asarray(SIGMA_MULT),
                band_lo=np.asarray(mu - SIGMA_MULT * sigma),
                band_hi=np.asarray(mu + SIGMA_MULT * sigma),
                stem=np.asarray(STEM, dtype=np.int64),
                n_steps_done=np.asarray(done, dtype=np.int64),
                checkpoint=np.asarray(str(CHECKPOINT)),
            )
            print(f"checkpoint {done}/{n_steps} E={energies[done - 1]:.6g}", flush=True)
    print(f"KE_300K_DONE stem={STEM} steps={done}", flush=True)
    return energy_path


def excursions(outside: np.ndarray, lead: np.ndarray) -> dict:
    """Contiguous outside segments. Gaps are start-to-start."""
    starts = []
    lengths = []
    in_run = False
    start = 0
    for i, bad in enumerate(outside):
        if bad and not in_run:
            in_run = True
            start = i
        elif (not bad) and in_run:
            starts.append(int(lead[start]))
            lengths.append(i - start)
            in_run = False
    if in_run:
        starts.append(int(lead[start]))
        lengths.append(len(outside) - start)
    starts_a = np.asarray(starts, dtype=np.int64)
    lengths_a = np.asarray(lengths, dtype=np.int64)
    gaps = np.diff(starts_a).astype(np.float64) if starts_a.size > 1 else np.asarray([], dtype=np.float64)
    return {"start": starts_a, "length": lengths_a, "gap": gaps}


def acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    n = x.size
    if n < 2:
        return np.asarray([1.0], dtype=np.float64)
    max_lag = min(int(max_lag), n - 1)
    denom = float(np.dot(x, x))
    if denom == 0.0:
        return np.full(max_lag + 1, np.nan, dtype=np.float64)
    # FFT autocorrelation, then normalize by lag-0.
    nfft = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(x, n=nfft)
    corr = np.fft.irfft(fx * np.conjugate(fx), n=nfft)[: max_lag + 1]
    return corr / corr[0]


def analyze(args: argparse.Namespace) -> None:
    out = Path(args.save_dir)
    energy_path = out / "kinetic_energy.npz"
    if not energy_path.is_file():
        raise FileNotFoundError(energy_path)
    with np.load(energy_path) as z:
        lead = np.asarray(z["lead"], dtype=np.int64)
        energies = np.asarray(z["ar_E"], dtype=np.float64)
        mu = float(np.asarray(z["mu_E"]))
        sigma = float(np.asarray(z["sigma_E"]))
        done = int(np.asarray(z["n_steps_done"]))
    if done < int(args.n_steps) or not np.all(np.isfinite(energies[:done])):
        raise RuntimeError(f"rollout incomplete: done={done} n_steps={args.n_steps}")
    energies = energies[: int(args.n_steps)]
    lead = lead[: int(args.n_steps)]

    ref = screen_prefix()
    gap = float(np.max(np.abs(energies[:PREFIX] - ref)))
    print(f"prefix_max_abs={gap:.6e} tol={PREFIX_TOL:g}", flush=True)
    if gap > PREFIX_TOL:
        raise RuntimeError(f"prefix disagrees with the saved screen by {gap:.6e}")

    lo, hi = mu - SIGMA_MULT * sigma, mu + SIGMA_MULT * sigma
    outside = (energies < lo) | (energies > hi)
    exc = excursions(outside, lead)
    centered = energies - mu
    acf_e = acf(centered, ACF_MAX_LAG)
    acf_o = acf(outside.astype(np.float64), ACF_MAX_LAG)
    lags = np.arange(acf_e.size, dtype=np.int64)

    def peak_lag(curve: np.ndarray) -> int:
        if curve.size < 3 or not np.isfinite(curve[1:]).any():
            return -1
        return int(1 + np.nanargmax(curve[1:]))

    peak_e = peak_lag(acf_e)
    peak_o = peak_lag(acf_o)
    np.savez_compressed(
        out / "periodicity.npz",
        lead=lead,
        ar_E=energies,
        outside=outside.astype(np.uint8),
        excursion_start=exc["start"],
        excursion_length=exc["length"],
        excursion_gap=exc["gap"],
        acf_energy=acf_e,
        acf_outside=acf_o,
        acf_lag=lags,
        peak_lag_energy=np.asarray(peak_e, dtype=np.int64),
        peak_lag_outside=np.asarray(peak_o, dtype=np.int64),
        prefix_max_abs=np.asarray(gap),
        mu_E=np.asarray(mu),
        sigma_E=np.asarray(sigma),
        n_excursions=np.asarray(exc["start"].size, dtype=np.int64),
    )

    x_stride = max(1, lead.size // 4000)
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    ax.plot(lead[::x_stride], energies[::x_stride], color="C0", lw=0.7, label="high-field $E$")
    ax.axhline(mu, color="k", lw=1.1, label=r"$\mu_E$")
    ax.axhline(lo, color="k", ls="--", lw=1.0, label=rf"$\mu_E \pm {SIGMA_MULT:g}\sigma_E$")
    ax.axhline(hi, color="k", ls="--", lw=1.0)
    if outside.any():
        ax.scatter(
            lead[outside],
            energies[outside],
            s=4,
            c="C3",
            alpha=0.35,
            linewidths=0,
            label="outside band",
            zorder=3,
        )
    ax.set_xlabel("lead (autoregressive step)")
    ax.set_ylabel("kinetic energy $E$")
    ax.set_title(f"stem {STEM}, $k_f=5$, L=2, {energies.size} steps")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.savefig(out / "kinetic_energy_vs_lead.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True, constrained_layout=True)
    axes[0].plot(lags, acf_e, color="C0", lw=0.9)
    if peak_e > 0:
        axes[0].axvline(peak_e, color="C3", ls=":", lw=1.0, label=f"peak lag {peak_e}")
        axes[0].legend(fontsize=8, frameon=False)
    axes[0].set_ylabel(r"ACF$(E-\mu)$")
    axes[0].set_title("autocorrelation")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(lags, acf_o, color="C1", lw=0.9)
    if peak_o > 0:
        axes[1].axvline(peak_o, color="C3", ls=":", lw=1.0, label=f"peak lag {peak_o}")
        axes[1].legend(fontsize=8, frameon=False)
    axes[1].set_ylabel("ACF(outside)")
    axes[1].set_xlabel("lag (leads)")
    axes[1].grid(True, alpha=0.3)
    fig.savefig(out / "autocorrelation_vs_lag.png", dpi=150)
    plt.close(fig)

    n_exc = int(exc["start"].size)
    med_len = float(np.median(exc["length"])) if n_exc else float("nan")
    med_gap = float(np.median(exc["gap"])) if exc["gap"].size else float("nan")
    print(
        f"excursions={n_exc} median_length={med_len:.6g} median_gap={med_gap:.6g} "
        f"acf_peak_E={peak_e} acf_peak_outside={peak_o}",
        flush=True,
    )
    print(f"wrote {out / 'kinetic_energy_vs_lead.png'}", flush=True)
    print(f"wrote {out / 'autocorrelation_vs_lag.png'}", flush=True)
    print(f"wrote {out / 'periodicity.npz'}", flush=True)


def main() -> None:
    args = parse_args()
    if args.n_steps < PREFIX:
        raise ValueError(f"n-steps must be >= {PREFIX}, got {args.n_steps}")
    if args.mode in ("roll", "all"):
        roll(args)
    if args.mode in ("analyze", "all"):
        analyze(args)


if __name__ == "__main__":
    main()
