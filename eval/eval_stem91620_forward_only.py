#!/usr/bin/env python3
"""Forward-only injections, accumulations, and retention for stem 91620.

No Jacobian and no Jacobian-vector product. One teacher-forced network step
per lead, starting at lead 0. The sums are the same sums a from-zero run
would have. r_H and r_z are not computed.
"""

from __future__ import annotations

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

import eval_stem91620_task1_series as series
from l2_fd_jvp import apply_D, make_point, model_step
from l2_retention import _cos

STEM = series.STEM
NORM = series.NORM
DS = series.DS
N_STEPS = series.N_STEPS
IMG = series.IMG
RUN = series.RUN
OUT = RUN / "unstable" / f"stem_{STEM}" / "task1_forward_only"
PRED_HIGH = series.PRED_HIGH
PRED_COARSE = series.PRED_COARSE
SURVIVAL = series.SURVIVAL
ERRORS = series.ERRORS

# Exit from the band, return to the band, second exit, second return, late spike.
MARKS = (27995, 33072, 59606, 61923, 62305)
KEYS = (
    "e_norm",
    "eta_norm",
    "nu_norm",
    "eps_u_norm",
    "eps_z_norm",
    "xi_norm",
    "sum_u_norm",
    "sum_z_norm",
    "sum_xi_norm",
    "rho_norm",
    "rho_eta_norm",
    "R",
    "R_eta",
    "cos_e_rho",
    "cos_e_sum_u",
    "cos_eta_rho_eta",
    "cos_eta_sum_z",
    "cos_nu_sum_xi",
)


def _state_path() -> Path:
    return OUT / "state.pt"


def _series_path() -> Path:
    return OUT / "series.npz"


def _empty_series() -> dict[str, np.ndarray]:
    length = N_STEPS + 1
    return {key: np.full(length, np.nan, dtype=np.float64) for key in KEYS}


def _mark(ax) -> None:
    labeled = False
    for lead in MARKS:
        ax.axvline(lead, color="C3", ls="--", lw=0.9, label="burst boundary" if not labeled else None)
        labeled = True


def error_at(lead: int, frames, pred_h, pred_c, device, dtype):
    fine = torch.from_numpy(np.array(pred_h[lead - 1, 0], dtype=np.float32, copy=True)).to(
        device=device, dtype=dtype
    ).view(1, 1, IMG, IMG)
    coarse = torch.from_numpy(np.array(pred_c[lead - 1, 0], dtype=np.float32, copy=True)).to(
        device=device, dtype=dtype
    ).view(1, 1, IMG // DS, IMG // DS)
    e = fine - series._field(frames.omega(lead), device, dtype)
    eta = coarse - apply_D(series._field(frames.omega(lead + 1), device, dtype), DS)
    return e.detach(), eta.detach()


def record(store, index, e, eta, sum_u, sum_z, sum_xi, eps_u, eps_z, xi) -> None:
    rho = e - sum_u
    rho_eta = eta - sum_z
    nu = eta - apply_D(e, DS)
    e_norm = series.pnorm(e)
    eta_norm = series.pnorm(eta)
    sum_u_norm = series.pnorm(sum_u)
    sum_z_norm = series.pnorm(sum_z)
    store["e_norm"][index] = e_norm
    store["eta_norm"][index] = eta_norm
    store["nu_norm"][index] = series.pnorm(nu)
    store["eps_u_norm"][index] = series.pnorm(eps_u)
    store["eps_z_norm"][index] = series.pnorm(eps_z)
    store["xi_norm"][index] = series.pnorm(xi)
    store["sum_u_norm"][index] = sum_u_norm
    store["sum_z_norm"][index] = sum_z_norm
    store["sum_xi_norm"][index] = series.pnorm(sum_xi)
    store["rho_norm"][index] = series.pnorm(rho)
    store["rho_eta_norm"][index] = series.pnorm(rho_eta)
    store["R"][index] = e_norm - sum_u_norm
    store["R_eta"][index] = eta_norm - sum_z_norm
    store["cos_e_rho"][index] = _cos(e, rho)
    store["cos_e_sum_u"][index] = _cos(e, sum_u)
    store["cos_eta_rho_eta"][index] = _cos(eta, rho_eta)
    store["cos_eta_sum_z"][index] = _cos(eta, sum_z)
    store["cos_nu_sum_xi"][index] = _cos(nu, sum_xi)


def save_checkpoint(steps_done, store, sum_u, sum_z, sum_xi) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    blob = {
        "steps_done": int(steps_done),
        "n_steps": int(N_STEPS),
        "series": {key: np.asarray(val) for key, val in store.items()},
        "sum_u": sum_u.detach().cpu(),
        "sum_z": sum_z.detach().cpu(),
        "sum_xi": sum_xi.detach().cpu(),
    }
    tmp = OUT / "state.tmp.pt"
    torch.save(blob, tmp)
    os.replace(tmp, _state_path())
    arrays = {key: np.asarray(val) for key, val in store.items()}
    arrays["steps_done"] = np.asarray(steps_done, dtype=np.int64)
    arrays["n_steps"] = np.asarray(N_STEPS, dtype=np.int64)
    arrays["lead"] = np.arange(N_STEPS + 1, dtype=np.int64)
    arrays["mark_leads"] = np.asarray(MARKS, dtype=np.int64)
    arrays["stem"] = np.asarray(STEM, dtype=np.int64)
    tmp_np = OUT / "series.tmp.npz"
    np.savez_compressed(tmp_np, **arrays)
    os.replace(tmp_np, _series_path())


def load_checkpoint(device, dtype):
    path = _state_path()
    store = _empty_series()
    if not path.is_file():
        return 0, store, None, None, None
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    if int(blob["n_steps"]) != N_STEPS:
        raise RuntimeError(f"checkpoint n_steps {blob['n_steps']} != {N_STEPS}")
    for key, val in blob["series"].items():
        store[key] = np.asarray(val, dtype=np.float64)
    sum_u = blob["sum_u"].to(device=device, dtype=dtype)
    sum_z = blob["sum_z"].to(device=device, dtype=dtype)
    sum_xi = blob["sum_xi"].to(device=device, dtype=dtype)
    print(f"resume at step {int(blob['steps_done'])}", flush=True)
    return int(blob["steps_done"]), store, sum_u, sum_z, sum_xi


def run_stream(device) -> None:
    model, ema, dtype = series.load_bundle(device)
    steps_done, store, sum_u, sum_z, sum_xi = load_checkpoint(device, dtype)
    if steps_done >= N_STEPS:
        print("forward pass already complete", flush=True)
        save_checkpoint(steps_done, store, sum_u, sum_z, sum_xi)
        return
    frames = series.FrameCache()
    pred_h = np.load(PRED_HIGH, mmap_mode="r")
    pred_c = np.load(PRED_COARSE, mmap_mode="r")
    zero_e = torch.zeros(1, 1, IMG, IMG, device=device, dtype=dtype)
    zero_eta = torch.zeros(1, 1, IMG // DS, IMG // DS, device=device, dtype=dtype)
    if sum_u is None:
        sum_u = torch.zeros_like(zero_e)
        sum_z = torch.zeros_like(zero_eta)
        sum_xi = torch.zeros_like(zero_eta)
    if steps_done == 0 and not np.isfinite(store["e_norm"][0]):
        record(store, 0, zero_e, zero_eta, sum_u, sum_z, sum_xi, zero_e, zero_eta, zero_eta)
        save_checkpoint(0, store, sum_u, sum_z, sum_xi)
    t0 = time.time()
    started = steps_done
    for n in range(steps_done, N_STEPS):
        point = make_point(
            [frames.omega(n), frames.omega(n + 1), frames.omega(n + 2)],
            model,
            device,
            dtype,
            NORM,
        )
        with torch.inference_mode():
            g, h = model_step(ema, point.u, point.z, point.t)
        eps_u = (g - point.u_next).detach()
        eps_z = (h - point.z_next).detach()
        xi = (eps_z - apply_D(eps_u, DS)).detach()
        sum_u = (sum_u + eps_u).detach()
        sum_z = (sum_z + eps_z).detach()
        sum_xi = (sum_xi + xi).detach()
        e, eta = error_at(n + 1, frames, pred_h, pred_c, device, dtype)
        record(store, n + 1, e, eta, sum_u, sum_z, sum_xi, eps_u, eps_z, xi)
        steps_done = n + 1
        if steps_done % 200 == 0 or steps_done == N_STEPS:
            save_checkpoint(steps_done, store, sum_u, sum_z, sum_xi)
        if steps_done == started + 1 or steps_done % 50 == 0:
            rate = (steps_done - started) / max(time.time() - t0, 1e-6)
            print(
                f"step {steps_done}/{N_STEPS} lead {steps_done} {rate:.2f} step/s "
                f"e={store['e_norm'][steps_done]:.4e} R={store['R'][steps_done]:.4e}",
                flush=True,
            )
    print(f"wrote {_series_path()}", flush=True)


def run_plot() -> None:
    path = _series_path()
    with np.load(path) as z:
        done = int(np.asarray(z["steps_done"]))
        n_steps = int(np.asarray(z["n_steps"]))
        lead = np.asarray(z["lead"])
        data = {key: np.asarray(z[key], dtype=np.float64) for key in KEYS}
    if done < n_steps:
        raise RuntimeError(f"forward pass stopped at {done}/{n_steps}")
    plot_dir = OUT / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    show = lead >= 1

    def panel(name, title, rows, ylabel):
        fig, ax = plt.subplots(figsize=(8.6, 4.6))
        for key, label in rows:
            ax.plot(lead[show], data[key][show], lw=0.8, label=label)
        _mark(ax)
        ax.set_xlabel("lead")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8, frameon=False)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(plot_dir / name, dpi=140)
        plt.close(fig)

    panel(
        "retention.png",
        r"Retention from lead 0, no Jacobian",
        (
            ("e_norm", r"$\|e\|$"),
            ("sum_u_norm", r"$\|\sum\epsilon^u\|$"),
            ("rho_norm", r"$\|\rho\|=\|e-\sum\epsilon^u\|$"),
            ("R", r"$R=\|e\|-\|\sum\epsilon^u\|$"),
        ),
        "norm",
    )
    panel(
        "latent_retention.png",
        r"Pooled retention from lead 0, no Jacobian",
        (
            ("eta_norm", r"$\|\eta\|$"),
            ("sum_z_norm", r"$\|\sum\epsilon^z\|$"),
            ("rho_eta_norm", r"$\|\eta-\sum\epsilon^z\|$"),
            ("R_eta", r"$\|\eta\|-\|\sum\epsilon^z\|$"),
        ),
        "norm",
    )
    panel(
        "injections.png",
        r"One-step injections, no Jacobian",
        (
            ("eps_u_norm", r"$\|\epsilon^u\|$"),
            ("eps_z_norm", r"$\|\epsilon^z\|$"),
            ("xi_norm", r"$\|\xi\|$"),
        ),
        "norm",
    )
    panel(
        "accumulations.png",
        r"Accumulated injections from lead 0",
        (
            ("sum_u_norm", r"$\|\sum\epsilon^u\|$"),
            ("sum_z_norm", r"$\|\sum\epsilon^z\|$"),
            ("sum_xi_norm", r"$\|\sum\xi\|$"),
        ),
        "norm",
    )
    cos_rows = (
        ("cos_e_rho", r"$\cos(e,\rho)$", "cos_e_rho.png"),
        ("cos_e_sum_u", r"$\cos(e,\sum\epsilon^u)$", "cos_e_sum_u.png"),
        ("cos_eta_rho_eta", r"$\cos(\eta,\eta-\sum\epsilon^z)$", "cos_eta_rho_eta.png"),
        ("cos_eta_sum_z", r"$\cos(\eta,\sum\epsilon^z)$", "cos_eta_sum_z.png"),
        ("cos_nu_sum_xi", r"$\cos(\nu,\sum\xi)$", "cos_nu_sum_xi.png"),
    )
    fig, axes = plt.subplots(len(cos_rows), 1, figsize=(8.6, 10.5), sharex=True)
    for ax, (key, label, name) in zip(axes, cos_rows):
        y = data[key][show]
        one, ax_one = plt.subplots(figsize=(8.6, 3.2))
        for target in (ax, ax_one):
            target.plot(lead[show], y, lw=0.7, color="C0", label=label)
            target.axhline(0.0, color="0.4", lw=0.6)
            _mark(target)
            target.set_ylabel("cosine")
            target.grid(True, alpha=0.25)
            target.legend(fontsize=8, frameon=False)
            body = y[lead[show] >= 500]
            finite = body[np.isfinite(body)]
            if finite.size:
                lo, hi = np.percentile(finite, [1, 99])
                pad = 0.12 * max(float(hi - lo), 1e-3)
                target.set_ylim(float(lo - pad), float(hi + pad))
        ax_one.set_xlabel("lead")
        ax_one.set_title(label + r", axis scaled to leads after 500")
        one.tight_layout()
        one.savefig(plot_dir / name, dpi=140)
        plt.close(one)
    axes[-1].set_xlabel("lead")
    fig.suptitle(r"Alignment of the error with the accumulated injection", y=1.0)
    fig.tight_layout()
    fig.savefig(plot_dir / "cosines.png", dpi=140)
    plt.close(fig)

    with np.load(SURVIVAL) as screen:
        row = int(np.where(np.asarray(screen["ic_stem"]) == STEM)[0][0])
        high_e = np.asarray(screen["ar_E"][row], dtype=np.float64)
        mu = float(np.asarray(screen["mu_E"]))
        sigma = float(np.asarray(screen["sigma_E"]))
        elead = np.asarray(screen["lead"], dtype=np.int64)
    with np.load(ERRORS) as err:
        coarse_e = np.asarray(err["ke_coarse"][0], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.plot(elead, high_e, lw=0.8, label="high-field kinetic energy")
    ax.plot(elead, coarse_e, lw=0.8, label="coarse kinetic energy")
    ax.axhline(mu, color="0.3", lw=0.8, label=r"$\mu$")
    ax.axhline(mu + 5 * sigma, color="0.5", ls=":", lw=0.8, label=r"$\mu\pm 5\sigma$")
    ax.axhline(mu - 5 * sigma, color="0.5", ls=":", lw=0.8)
    _mark(ax)
    ax.set_xlabel("lead")
    ax.set_ylabel("kinetic energy")
    ax.set_title(rf"stem {STEM}, burst boundaries")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "energy_band.png", dpi=140)
    plt.close(fig)
    print(f"wrote {plot_dir}", flush=True)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("stream", "plot", "all"), default="all")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    if args.mode == "plot":
        run_plot()
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is not available")
    device = torch.device(args.device)
    if args.mode in ("stream", "all"):
        run_stream(device)
    if args.mode == "all":
        run_plot()


if __name__ == "__main__":
    main()
