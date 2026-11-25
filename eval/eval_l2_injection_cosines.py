#!/usr/bin/env python3
"""One-step injection norms and their cosines with the free-rollout errors.

Wavenumber 5, L=2. Stem 91620 uses the saved free rollout. Stem 91625 is rolled
again because its fields were not saved. No Jacobian.
"""

from __future__ import annotations

import os
import sys
import time
import zipfile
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

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.set_float32_matmul_precision("highest")

from eval.eval_long_horizon_cases import IMG, frame_path, init_latents, load_l2, load_norm_frame, step_latents
from eval_stem91620_task1_series import NORM, STRIDE, pnorm
from l2_fd_jvp import apply_D, make_point, model_step
from l2_retention import _cos

N_STEPS = 62336
DS = 8
DATA = Path("/pscratch/sd/d/divyam/training_data/paper_nx256_fkx5")
CKPT = "/pscratch/sd/d/divyam/hine_runs/k5/l2/checkpoint-last.pth"
PRED = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off/unstable/stem_91620")
OUT = Path("/pscratch/sd/d/divyam/hine_runs/pq_prediction_energy/k5_l2")
MARKS = (27995, 33072, 59606, 61923, 62305)
STEMS = {91620: "unstable", 91625: "stable"}

NORM_KEYS = ("eps_u_norm", "eps_z_norm")
COS_KEYS = (
    "cos_e_eps_u",
    "cos_rho_eps_u",
    "cos_eps_u_sum_u",
    "cos_eta_eps_z",
    "cos_rho_eta_eps_z",
    "cos_eps_z_sum_z",
    "cos_nu_xi",
    "cos_xi_sum_xi",
    "cos_deps_eps_z",
    "cos_e_rho",
    "cos_e_sum_u",
    "cos_eta_rho_eta",
    "cos_eta_sum_z",
    "cos_nu_sum_xi",
)
KEYS = NORM_KEYS + COS_KEYS
COS_ROWS = (
    ("cos_e_eps_u", r"$\cos(e,\epsilon^u)$", "cos_e_eps_u.png"),
    ("cos_rho_eps_u", r"$\cos(\rho,\epsilon^u)$", "cos_rho_eps_u.png"),
    ("cos_eps_u_sum_u", r"$\cos(\epsilon^u,\sum\epsilon^u)$", "cos_eps_u_sum_u.png"),
    ("cos_eta_eps_z", r"$\cos(\eta,\epsilon^z)$", "cos_eta_eps_z.png"),
    ("cos_rho_eta_eps_z", r"$\cos(\rho^{\eta},\epsilon^z)$", "cos_rho_eta_eps_z.png"),
    ("cos_eps_z_sum_z", r"$\cos(\epsilon^z,\sum\epsilon^z)$", "cos_eps_z_sum_z.png"),
    ("cos_nu_xi", r"$\cos(\nu,\xi)$", "cos_nu_xi.png"),
    ("cos_xi_sum_xi", r"$\cos(\xi,\sum\xi)$", "cos_xi_sum_xi.png"),
    ("cos_deps_eps_z", r"$\cos(D\epsilon^u,\epsilon^z)$", "cos_deps_eps_z.png"),
    ("cos_e_rho", r"$\cos(e,\rho)$", "cos_e_rho.png"),
    ("cos_e_sum_u", r"$\cos(e,\sum\epsilon^u)$", "cos_e_sum_u.png"),
    ("cos_eta_rho_eta", r"$\cos(\eta,\rho^{\eta})$", "cos_eta_rho_eta.png"),
    ("cos_eta_sum_z", r"$\cos(\eta,\sum\epsilon^z)$", "cos_eta_sum_z.png"),
    ("cos_nu_sum_xi", r"$\cos(\nu,\sum\xi)$", "cos_nu_sum_xi.png"),
)


class Frames:
    def __init__(self, stem: int) -> None:
        self.stem = int(stem)
        self._cache: dict[int, np.ndarray] = {}

    def omega(self, index: int) -> np.ndarray:
        hit = self._cache.get(index)
        if hit is None:
            path = frame_path(DATA, self.stem + STRIDE * index)
            hit = np.asarray(scipy.io.loadmat(path)["Omega"], dtype=np.float32)
            self._cache[index] = hit
            for key in list(self._cache):
                if key < index - 4:
                    del self._cache[key]
        return hit


def empty() -> dict[str, np.ndarray]:
    return {key: np.full(N_STEPS + 1, np.nan, dtype=np.float64) for key in KEYS}


def record(store, index, e, eta, sum_u, sum_z, sum_xi, eps_u, eps_z, xi) -> None:
    rho = e - sum_u
    rho_eta = eta - sum_z
    nu = eta - apply_D(e, DS)
    store["eps_u_norm"][index] = pnorm(eps_u)
    store["eps_z_norm"][index] = pnorm(eps_z)
    store["cos_e_eps_u"][index] = _cos(e, eps_u)
    store["cos_rho_eps_u"][index] = _cos(rho, eps_u)
    store["cos_eps_u_sum_u"][index] = _cos(eps_u, sum_u)
    store["cos_eta_eps_z"][index] = _cos(eta, eps_z)
    store["cos_rho_eta_eps_z"][index] = _cos(rho_eta, eps_z)
    store["cos_eps_z_sum_z"][index] = _cos(eps_z, sum_z)
    store["cos_nu_xi"][index] = _cos(nu, xi)
    store["cos_xi_sum_xi"][index] = _cos(xi, sum_xi)
    store["cos_deps_eps_z"][index] = _cos(apply_D(eps_u, DS), eps_z)
    store["cos_e_rho"][index] = _cos(e, rho)
    store["cos_e_sum_u"][index] = _cos(e, sum_u)
    store["cos_eta_rho_eta"][index] = _cos(eta, rho_eta)
    store["cos_eta_sum_z"][index] = _cos(eta, sum_z)
    store["cos_nu_sum_xi"][index] = _cos(nu, sum_xi)


def dest(stem: int) -> Path:
    return OUT / f"stem_{stem}"


def save_checkpoint(stem, done, store, sum_u, sum_z, sum_xi, state=None) -> None:
    out = dest(stem)
    out.mkdir(parents=True, exist_ok=True)
    blob = {
        "done": int(done),
        "n_steps": int(N_STEPS),
        "series": {key: np.asarray(val) for key, val in store.items()},
        "sum_u": sum_u.detach().cpu(),
        "sum_z": sum_z.detach().cpu(),
        "sum_xi": sum_xi.detach().cpu(),
    }
    if state is not None:
        blob["high"] = state["high"].detach().cpu()
        blob["coarses"] = [c.detach().cpu() for c in state["coarses"]]
    tmp = out / "injection_state.tmp.pt"
    torch.save(blob, tmp)
    os.replace(tmp, out / "injection_state.pt")
    arrays = {key: np.asarray(val) for key, val in store.items()}
    arrays["done"] = np.asarray(done, dtype=np.int64)
    arrays["n_steps"] = np.asarray(N_STEPS, dtype=np.int64)
    arrays["lead"] = np.arange(N_STEPS + 1, dtype=np.int64)
    arrays["stem"] = np.asarray(stem, dtype=np.int64)
    arrays["marks"] = np.asarray(MARKS if stem == 91620 else (), dtype=np.int64)
    tmp_np = out / "injection_series.tmp.npz"
    np.savez_compressed(tmp_np, **arrays)
    os.replace(tmp_np, out / "injection_series.npz")


def load_checkpoint(stem, device, dtype):
    path = dest(stem) / "injection_state.pt"
    store = empty()
    if not path.is_file():
        return 0, store, None, None, None, None
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    for key, val in blob["series"].items():
        if key in store:
            store[key] = np.asarray(val, dtype=np.float64)
    sum_u = blob["sum_u"].to(device=device, dtype=dtype)
    sum_z = blob["sum_z"].to(device=device, dtype=dtype)
    sum_xi = blob["sum_xi"].to(device=device, dtype=dtype)
    state = None
    if "high" in blob:
        state = {
            "high": blob["high"].to(device=device, dtype=dtype),
            "coarses": [c.to(device=device, dtype=dtype) for c in blob["coarses"]],
            "t": torch.ones(1, device=device, dtype=dtype),
        }
    print(f"stem {stem} resume at {int(blob['done'])}", flush=True)
    return int(blob["done"]), store, sum_u, sum_z, sum_xi, state


def error_saved(lead, frames, pred_h, pred_c, device, dtype):
    fine = torch.from_numpy(np.array(pred_h[lead - 1, 0], dtype=np.float32, copy=True)).to(device=device, dtype=dtype).view(1, 1, IMG, IMG)
    coarse = torch.from_numpy(np.array(pred_c[lead - 1, 0], dtype=np.float32, copy=True)).to(device=device, dtype=dtype).view(1, 1, IMG // DS, IMG // DS)
    truth = torch.from_numpy(np.ascontiguousarray(frames.omega(lead))).to(device=device, dtype=dtype).view(1, 1, IMG, IMG) / NORM
    truth_next = torch.from_numpy(np.ascontiguousarray(frames.omega(lead + 1))).to(device=device, dtype=dtype).view(1, 1, IMG, IMG) / NORM
    return (fine - truth).detach(), (coarse - apply_D(truth_next, DS)).detach()


def run_stream(stem: int, device) -> None:
    model, ema = load_l2(CKPT, device)
    dtype = next(ema.parameters()).dtype
    done, store, sum_u, sum_z, sum_xi, state = load_checkpoint(stem, device, dtype)
    if done >= N_STEPS:
        print(f"stem {stem} already complete", flush=True)
        return
    frames = Frames(stem)
    pred_h = pred_c = None
    if stem == 91620:
        pred_h = np.load(PRED / "pred_high.npy", mmap_mode="r")
        pred_c = np.load(PRED / "pred_coarse0.npy", mmap_mode="r")
    elif state is None:
        state = init_latents("l2", ema, model, load_norm_frame(frame_path(DATA, stem), NORM, device))
        state["t"] = torch.ones(1, device=device, dtype=dtype)
    if sum_u is None:
        sum_u = torch.zeros(1, 1, IMG, IMG, device=device, dtype=dtype)
        sum_z = torch.zeros(1, 1, IMG // DS, IMG // DS, device=device, dtype=dtype)
        sum_xi = torch.zeros_like(sum_z)
    if done == 0 and not np.isfinite(store["eps_u_norm"][0]):
        zero_e = torch.zeros_like(sum_u)
        zero_z = torch.zeros_like(sum_z)
        record(store, 0, zero_e, zero_z, sum_u, sum_z, sum_xi, zero_e, zero_z, zero_z)
        save_checkpoint(stem, 0, store, sum_u, sum_z, sum_xi, state if stem != 91620 else None)
    t0 = time.time()
    started = done
    for n in range(done, N_STEPS):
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
        if stem == 91620:
            e, eta = error_saved(n + 1, frames, pred_h, pred_c, device, dtype)
        else:
            step_latents("l2", ema, state)
            truth = torch.from_numpy(np.ascontiguousarray(frames.omega(n + 1))).to(device=device, dtype=dtype).view(1, 1, IMG, IMG) / NORM
            truth_next = torch.from_numpy(np.ascontiguousarray(frames.omega(n + 2))).to(device=device, dtype=dtype).view(1, 1, IMG, IMG) / NORM
            e = (state["high"] - truth).detach()
            eta = (state["coarses"][0] - apply_D(truth_next, DS)).detach()
        record(store, n + 1, e, eta, sum_u, sum_z, sum_xi, eps_u, eps_z, xi)
        done = n + 1
        if done % 200 == 0 or done == N_STEPS:
            save_checkpoint(stem, done, store, sum_u, sum_z, sum_xi, state if stem != 91620 else None)
        if done == started + 1 or done % 50 == 0:
            rate = (done - started) / max(time.time() - t0, 1e-6)
            print(
                f"stem {stem} {done}/{N_STEPS} {rate:.2f} step/s "
                f"eps_u={store['eps_u_norm'][done]:.4e} cos_e_eps={store['cos_e_eps_u'][done]:.3f}",
                flush=True,
            )
    print(f"wrote {dest(stem) / 'injection_series.npz'}", flush=True)


def _mark(ax, stem: int) -> None:
    if stem != 91620:
        return
    labeled = False
    for lead in MARKS:
        ax.axvline(lead, color="C3", ls="--", lw=0.9, label="instability boundary" if not labeled else None)
        labeled = True


def plot_stem(stem: int) -> None:
    path = dest(stem) / "injection_series.npz"
    with np.load(path) as z:
        done = int(np.asarray(z["done"]))
        lead = np.asarray(z["lead"])
        data = {key: np.asarray(z[key], dtype=np.float64) for key in KEYS}
    if done < N_STEPS:
        raise RuntimeError(f"stem {stem} stopped at {done}/{N_STEPS}")
    plot_dir = dest(stem) / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    show = lead >= 1
    title = f"wavenumber 5, L=2, stem {stem}, {STEMS[stem]}"
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.plot(lead[show], data["eps_u_norm"][show], lw=0.7, label=r"$\|\epsilon^u\|$ high resolution")
    ax.plot(lead[show], data["eps_z_norm"][show], lw=0.7, label=r"$\|\epsilon^z\|$ coarse")
    _mark(ax, stem)
    ax.set_xlabel("lead")
    ax.set_ylabel("norm")
    ax.set_title(title + ", one-step injection")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "injections.png", dpi=140)
    plt.close(fig)
    if stem == 91620:
        copy = PRED / "task1_forward_only" / "plots" / "injections_eu_ez.png"
        copy.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8.6, 4.4))
        ax.plot(lead[show], data["eps_u_norm"][show], lw=0.7, label=r"$\|\epsilon^u\|$ high resolution")
        ax.plot(lead[show], data["eps_z_norm"][show], lw=0.7, label=r"$\|\epsilon^z\|$ coarse")
        _mark(ax, stem)
        ax.set_xlabel("lead")
        ax.set_ylabel("norm")
        ax.set_title(title + ", one-step injection")
        ax.legend(fontsize=8, frameon=False)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(copy, dpi=140)
        plt.close(fig)
    fig, axes = plt.subplots(len(COS_ROWS), 1, figsize=(8.6, 2.5 * len(COS_ROWS)), sharex=True)
    for ax, (key, label, name) in zip(axes, COS_ROWS):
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
            _mark(target, stem)
            target.set_ylabel("cosine")
            target.grid(True, alpha=0.25)
            target.legend(fontsize=8, frameon=False)
            if ylim is not None:
                target.set_ylim(*ylim)
        ax_one.set_xlabel("lead")
        ax_one.set_title(title + ", " + label)
        one.tight_layout()
        one.savefig(plot_dir / name, dpi=140)
        plt.close(one)
    axes[-1].set_xlabel("lead")
    fig.suptitle(title + ", one-step injections and accumulated injections", y=1.0)
    fig.tight_layout()
    fig.savefig(plot_dir / "cosines_injections.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {plot_dir}", flush=True)


def write_zip() -> None:
    root = OUT.parent
    zip_path = root / "l2_injection_and_energy.zip"
    if zip_path.is_file():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(root.glob("*_l2/stem_*/energy.png")):
            zf.write(path, f"{path.parent.parent.name}/{path.parent.name}/energy.png")
        for path in sorted(OUT.glob("stem_*/plots/*.png")):
            zf.write(path, f"{path.parent.parent.name}/plots/{path.name}")
    print(f"wrote {zip_path}", flush=True)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stem", type=int, required=True, choices=tuple(STEMS))
    p.add_argument("--mode", choices=("stream", "plot", "all"), default="all")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    if args.mode == "plot":
        plot_stem(args.stem)
        write_zip()
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is not available")
    device = torch.device(args.device)
    if args.mode in ("stream", "all"):
        run_stream(args.stem, device)
    if args.mode == "all":
        plot_stem(args.stem)
        write_zip()


if __name__ == "__main__":
    main()
