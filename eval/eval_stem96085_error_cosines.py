#!/usr/bin/env python3
"""Injection, free-error, and P/Q cosines for wavenumber-5 L=2 stem 96085.

Leads 1..62336 read the saved free rollout. Leads 62337..77336 continue that
same state and are not written back to disk. No Jacobian. TensorFloat-32 off.
"""

from __future__ import annotations

import os
import shutil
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

from eval.eval_long_horizon_cases import (  # noqa: E402
    IMG,
    NORM,
    field_energy,
    frame_path,
    load_l2,
    step_latents,
    wave_cache,
)
from l2_fd_jvp import apply_D, make_point, model_step
import eval_l2_injection_cosines as inj
import eval_stem91620_forward_only as fwd
import eval_stem91620_forward_pq as pq

STEM = 96085
STRIDE = 5
DS = 8
N_SAVED = 62336
N_TOTAL = 77336
ZOOM_LO = 54127
DATA = Path("/global/homes/d/divyam/TACSLAB/k5_data")
CKPT = "/pscratch/sd/d/divyam/hine_runs/k5/l2/checkpoint-last.pth"
SAVED = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off/unstable/stem_96085")
ENERGY = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end/energy.npz")
OUT = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end/error_cosines")
PLOT_COPY = _EVAL / "_plots"

KEYS = tuple(dict.fromkeys(inj.KEYS + fwd.KEYS + pq.KEYS))


class Frames:
    def __init__(self) -> None:
        self._cache: dict[int, np.ndarray] = {}

    def omega(self, index: int) -> np.ndarray:
        hit = self._cache.get(index)
        if hit is None:
            path = frame_path(DATA, STEM + STRIDE * int(index))
            import scipy.io

            hit = np.asarray(scipy.io.loadmat(path)["Omega"], dtype=np.float32)
            if hit.shape != (IMG, IMG):
                raise RuntimeError(f"{path} shape {hit.shape}")
            self._cache[index] = hit
            for key in list(self._cache):
                if key < index - 4:
                    del self._cache[key]
        return hit


def empty() -> dict[str, np.ndarray]:
    return {key: np.full(N_TOTAL + 1, np.nan, dtype=np.float64) for key in KEYS}


def load_marks() -> tuple[np.ndarray, np.ndarray]:
    with np.load(ENERGY) as z:
        exits = np.asarray(z["exit_lead"], dtype=np.int64)
        entries = np.asarray(z["entry_lead"], dtype=np.int64)
    if exits.size == 0 or entries.size == 0:
        raise RuntimeError("energy.npz has no band crossings")
    return exits, entries


def save_checkpoint(done, store, sum_u, sum_z, sum_xi, free) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    blob = {
        "done": int(done),
        "n_steps": int(N_TOTAL),
        "series": {key: np.asarray(val) for key, val in store.items()},
        "sum_u": sum_u.detach().cpu(),
        "sum_z": sum_z.detach().cpu(),
        "sum_xi": sum_xi.detach().cpu(),
    }
    if free is not None:
        blob["free_lead"] = int(free["lead"])
        blob["free_high"] = free["high"].detach().cpu()
        blob["free_coarse"] = free["coarse"].detach().cpu()
    tmp = OUT / "state.tmp.pt"
    torch.save(blob, tmp)
    os.replace(tmp, OUT / "state.pt")
    arrays = {key: np.asarray(val) for key, val in store.items()}
    arrays["done"] = np.asarray(done, dtype=np.int64)
    arrays["n_steps"] = np.asarray(N_TOTAL, dtype=np.int64)
    arrays["lead"] = np.arange(N_TOTAL + 1, dtype=np.int64)
    arrays["stem"] = np.asarray(STEM, dtype=np.int64)
    tmp_np = OUT / "series.tmp.npz"
    np.savez_compressed(tmp_np, **arrays)
    os.replace(tmp_np, OUT / "series.npz")


def load_checkpoint(device, dtype):
    path = OUT / "state.pt"
    store = empty()
    if not path.is_file():
        return 0, store, None, None, None, None
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    if int(blob["n_steps"]) != N_TOTAL:
        raise RuntimeError(f"checkpoint n_steps {blob['n_steps']} != {N_TOTAL}")
    for key, val in blob["series"].items():
        if key in store:
            store[key] = np.asarray(val, dtype=np.float64)
    free = None
    if "free_high" in blob:
        free = {
            "lead": int(blob["free_lead"]),
            "high": blob["free_high"].to(device=device, dtype=dtype),
            "coarse": blob["free_coarse"].to(device=device, dtype=dtype),
        }
    print(f"resume at {int(blob['done'])}", flush=True)
    return (
        int(blob["done"]),
        store,
        blob["sum_u"].to(device=device, dtype=dtype),
        blob["sum_z"].to(device=device, dtype=dtype),
        blob["sum_xi"].to(device=device, dtype=dtype),
        free,
    )


def saved_error(lead, frames, pred_h, pred_c, device, dtype):
    fine = torch.from_numpy(np.array(pred_h[lead - 1, 0], dtype=np.float32, copy=True)).to(
        device=device, dtype=dtype
    ).view(1, 1, IMG, IMG)
    coarse = torch.from_numpy(np.array(pred_c[lead - 1, 0], dtype=np.float32, copy=True)).to(
        device=device, dtype=dtype
    ).view(1, 1, IMG // DS, IMG // DS)
    truth = torch.from_numpy(np.ascontiguousarray(frames.omega(lead))).to(device=device, dtype=dtype).view(1, 1, IMG, IMG) / NORM
    truth_next = torch.from_numpy(np.ascontiguousarray(frames.omega(lead + 1))).to(device=device, dtype=dtype).view(1, 1, IMG, IMG) / NORM
    return (fine - truth).detach(), (coarse - apply_D(truth_next, DS)).detach()


def advance_free(ema, free, frames, lead, device, dtype, pred_h, pred_c, waves, ref_E):
    """Return the free high/coarse state whose field is at `lead`."""
    if free is None:
        high0 = torch.from_numpy(np.array(pred_h[-1], dtype=np.float32, copy=True)).to(device=device, dtype=dtype)
        coarse0 = torch.from_numpy(np.array(pred_c[-1], dtype=np.float32, copy=True)).to(device=device, dtype=dtype)
        free = {"lead": N_SAVED, "high": high0.view(1, 1, IMG, IMG), "coarse": coarse0.view(1, 1, 32, 32)}
    if int(free["lead"]) > lead:
        raise RuntimeError(f"free state is at lead {free['lead']}, asked for {lead}")
    state = {
        "high": free["high"],
        "coarses": [free["coarse"]],
        "t": torch.ones(1, device=device, dtype=dtype),
    }
    while int(free["lead"]) < lead:
        step_latents("l2", ema, state)
        free["lead"] = int(free["lead"]) + 1
        free["high"] = state["high"].detach()
        free["coarse"] = state["coarses"][0].detach()
        if int(free["lead"]) == N_SAVED + 1 or int(free["lead"]) % 1000 == 0:
            got = float(field_energy(free["high"], NORM, waves)[0])
            want = float(ref_E[int(free["lead"]) - 1])
            gap = abs(got - want)
            print(f"free lead {free['lead']} E={got:.6f} stored={want:.6f} gap={gap:.3e}", flush=True)
            if gap > 1e-3:
                raise RuntimeError(f"continued field at lead {free['lead']} disagrees with the stored energy by {gap:.3e}")
    return free


def run_stream(device) -> None:
    model, ema = load_l2(CKPT, device)
    dtype = next(ema.parameters()).dtype
    done, store, sum_u, sum_z, sum_xi, free = load_checkpoint(device, dtype)
    if done >= N_TOTAL:
        print(f"already complete {done}", flush=True)
        return
    frames = Frames()
    pred_h = np.load(SAVED / "pred_high.npy", mmap_mode="r")
    pred_c = np.load(SAVED / "pred_coarse0.npy", mmap_mode="r")
    if tuple(pred_h.shape) != (N_SAVED, 1, IMG, IMG):
        raise RuntimeError(f"pred_high shape {pred_h.shape}")
    with np.load(ENERGY) as z:
        ref_E = np.asarray(z["high_E"], dtype=np.float64)
    if ref_E.shape[0] < N_TOTAL:
        raise RuntimeError(f"stored energy length {ref_E.shape[0]} < {N_TOTAL}")
    waves = wave_cache(device)["get"](IMG)
    if sum_u is None:
        sum_u = torch.zeros(1, 1, IMG, IMG, device=device, dtype=dtype)
        sum_z = torch.zeros(1, 1, IMG // DS, IMG // DS, device=device, dtype=dtype)
        sum_xi = torch.zeros_like(sum_z)
    if done == 0 and not np.isfinite(store["eps_u_norm"][0]):
        zero_e = torch.zeros_like(sum_u)
        zero_z = torch.zeros_like(sum_z)
        inj.record(store, 0, zero_e, zero_z, sum_u, sum_z, sum_xi, zero_e, zero_z, zero_z)
        fwd.record(store, 0, zero_e, zero_z, sum_u, sum_z, sum_xi, zero_e, zero_z, zero_z)
        pq.record(store, 0, zero_e, zero_z, sum_u, sum_z, zero_e, zero_z)
        save_checkpoint(0, store, sum_u, sum_z, sum_xi, None)
    print(
        f"host={os.uname().nodename} target={N_TOTAL} done={done} "
        f"tf32_matmul={torch.backends.cuda.matmul.allow_tf32} "
        f"tf32_cudnn={torch.backends.cudnn.allow_tf32}",
        flush=True,
    )
    t0 = time.time()
    started = done
    for n in range(done, N_TOTAL):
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
        lead = n + 1
        if lead <= N_SAVED:
            e, eta = saved_error(lead, frames, pred_h, pred_c, device, dtype)
        else:
            free = advance_free(ema, free, frames, lead, device, dtype, pred_h, pred_c, waves, ref_E)
            truth = torch.from_numpy(np.ascontiguousarray(frames.omega(lead))).to(device=device, dtype=dtype).view(1, 1, IMG, IMG) / NORM
            truth_next = torch.from_numpy(np.ascontiguousarray(frames.omega(lead + 1))).to(device=device, dtype=dtype).view(1, 1, IMG, IMG) / NORM
            e = (free["high"] - truth).detach()
            eta = (free["coarse"] - apply_D(truth_next, DS)).detach()
        inj.record(store, lead, e, eta, sum_u, sum_z, sum_xi, eps_u, eps_z, xi)
        fwd.record(store, lead, e, eta, sum_u, sum_z, sum_xi, eps_u, eps_z, xi)
        pq.record(store, lead, e, eta, sum_u, sum_z, eps_u, eps_z)
        done = lead
        if done % 200 == 0 or done == N_TOTAL:
            save_checkpoint(done, store, sum_u, sum_z, sum_xi, free if done > N_SAVED else None)
        if done == started + 1 or done % 50 == 0 or done == N_TOTAL:
            rate = (done - started) / max(time.time() - t0, 1e-6)
            print(
                f"lead {done}/{N_TOTAL} {rate:.2f} step/s "
                f"eps_u={store['eps_u_norm'][done]:.4e} e={store['e_norm'][done]:.4e} "
                f"Pe={store['pe_norm'][done]:.4e} Qe={store['qe_norm'][done]:.4e}",
                flush=True,
            )
    print(f"wrote {OUT / 'series.npz'}", flush=True)


def mark(ax, exits, entries, every: bool) -> None:
    if every:
        for i, x in enumerate(exits.tolist()):
            ax.axvline(x, color="C3", lw=0.45, alpha=0.75, label="band exit" if i == 0 else None)
        for i, x in enumerate(entries.tolist()):
            ax.axvline(x, color="C2", lw=0.45, alpha=0.75, label="band entry" if i == 0 else None)
        return
    ax.axvline(int(exits[0]), color="C3", lw=0.9, label=f"first exit {int(exits[0])}")
    ax.axvline(int(entries[-1]), color="C2", lw=0.9, label=f"last entry {int(entries[-1])}")


def savefig(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def panel(plot_dir, lead, show, data, name, title, rows, ylabel, exits, entries, every, copies) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    x = lead[show]
    for key, label in rows:
        ax.plot(x, data[key][show], lw=0.7, label=label)
    mark(ax, exits, entries, every)
    ax.set_xlim(int(x[0]), int(x[-1]))
    ax.set_xlabel("lead")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    savefig(fig, plot_dir / name)
    for dest in copies:
        shutil.copy(plot_dir / name, dest)


def cosine_sheet(plot_dir, lead, show, data, rows, stack_name, title, exits, entries, every, copies) -> None:
    x = lead[show]
    fig, axes = plt.subplots(len(rows), 1, figsize=(11.2, 2.35 * len(rows)), sharex=True)
    if len(rows) == 1:
        axes = [axes]
    for ax, (key, label, name) in zip(axes, rows):
        y = data[key][show]
        finite = y[np.isfinite(y)]
        ylim = None
        if finite.size:
            lo, hi = np.percentile(finite, [1, 99])
            pad = 0.12 * max(float(hi - lo), 1e-3)
            ylim = (float(lo - pad), float(hi + pad))
        ax.plot(x, y, lw=0.6, color="C0", label=label)
        ax.axhline(0.0, color="0.4", lw=0.6)
        mark(ax, exits, entries, every)
        ax.set_ylabel("cosine")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7, frameon=False)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if not every:
            one, ax_one = plt.subplots(figsize=(11.2, 3.2))
            ax_one.plot(x, y, lw=0.7, color="C0", label=label)
            ax_one.axhline(0.0, color="0.4", lw=0.6)
            mark(ax_one, exits, entries, False)
            ax_one.set_xlim(int(x[0]), int(x[-1]))
            ax_one.set_xlabel("lead")
            ax_one.set_ylabel("cosine")
            ax_one.set_title(f"stem {STEM}, {label}")
            ax_one.grid(True, alpha=0.25)
            ax_one.legend(fontsize=8, frameon=False)
            if ylim is not None:
                ax_one.set_ylim(*ylim)
            one.tight_layout()
            savefig(one, plot_dir / name)
    axes[-1].set_xlabel("lead")
    axes[-1].set_xlim(int(x[0]), int(x[-1]))
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    savefig(fig, plot_dir / stack_name)
    for dest in copies:
        shutil.copy(plot_dir / stack_name, dest)


def run_plot() -> None:
    exits, entries = load_marks()
    with np.load(OUT / "series.npz") as z:
        done = int(np.asarray(z["done"]))
        lead = np.asarray(z["lead"])
        data = {key: np.asarray(z[key], dtype=np.float64) for key in KEYS}
    if done < N_TOTAL:
        raise RuntimeError(f"stopped at {done}/{N_TOTAL}")
    plot_dir = OUT / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    PLOT_COPY.mkdir(parents=True, exist_ok=True)
    show = lead >= 1
    zoom = lead >= ZOOM_LO
    title = f"wavenumber 5, L=2, stem {STEM}"
    norm_rows = (
        ("e_norm", r"$\|e\|$ high free error"),
        ("eta_norm", r"$\|\eta\|$ coarse free error"),
        ("eps_u_norm", r"$\|\epsilon^u\|$ high injection"),
        ("eps_z_norm", r"$\|\epsilon^z\|$ coarse injection"),
        ("pe_norm", r"$\|Pe\|$"),
        ("qe_norm", r"$\|Qe\|$"),
        ("peps_norm", r"$\|P\epsilon^u\|$"),
        ("qeps_norm", r"$\|Q\epsilon^u\|$"),
    )
    inj_rows = (
        ("eps_u_norm", r"$\|\epsilon^u\|$ high resolution"),
        ("eps_z_norm", r"$\|\epsilon^z\|$ coarse"),
    )
    pq_rows = (
        ("pe_norm", r"$\|Pe\|$"),
        ("qe_norm", r"$\|Qe\|$"),
        ("psum_norm", r"$\|P\sum\epsilon^u\|$"),
        ("qsum_norm", r"$\|Q\sum\epsilon^u\|$"),
        ("prho_norm", r"$\|P\rho\|$"),
        ("qrho_norm", r"$\|Q\rho\|$"),
        ("peps_norm", r"$\|P\epsilon^u\|$"),
        ("qeps_norm", r"$\|Q\epsilon^u\|$"),
    )
    specs = (
        ("error_norms.png", "error norms", norm_rows, "norm", False, show, exits, entries),
        ("error_norms_zoom.png", f"error norms from lead {ZOOM_LO}", norm_rows, "norm", True, zoom, exits[exits >= ZOOM_LO], entries[entries >= ZOOM_LO]),
        ("injections.png", "one-step injection", inj_rows, "norm", False, show, exits, entries),
        ("injections_zoom.png", f"one-step injection from lead {ZOOM_LO}", inj_rows, "norm", True, zoom, exits[exits >= ZOOM_LO], entries[entries >= ZOOM_LO]),
        ("norms_pq.png", "P and Q norms", pq_rows, "norm", False, show, exits, entries),
        ("norms_pq_zoom.png", f"P and Q norms from lead {ZOOM_LO}", pq_rows, "norm", True, zoom, exits[exits >= ZOOM_LO], entries[entries >= ZOOM_LO]),
    )
    for name, subtitle, rows, ylabel, every, mask, ex, en in specs:
        panel(
            plot_dir, lead, mask, data, name, title + ", " + subtitle, rows, ylabel, ex, en, every,
            [PLOT_COPY / f"stem96085_{name}"],
        )
    sheets = (
        (inj.COS_ROWS, "cosines_injections.png", "injection cosines", False, show, exits, entries),
        (inj.COS_ROWS, "cosines_injections_zoom.png", f"injection cosines from lead {ZOOM_LO}", True, zoom, exits[exits >= ZOOM_LO], entries[entries >= ZOOM_LO]),
        (pq.WITHIN_P, "cosines_within_p.png", r"within $P$", False, show, exits, entries),
        (pq.WITHIN_P, "cosines_within_p_zoom.png", rf"within $P$ from lead {ZOOM_LO}", True, zoom, exits[exits >= ZOOM_LO], entries[entries >= ZOOM_LO]),
        (pq.WITHIN_Q, "cosines_within_q.png", r"within $Q$", False, show, exits, entries),
        (pq.WITHIN_Q, "cosines_within_q_zoom.png", rf"within $Q$ from lead {ZOOM_LO}", True, zoom, exits[exits >= ZOOM_LO], entries[entries >= ZOOM_LO]),
        (pq.CROSS, "cosines_cross_pq.png", r"$P$ against $Q$", False, show, exits, entries),
        (pq.CROSS, "cosines_cross_pq_zoom.png", rf"$P$ against $Q$ from lead {ZOOM_LO}", True, zoom, exits[exits >= ZOOM_LO], entries[entries >= ZOOM_LO]),
        (pq.PART2, "cosines_downsample.png", "downsampled fine field against the coarse list", False, show, exits, entries),
        (pq.PART2, "cosines_downsample_zoom.png", f"downsampled cosines from lead {ZOOM_LO}", True, zoom, exits[exits >= ZOOM_LO], entries[entries >= ZOOM_LO]),
    )
    for rows, name, subtitle, every, mask, ex, en in sheets:
        cosine_sheet(
            plot_dir, lead, mask, data, rows, name, title + ", " + subtitle, ex, en, every,
            [PLOT_COPY / f"stem96085_{name}"],
        )
    print(f"wrote {plot_dir}", flush=True)
    print("STEM96085_COSINES_DONE", flush=True)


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
    run_stream(device)
    if args.mode == "all":
        run_plot()


if __name__ == "__main__":
    main()
