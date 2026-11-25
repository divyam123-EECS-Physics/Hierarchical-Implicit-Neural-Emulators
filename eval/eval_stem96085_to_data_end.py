#!/usr/bin/env python3
"""Continue wavenumber-5 L=2 stem 96085 a fixed number of steps past the saved fields.

The TF32-off dump stops at lead 62336. This resumes from that last high/coarse
state (or a later checkpoint), rolls EXTRA more free steps, records high,
coarse, P, and Q kinetic energy, and plots band exits (red) and re-entries
(green).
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

from eval.eval_long_horizon_cases import (  # noqa: E402  (sets TF32 off on import)
    NORM,
    field_energy,
    load_l2,
    load_reference,
    step_latents,
    wave_cache,
)
from l2_fd_jvp import apply_D, apply_Dplus

STEM = 96085
STRIDE = 5
EXTRA = 15_000  # 5k already on disk + ~10k more from the cancelled stop
N_SAVED = 62336
N_TOTAL = N_SAVED + EXTRA
DS = 8
IMG = 256
SAVED = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off/unstable/stem_96085")
REF = Path("/pscratch/sd/d/divyam/hine_runs/k5/reference_kinetic_energy_long.npz")
CKPT = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/checkpoint-last.pth")
OUT = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end")
PLOT_DIR = _EVAL / "_plots"


def crossings(energy: np.ndarray, mu: float, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    outside = ~np.isfinite(energy) | (np.abs(energy - mu) > 5.0 * sigma)
    prev = np.concatenate([np.asarray([False]), outside[:-1]])
    exit_lead = np.flatnonzero(outside & ~prev) + 1
    entry_lead = np.flatnonzero(~outside & prev) + 1
    return exit_lead.astype(np.int64), entry_lead.astype(np.int64)


def project(high: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lifted = apply_Dplus(apply_D(high, DS), DS)
    return lifted, high - lifted


def load_prefix() -> dict[str, np.ndarray]:
    with np.load(SAVED / "pq_energy.npz") as z:
        high = np.asarray(z["E_high"], dtype=np.float64)
        e_p = np.asarray(z["E_P"], dtype=np.float64)
        e_q = np.asarray(z["E_Q"], dtype=np.float64)
    with np.load(SAVED / "errors.npz") as z:
        coarse = np.asarray(z["ke_coarse"], dtype=np.float64)[0]
    if high.shape != (N_SAVED,):
        raise RuntimeError(f"prefix high shape {high.shape}")
    return {"high": high, "coarse": coarse, "P": e_p, "Q": e_q}


def load_tail(n_tail: int) -> tuple[int, dict[str, np.ndarray]]:
    blank = {
        "high": np.full(n_tail, np.nan, dtype=np.float64),
        "coarse": np.full(n_tail, np.nan, dtype=np.float64),
        "P": np.full(n_tail, np.nan, dtype=np.float64),
        "Q": np.full(n_tail, np.nan, dtype=np.float64),
    }
    path = OUT / "tail_energy.npz"
    if not path.is_file():
        return 0, blank
    with np.load(path) as z:
        done = int(np.asarray(z["done"]))
        blank["high"][:done] = np.asarray(z["high_E"], dtype=np.float64)[:done]
        blank["coarse"][:done] = np.asarray(z["coarse_E"], dtype=np.float64)[:done]
        if "E_P" in z.files:
            blank["P"][:done] = np.asarray(z["E_P"], dtype=np.float64)[:done]
            blank["Q"][:done] = np.asarray(z["E_Q"], dtype=np.float64)[:done]
        else:
            # Older checkpoint lacked P/Q; force a recompute from the start of the tail.
            done = 0
    return done, blank


def save_tail(done: int, series: dict[str, np.ndarray]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "tail_energy.tmp.npz"
    np.savez_compressed(
        tmp,
        done=np.asarray(done, dtype=np.int64),
        high_E=np.asarray(series["high"], dtype=np.float64),
        coarse_E=np.asarray(series["coarse"], dtype=np.float64),
        E_P=np.asarray(series["P"], dtype=np.float64),
        E_Q=np.asarray(series["Q"], dtype=np.float64),
    )
    os.replace(tmp, OUT / "tail_energy.npz")


def roll(device: torch.device) -> None:
    n_tail = N_TOTAL - N_SAVED
    done, series = load_tail(n_tail)
    if done >= n_tail and np.isfinite(series["P"][:done]).all():
        print(f"tail already complete {done}/{n_tail}", flush=True)
        return
    model, ema = load_l2(str(CKPT), device)
    pred_high = np.load(SAVED / "pred_high.npy", mmap_mode="r")
    pred_coarse = np.load(SAVED / "pred_coarse0.npy", mmap_mode="r")
    OUT.mkdir(parents=True, exist_ok=True)
    state_path = OUT / "state.pt"
    # If P/Q were missing we restarted done at 0; keep using the latent state that
    # matches that lead, otherwise rebuild from the last saved field.
    if state_path.is_file() and done > 0:
        try:
            blob = torch.load(state_path, map_location=device, weights_only=False)
        except TypeError:
            blob = torch.load(state_path, map_location=device)
        if int(blob.get("done", -1)) != done:
            print(f"state.pt done={blob.get('done')} != energy done={done}; rebuilding from fields", flush=True)
            done = 0
            series = {k: np.full(n_tail, np.nan, dtype=np.float64) for k in series}
    if done == 0 or not state_path.is_file():
        # Start from the last saved free field (lead 62336).
        high0 = torch.from_numpy(np.array(pred_high[-1], dtype=np.float32, copy=True)).to(device)
        coarse0 = torch.from_numpy(np.array(pred_coarse[-1], dtype=np.float32, copy=True)).to(device)
        state = {
            "high": high0.view(1, 1, IMG, IMG),
            "coarses": [coarse0.view(1, 1, 32, 32)],
            "t": torch.ones(1, device=device, dtype=high0.dtype),
        }
        done = 0
        series = {k: np.full(n_tail, np.nan, dtype=np.float64) for k in series}
        print("start tail from saved lead 62336 fields", flush=True)
    else:
        try:
            blob = torch.load(state_path, map_location=device, weights_only=False)
        except TypeError:
            blob = torch.load(state_path, map_location=device)
        state = {
            "high": blob["high"].to(device),
            "coarses": [c.to(device) for c in blob["coarses"]],
            "t": torch.ones(1, device=device, dtype=blob["high"].dtype),
        }
        print(f"resume tail at {done}", flush=True)
    cache = wave_cache(device)
    high_waves = cache["get"](IMG)
    coarse_waves = cache["get"](32)
    print(
        f"host={os.uname().nodename} target_lead={N_TOTAL} tail {done}/{n_tail} "
        f"tf32_matmul={torch.backends.cuda.matmul.allow_tf32} "
        f"tf32_cudnn={torch.backends.cudnn.allow_tf32}",
        flush=True,
    )
    t0 = time.time()
    started = done
    while done < n_tail:
        emitted = step_latents("l2", ema, state)
        high = state["high"]
        lifted, residual = project(high)
        series["high"][done] = float(field_energy(high, NORM, high_waves)[0])
        series["coarse"][done] = float(field_energy(emitted[0], NORM, coarse_waves)[0])
        series["P"][done] = float(field_energy(lifted, NORM, high_waves)[0])
        series["Q"][done] = float(field_energy(residual, NORM, high_waves)[0])
        done += 1
        if done % 1000 == 0 or done == n_tail:
            blob = {
                "done": done,
                "high": state["high"].detach().cpu(),
                "coarses": [c.detach().cpu() for c in state["coarses"]],
            }
            tmp = OUT / "state.tmp.pt"
            torch.save(blob, tmp)
            os.replace(tmp, state_path)
            save_tail(done, series)
        if done == started + 1 or done % 200 == 0 or done == n_tail:
            rate = (done - started) / max(time.time() - t0, 1e-6)
            lead = N_SAVED + done
            print(
                f"lead {lead}/{N_TOTAL} {rate:.2f} step/s "
                f"E={series['high'][done - 1]:.4f} P={series['P'][done - 1]:.4f} Q={series['Q'][done - 1]:.4f}",
                flush=True,
            )


def draw_vlines(ax, exits, entries) -> None:
    labeled_exit = False
    labeled_entry = False
    for x in exits.tolist():
        ax.axvline(x, color="C3", lw=0.55, alpha=0.8, label="band exit" if not labeled_exit else None)
        labeled_exit = True
    for x in entries.tolist():
        ax.axvline(x, color="C2", lw=0.55, alpha=0.8, label="band entry" if not labeled_entry else None)
        labeled_entry = True


def plot_all(lead, high, coarse, e_p, e_q, mu, sigma, exits, entries) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12.5, 4.4))
    ax.plot(lead, high, lw=0.55, color="C0", label=r"high $E(\hat u)$")
    ax.plot(lead, coarse, lw=0.55, color="C1", label=r"coarse $E(\hat z)$")
    ax.axhline(mu, color="0.25", lw=0.7, label=r"$\mu$")
    ax.axhline(mu + 5 * sigma, color="0.45", ls=":", lw=0.7, label=r"$\mu\pm 5\sigma$")
    ax.axhline(mu - 5 * sigma, color="0.45", ls=":", lw=0.7)
    draw_vlines(ax, exits, entries)
    ax.set_xlim(1, int(lead[-1]))
    ax.set_xlabel("lead")
    ax.set_ylabel("kinetic energy")
    ax.set_title(f"stem {STEM}, high and coarse through lead {int(lead[-1])}")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, frameon=False, ncol=3)
    fig.tight_layout()
    for dest in (OUT / "energy_exits_entries.png", PLOT_DIR / "energy_exits_entries.png"):
        fig.savefig(dest, dpi=140)
    plt.close(fig)

    zoom_lo = max(1, int(exits[0]) - 2000) if exits.size else max(1, N_SAVED - 8000)
    fig, ax = plt.subplots(figsize=(12.5, 4.4))
    mask = lead >= zoom_lo
    ax.plot(lead[mask], high[mask], lw=0.55, color="C0", label=r"high $E(\hat u)$")
    ax.plot(lead[mask], coarse[mask], lw=0.55, color="C1", label=r"coarse $E(\hat z)$")
    ax.axhline(mu, color="0.25", lw=0.7, label=r"$\mu$")
    ax.axhline(mu + 5 * sigma, color="0.45", ls=":", lw=0.7, label=r"$\mu\pm 5\sigma$")
    ax.axhline(mu - 5 * sigma, color="0.45", ls=":", lw=0.7)
    draw_vlines(ax, exits[exits >= zoom_lo], entries[entries >= zoom_lo])
    ax.set_xlim(zoom_lo, int(lead[-1]))
    ax.set_xlabel("lead")
    ax.set_ylabel("kinetic energy")
    ax.set_title(f"stem {STEM}, band crossings from lead {zoom_lo}")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, frameon=False, ncol=3)
    fig.tight_layout()
    for dest in (OUT / "energy_exits_entries_zoom.png", PLOT_DIR / "energy_exits_entries_zoom.png"):
        fig.savefig(dest, dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.2), sharex=True)
    axes[0].plot(lead, high, lw=0.5, color="0.55", label=r"$E(\hat u)$")
    axes[0].plot(lead, e_p, lw=0.65, color="C0", label=r"$E(P\hat u)$")
    axes[0].axhline(mu, color="0.25", lw=0.7)
    axes[0].axhline(mu + 5 * sigma, color="0.45", ls=":", lw=0.7)
    axes[0].axhline(mu - 5 * sigma, color="0.45", ls=":", lw=0.7)
    axes[0].set_ylabel("kinetic energy")
    axes[0].set_title(f"stem {STEM}, coarse piece $P$")
    axes[1].plot(lead, e_q, lw=0.65, color="C1", label=r"$E(Q\hat u)$")
    axes[1].set_ylabel("kinetic energy")
    axes[1].set_title(f"stem {STEM}, fine residual $Q$")
    axes[1].set_xlabel("lead")
    for ax in axes:
        draw_vlines(ax, exits, entries)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, frameon=False, ncol=3)
        ax.set_xlim(1, int(lead[-1]))
    fig.tight_layout()
    for dest in (OUT / "pq_exits_entries.png", PLOT_DIR / "pq_exits_entries.png"):
        fig.savefig(dest, dpi=140)
    plt.close(fig)

    # Zoomed P/Q around the burst.
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.2), sharex=True)
    axes[0].plot(lead[mask], high[mask], lw=0.5, color="0.55", label=r"$E(\hat u)$")
    axes[0].plot(lead[mask], e_p[mask], lw=0.65, color="C0", label=r"$E(P\hat u)$")
    axes[0].axhline(mu, color="0.25", lw=0.7)
    axes[0].axhline(mu + 5 * sigma, color="0.45", ls=":", lw=0.7)
    axes[0].axhline(mu - 5 * sigma, color="0.45", ls=":", lw=0.7)
    axes[0].set_ylabel("kinetic energy")
    axes[0].set_title(f"stem {STEM}, $P$ from lead {zoom_lo}")
    axes[1].plot(lead[mask], e_q[mask], lw=0.65, color="C1", label=r"$E(Q\hat u)$")
    axes[1].set_ylabel("kinetic energy")
    axes[1].set_xlabel("lead")
    axes[1].set_title(f"stem {STEM}, $Q$ from lead {zoom_lo}")
    for ax in axes:
        draw_vlines(ax, exits[exits >= zoom_lo], entries[entries >= zoom_lo])
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, frameon=False, ncol=3)
        ax.set_xlim(zoom_lo, int(lead[-1]))
    fig.tight_layout()
    for dest in (OUT / "pq_exits_entries_zoom.png", PLOT_DIR / "pq_exits_entries_zoom.png"):
        fig.savefig(dest, dpi=140)
    plt.close(fig)
    print(f"wrote plots under {OUT} and {PLOT_DIR}", flush=True)


def assemble_and_plot() -> None:
    mu, sigma, _ = load_reference(REF)
    prefix = load_prefix()
    n_tail = N_TOTAL - N_SAVED
    done, tail = load_tail(n_tail)
    if done < n_tail:
        raise RuntimeError(f"tail stopped at {done}/{n_tail}")
    if not np.isfinite(tail["P"][:done]).all():
        raise RuntimeError("tail is missing P/Q energies")
    high = np.concatenate([prefix["high"], tail["high"][:done]])
    coarse = np.concatenate([prefix["coarse"], tail["coarse"][:done]])
    e_p = np.concatenate([prefix["P"], tail["P"][:done]])
    e_q = np.concatenate([prefix["Q"], tail["Q"][:done]])
    lead = np.arange(1, high.size + 1, dtype=np.int64)
    exits, entries = crossings(high, mu, sigma)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "energy.tmp.npz"
    np.savez_compressed(
        tmp,
        lead=lead,
        stem_at_lead=STEM + STRIDE * lead,
        high_E=high,
        coarse_E=coarse,
        E_P=e_p,
        E_Q=e_q,
        mu_E=np.asarray(mu),
        sigma_E=np.asarray(sigma),
        exit_lead=exits,
        entry_lead=entries,
        ic_stem=np.asarray(STEM, dtype=np.int64),
        n_saved=np.asarray(N_SAVED, dtype=np.int64),
        n_extra=np.asarray(done, dtype=np.int64),
    )
    os.replace(tmp, OUT / "energy.npz")
    plot_all(lead, high, coarse, e_p, e_q, mu, sigma, exits, entries)
    print(
        f"exits n={exits.size} first={exits[0] if exits.size else None} "
        f"entries n={entries.size} E [{float(np.min(high)):.3f}, {float(np.max(high)):.3f}]",
        flush=True,
    )
    print("STEM96085_DONE", flush=True)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required")
    # Old tail lacked P/Q: drop it so the roll recomputes the short extension cleanly.
    path = OUT / "tail_energy.npz"
    if path.is_file():
        with np.load(path) as z:
            if "E_P" not in z.files:
                print("dropping old tail without P/Q", flush=True)
                path.unlink()
                state = OUT / "state.pt"
                if state.exists():
                    state.unlink()
    roll(device)
    assemble_and_plot()


if __name__ == "__main__":
    main()
