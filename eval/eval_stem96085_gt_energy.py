#!/usr/bin/env python3
"""Ground-truth kinetic energy for stem 96085 through the full free rollout.

Predicted high, coarse, P, and Q energies come from energy.npz (leads 1..77336).
Truth E(u), E(Pu), E(Qu), and E(D u_next) are computed from the data archive.
Also redraws the error-norm panels on a log scale.
"""

from __future__ import annotations

import os
import shutil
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
from torch.nn import functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.set_float32_matmul_precision("highest")

from eval.eval_kinetic_energy_survival import kinetic_energy_torch, make_wavenumber_tensors
from eval.eval_long_horizon_cases import frame_path
from l2_fd_jvp import apply_D, apply_Dplus

STEM = 96085
STRIDE = 5
NORM = 10.0
DS = 8
IMG = 256
N_SAVED = 62336
N_TOTAL = 77336
ZOOM_LO = 54127
DATA = Path("/global/homes/d/divyam/TACSLAB/k5_data")
ROOT = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end")
OUT = ROOT / "gt_energy.npz"
PLOT_DIR = ROOT / "gt_energy"
COS_DIR = ROOT / "error_cosines"
PLOT_COPY = _EVAL / "_plots"
ZIP_PATH = ROOT / "stem96085_plots.zip"


def project(high: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lifted = apply_Dplus(apply_D(high, DS), DS)
    return lifted, high - lifted


def ke(field: torch.Tensor, waves) -> np.ndarray:
    return kinetic_energy_torch(field[:, 0] * NORM, *waves).double().cpu().numpy()


def load_pred() -> dict[str, np.ndarray]:
    with np.load(ROOT / "energy.npz") as z:
        if int(np.asarray(z["high_E"]).shape[0]) < N_TOTAL:
            raise RuntimeError("energy.npz is shorter than the full rollout")
        return {
            "E_high": np.asarray(z["high_E"], dtype=np.float64)[:N_TOTAL],
            "E_coarse": np.asarray(z["coarse_E"], dtype=np.float64)[:N_TOTAL],
            "E_P": np.asarray(z["E_P"], dtype=np.float64)[:N_TOTAL],
            "E_Q": np.asarray(z["E_Q"], dtype=np.float64)[:N_TOTAL],
            "exit_lead": np.asarray(z["exit_lead"], dtype=np.int64),
            "entry_lead": np.asarray(z["entry_lead"], dtype=np.int64),
            "mu_E": float(np.asarray(z["mu_E"])),
            "sigma_E": float(np.asarray(z["sigma_E"])),
        }


def load_truth_state() -> tuple[int, dict[str, np.ndarray]]:
    blank = {
        "E_high_gt": np.full(N_TOTAL, np.nan, dtype=np.float64),
        "E_P_gt": np.full(N_TOTAL, np.nan, dtype=np.float64),
        "E_Q_gt": np.full(N_TOTAL, np.nan, dtype=np.float64),
        "E_coarse_gt": np.full(N_TOTAL, np.nan, dtype=np.float64),
    }
    if not OUT.is_file():
        return 0, blank
    with np.load(OUT) as z:
        done = int(np.asarray(z["truth_done"] if "truth_done" in z.files else z["done_truth"]))
        n_old = int(np.asarray(z["n_steps"])) if "n_steps" in z.files else done
        take = min(done, n_old, N_TOTAL)
        high_key = "E_high_gt" if "E_high_gt" in z.files else "E_true"
        p_key = "E_P_gt" if "E_P_gt" in z.files else "E_P_true"
        q_key = "E_Q_gt" if "E_Q_gt" in z.files else "E_Q_true"
        c_key = "E_coarse_gt" if "E_coarse_gt" in z.files else "E_coarse_true"
        blank["E_high_gt"][:take] = np.asarray(z[high_key], dtype=np.float64)[:take]
        blank["E_P_gt"][:take] = np.asarray(z[p_key], dtype=np.float64)[:take]
        blank["E_Q_gt"][:take] = np.asarray(z[q_key], dtype=np.float64)[:take]
        if c_key in z.files:
            blank["E_coarse_gt"][:take] = np.asarray(z[c_key], dtype=np.float64)[:take]
        # If the old file only covered the saved window, resume from there even if
        # truth_done claimed completeness for that shorter horizon.
        if take < N_TOTAL and np.isfinite(blank["E_high_gt"][:take]).all():
            if take >= N_SAVED and not np.isfinite(blank["E_high_gt"][N_SAVED:]).any():
                done = N_SAVED
            else:
                done = take
        else:
            done = take
    print(f"resume truth at {done}/{N_TOTAL}", flush=True)
    return done, blank


def save_series(done: int, pred: dict, truth: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lead = np.arange(1, N_TOTAL + 1, dtype=np.int64)
    tmp = OUT.with_name("gt_energy.tmp.npz")
    np.savez_compressed(
        tmp,
        lead=lead,
        stem_at_lead=STEM + STRIDE * lead,
        truth_done=np.asarray(done, dtype=np.int64),
        n_steps=np.asarray(N_TOTAL, dtype=np.int64),
        E_high=pred["E_high"],
        E_high_gt=truth["E_high_gt"],
        gap_high=pred["E_high"] - truth["E_high_gt"],
        E_coarse=pred["E_coarse"],
        E_coarse_gt=truth["E_coarse_gt"],
        gap_coarse=pred["E_coarse"] - truth["E_coarse_gt"],
        E_P=pred["E_P"],
        E_P_gt=truth["E_P_gt"],
        gap_P=pred["E_P"] - truth["E_P_gt"],
        E_Q=pred["E_Q"],
        E_Q_gt=truth["E_Q_gt"],
        gap_Q=pred["E_Q"] - truth["E_Q_gt"],
        mu_E=np.asarray(pred["mu_E"]),
        sigma_E=np.asarray(pred["sigma_E"]),
        exit_lead=pred["exit_lead"],
        entry_lead=pred["entry_lead"],
    )
    os.replace(tmp, OUT)


def omega(lead: int) -> np.ndarray:
    path = frame_path(DATA, STEM + STRIDE * int(lead))
    arr = np.asarray(scipy.io.loadmat(path)["Omega"], dtype=np.float32)
    if arr.shape != (IMG, IMG):
        raise RuntimeError(f"{path} shape {arr.shape}")
    return arr


def run_truth(device: torch.device) -> None:
    pred = load_pred()
    done, truth = load_truth_state()
    if done >= N_TOTAL and np.isfinite(truth["E_coarse_gt"]).all():
        print("truth energies already complete", flush=True)
        save_series(N_TOTAL, pred, truth)
        return
    waves = make_wavenumber_tensors(IMG, IMG, device)[:3]
    coarse_waves = make_wavenumber_tensors(IMG // DS, IMG // DS, device)[:3]
    batch = 16
    t0 = time.time()
    started = done
    while done < N_TOTAL:
        stop = min(done + batch, N_TOTAL)
        highs = []
        coarses = []
        for index in range(done, stop):
            lead = index + 1
            highs.append(omega(lead))
            # Coarse head is scored against D(u_{lead+1}) = D(frame at stem + 5*(lead+1)).
            coarses.append(omega(lead + 1))
        high = torch.from_numpy(np.stack(highs)[:, None]).to(device) / NORM
        next_high = torch.from_numpy(np.stack(coarses)[:, None]).to(device) / NORM
        lifted, residual = project(high)
        pooled = F.avg_pool2d(next_high, kernel_size=DS, stride=DS)
        truth["E_high_gt"][done:stop] = ke(high, waves)
        truth["E_P_gt"][done:stop] = ke(lifted, waves)
        truth["E_Q_gt"][done:stop] = ke(residual, waves)
        truth["E_coarse_gt"][done:stop] = ke(pooled, coarse_waves)
        done = stop
        if done % 800 == 0 or done == N_TOTAL:
            save_series(done, pred, truth)
        if done == started + batch or done % 800 == 0 or done == N_TOTAL:
            rate = (done - started) / max(time.time() - t0, 1e-6)
            print(
                f"truth {done}/{N_TOTAL} {rate:.1f} frame/s "
                f"E(u)={truth['E_high_gt'][done-1]:.4f}",
                flush=True,
            )
    print(f"wrote {OUT}", flush=True)


def mark(ax, exits, entries, every: bool) -> None:
    if every:
        for i, x in enumerate(exits.tolist()):
            ax.axvline(x, color="C3", lw=0.45, alpha=0.75, label="band exit" if i == 0 else None)
        for i, x in enumerate(entries.tolist()):
            ax.axvline(x, color="C2", lw=0.45, alpha=0.75, label="band entry" if i == 0 else None)
        return
    ax.axvline(int(exits[0]), color="C3", lw=0.9, label=f"first exit {int(exits[0])}")
    ax.axvline(int(entries[-1]), color="C2", lw=0.9, label=f"last entry {int(entries[-1])}")


def draw_pair(lead, pred, truth, gap, exits, entries, mu, sigma, title, pred_label, true_label, name, zoom: bool) -> None:
    if zoom:
        mask = lead >= ZOOM_LO
        ex = exits[exits >= ZOOM_LO]
        en = entries[entries >= ZOOM_LO]
        every = True
    else:
        mask = np.ones(lead.shape, dtype=bool)
        ex, en, every = exits, entries, False
    x = lead[mask]
    fig, axes = plt.subplots(2, 1, figsize=(11.4, 6.2), sharex=True)
    axes[0].plot(x, pred[mask], lw=0.7, label=pred_label)
    axes[0].plot(x, truth[mask], lw=0.7, label=true_label)
    if "high" in name or name.startswith("gt_P") or "coarse" in name:
        axes[0].axhline(mu, color="0.25", lw=0.7, label=r"$\mu$")
        axes[0].axhline(mu + 5 * sigma, color="0.45", ls=":", lw=0.7, label=r"$\mu\pm 5\sigma$")
        axes[0].axhline(mu - 5 * sigma, color="0.45", ls=":", lw=0.7)
    axes[0].set_ylabel("kinetic energy")
    axes[0].set_title(title)
    axes[1].plot(x, gap[mask], lw=0.7, color="C4", label=r"$E_{\mathrm{pred}}-E_{\mathrm{true}}$")
    axes[1].axhline(0.0, color="0.4", lw=0.6)
    axes[1].set_ylabel("energy gap")
    axes[1].set_xlabel("lead")
    for ax in axes:
        mark(ax, ex, en, every)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, frameon=False, ncol=2)
        ax.set_xlim(int(x[0]), int(x[-1]))
    fig.tight_layout()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_COPY.mkdir(parents=True, exist_ok=True)
    dest = PLOT_DIR / name
    fig.savefig(dest, dpi=140)
    plt.close(fig)
    shutil.copy(dest, PLOT_COPY / f"stem96085_{name}")


def run_gt_plots() -> None:
    with np.load(OUT) as z:
        if int(z["truth_done"]) < N_TOTAL:
            raise RuntimeError(f"truth stopped at {int(z['truth_done'])}/{N_TOTAL}")
        lead = np.asarray(z["lead"])
        exits = np.asarray(z["exit_lead"], dtype=np.int64)
        entries = np.asarray(z["entry_lead"], dtype=np.int64)
        mu = float(np.asarray(z["mu_E"]))
        sigma = float(np.asarray(z["sigma_E"]))
        series = {k: np.asarray(z[k], dtype=np.float64) for k in (
            "E_high", "E_high_gt", "gap_high",
            "E_coarse", "E_coarse_gt", "gap_coarse",
            "E_P", "E_P_gt", "gap_P",
            "E_Q", "E_Q_gt", "gap_Q",
        )}
    specs = (
        ("E_high", "E_high_gt", "gap_high", r"$E(\hat u)$", r"$E(u)$", "high field vs truth", "gt_high.png"),
        ("E_coarse", "E_coarse_gt", "gap_coarse", r"$E(\hat z)$", r"$E(Du_{\mathrm{next}})$", "coarse forecast vs truth", "gt_coarse.png"),
        ("E_P", "E_P_gt", "gap_P", r"$E(P\hat u)$", r"$E(Pu)$", "P kinetic energy vs truth", "gt_P.png"),
        ("E_Q", "E_Q_gt", "gap_Q", r"$E(Q\hat u)$", r"$E(Qu)$", "Q kinetic energy vs truth", "gt_Q.png"),
    )
    for pred_key, true_key, gap_key, pred_label, true_label, title, name in specs:
        draw_pair(lead, series[pred_key], series[true_key], series[gap_key], exits, entries, mu, sigma,
                  f"stem {STEM}, {title}", pred_label, true_label, name, False)
        draw_pair(lead, series[pred_key], series[true_key], series[gap_key], exits, entries, mu, sigma,
                  f"stem {STEM}, {title}, from lead {ZOOM_LO}", pred_label, true_label,
                  name.replace(".png", "_zoom.png"), True)
        print(
            f"{title} pred [{series[pred_key].min():.3f}, {series[pred_key].max():.3f}] "
            f"true [{series[true_key].min():.3f}, {series[true_key].max():.3f}] "
            f"gap [{series[gap_key].min():.3f}, {series[gap_key].max():.3f}]",
            flush=True,
        )


def _mark_norms(ax, exits, entries, every: bool) -> None:
    mark(ax, exits, entries, every)


def replot_error_norms() -> None:
    with np.load(COS_DIR / "series.npz") as z:
        lead = np.asarray(z["lead"])
        data = {k: np.asarray(z[k], dtype=np.float64) for k in (
            "e_norm", "eta_norm", "eps_u_norm", "eps_z_norm",
            "pe_norm", "qe_norm", "peps_norm", "qeps_norm",
        )}
    with np.load(ROOT / "energy.npz") as z:
        exits = np.asarray(z["exit_lead"], dtype=np.int64)
        entries = np.asarray(z["entry_lead"], dtype=np.int64)
    plot_dir = COS_DIR / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    rows_all = (
        ("e_norm", r"$\|e\|$ high free error"),
        ("eta_norm", r"$\|\eta\|$ coarse free error"),
        ("eps_u_norm", r"$\|\epsilon^u\|$ high injection"),
        ("eps_z_norm", r"$\|\epsilon^z\|$ coarse injection"),
        ("pe_norm", r"$\|Pe\|$"),
        ("qe_norm", r"$\|Qe\|$"),
        ("peps_norm", r"$\|P\epsilon^u\|$"),
        ("qeps_norm", r"$\|Q\epsilon^u\|$"),
    )
    rows_inj = (
        ("eps_u_norm", r"$\|\epsilon^u\|$ high resolution"),
        ("eps_z_norm", r"$\|\epsilon^z\|$ coarse"),
        ("e_norm", r"$\|e\|$ high free error"),
        ("eta_norm", r"$\|\eta\|$ coarse free error"),
    )
    specs = (
        ("error_norms.png", "error norms (log)", rows_all, False, lead >= 1),
        ("error_norms_zoom.png", f"error norms (log) from lead {ZOOM_LO}", rows_all, True, lead >= ZOOM_LO),
        ("injections.png", "injections with free errors (log)", rows_inj, False, lead >= 1),
        ("injections_zoom.png", f"injections with free errors (log) from lead {ZOOM_LO}", rows_inj, True, lead >= ZOOM_LO),
    )
    for name, subtitle, rows, every, mask in specs:
        fig, ax = plt.subplots(figsize=(11.2, 4.6))
        x = lead[mask]
        for key, label in rows:
            y = data[key][mask]
            ax.plot(x, np.maximum(y, 1e-30), lw=0.75, label=label)
        ex = exits[exits >= int(x[0])] if every else exits[:1]
        en = entries[entries >= int(x[0])] if every else entries[-1:]
        if not every:
            ex = exits[:1]
            en = entries[-1:]
        _mark_norms(ax, ex if every else exits[:1], en if every else entries[-1:], every)
        ax.set_yscale("log")
        ax.set_xlim(int(x[0]), int(x[-1]))
        ax.set_xlabel("lead")
        ax.set_ylabel("norm")
        ax.set_title(f"wavenumber 5, L=2, stem {STEM}, {subtitle}")
        ax.legend(fontsize=8, frameon=False, ncol=2)
        ax.grid(True, which="both", alpha=0.25)
        fig.tight_layout()
        dest = plot_dir / name
        fig.savefig(dest, dpi=140)
        plt.close(fig)
        shutil.copy(dest, PLOT_COPY / f"stem96085_{name}")
        print(f"wrote {dest}", flush=True)


def refresh_zip() -> None:
    if ZIP_PATH.is_file():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted((COS_DIR / "plots").glob("*.png")):
            zf.write(path, f"error_cosines/plots/{path.name}")
        for name in (
            "energy_exits_entries.png",
            "energy_exits_entries_zoom.png",
            "pq_exits_entries.png",
            "pq_exits_entries_zoom.png",
        ):
            zf.write(ROOT / name, name)
        for path in sorted(PLOT_DIR.glob("*.png")):
            zf.write(path, f"gt_energy/{path.name}")
    print(f"wrote {ZIP_PATH}", flush=True)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("run", "plot", "norms", "all"), default="all")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    if args.mode in ("run", "all"):
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested and is not available")
        run_truth(torch.device(args.device))
    if args.mode in ("plot", "all"):
        run_gt_plots()
    if args.mode in ("norms", "all"):
        replot_error_norms()
    if args.mode in ("plot", "norms", "all"):
        refresh_zip()
    print("STEM96085_GT_FULL_DONE", flush=True)


if __name__ == "__main__":
    main()
