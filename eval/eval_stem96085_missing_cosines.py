#!/usr/bin/env python3
"""Cosines that were not drawn as their own panels for stem 96085.

cos(sum epsilon^u, rho) is derived from the saved norms. cos(D sum, rho^eta)
is already in the series. cos(D sum, epsilon^z) is a teacher-forced replay.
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

from eval.eval_long_horizon_cases import IMG, frame_path, load_l2
from l2_fd_jvp import apply_D, make_point, model_step
from l2_retention import _cos

STEM = 96085
STRIDE = 5
NORM = 10.0
DS = 8
N_TOTAL = 77336
ZOOM_LO = 54127
DATA = Path("/global/homes/d/divyam/TACSLAB/k5_data")
CKPT = "/pscratch/sd/d/divyam/hine_runs/k5/l2/checkpoint-last.pth"
ROOT = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end")
SERIES = ROOT / "error_cosines" / "series.npz"
ENERGY = ROOT / "energy.npz"
OUT = ROOT / "error_cosines" / "dsum_eps_z.npz"
PLOT_DIR = ROOT / "error_cosines" / "plots"
PLOT_COPY = _EVAL / "_plots"
ZIP_PATH = ROOT / "stem96085_plots.zip"


class Frames:
    def __init__(self) -> None:
        self._cache: dict[int, np.ndarray] = {}

    def omega(self, index: int) -> np.ndarray:
        hit = self._cache.get(index)
        if hit is None:
            path = frame_path(DATA, STEM + STRIDE * int(index))
            hit = np.asarray(scipy.io.loadmat(path)["Omega"], dtype=np.float32)
            self._cache[index] = hit
            for key in list(self._cache):
                if key < index - 4:
                    del self._cache[key]
        return hit


def marks():
    with np.load(ENERGY) as z:
        return np.asarray(z["exit_lead"], dtype=np.int64), np.asarray(z["entry_lead"], dtype=np.int64)


def derive_cos_sum_rho(z) -> np.ndarray:
    e = np.asarray(z["e_norm"], dtype=np.float64)
    s = np.asarray(z["sum_u_norm"], dtype=np.float64)
    r = np.asarray(z["rho_norm"], dtype=np.float64)
    cos_es = np.asarray(z["cos_e_sum_u"], dtype=np.float64)
    inner = cos_es * e * s
    predicted = np.sqrt(np.maximum(e * e + s * s - 2.0 * inner, 0.0))
    rel = np.abs(predicted - r) / np.maximum(r, 1.0)
    body = rel[1:]
    body = body[np.isfinite(body)]
    print(f"rho identity median rel {float(np.median(body)):.3e} max {float(np.max(body)):.3e}", flush=True)
    if float(np.median(body)) > 1e-3:
        raise RuntimeError("rho is not e - sum at the stored norms")
    out = np.full(e.shape, np.nan, dtype=np.float64)
    ok = (s > 0.0) & (r > 0.0) & np.isfinite(inner)
    out[ok] = (inner[ok] - s[ok] * s[ok]) / (s[ok] * r[ok])
    return out


def mark(ax, exits, entries, every: bool) -> None:
    if every:
        for i, x in enumerate(exits.tolist()):
            ax.axvline(x, color="C3", lw=0.45, alpha=0.75, label="band exit" if i == 0 else None)
        for i, x in enumerate(entries.tolist()):
            ax.axvline(x, color="C2", lw=0.45, alpha=0.75, label="band entry" if i == 0 else None)
        return
    ax.axvline(int(exits[0]), color="C3", lw=0.9, label=f"first exit {int(exits[0])}")
    ax.axvline(int(entries[-1]), color="C2", lw=0.9, label=f"last entry {int(entries[-1])}")


def draw(lead, curves, exits, entries, title, name, zoom: bool) -> None:
    if zoom:
        mask = lead >= ZOOM_LO
        ex = exits[exits >= ZOOM_LO]
        en = entries[entries >= ZOOM_LO]
        every = True
    else:
        mask = lead >= 1
        ex, en, every = exits, entries, False
    x = lead[mask]
    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    for y, label in curves:
        ax.plot(x, y[mask], lw=0.75, label=label)
    ax.axhline(0.0, color="0.4", lw=0.6)
    mark(ax, ex, en, every)
    ax.set_xlim(int(x[0]), int(x[-1]))
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("lead")
    ax.set_ylabel("cosine")
    ax.set_title(title)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_COPY.mkdir(parents=True, exist_ok=True)
    dest = PLOT_DIR / name
    fig.savefig(dest, dpi=140)
    plt.close(fig)
    shutil.copy(dest, PLOT_COPY / f"stem96085_{name}")
    print(f"wrote {dest}", flush=True)


def plot_saved() -> None:
    exits, entries = marks()
    with np.load(SERIES) as z:
        lead = np.asarray(z["lead"])
        cos_sum_rho = derive_cos_sum_rho(z)
        cos_p = np.asarray(z["cos_Psum_Prho"], dtype=np.float64)
        cos_q = np.asarray(z["cos_Qsum_Qrho"], dtype=np.float64)
        cos_dsum_rho = np.asarray(z["cos_rho_eta_dsum"], dtype=np.float64)
    title = r"stem 96085, $\cos(\sum\epsilon^u,\rho)$ and its $P$/$Q$ versions"
    curves = (
        (cos_sum_rho, r"$\cos(\sum\epsilon^u,\rho)$"),
        (cos_p, r"$\cos(P\sum\epsilon^u,P\rho)$"),
        (cos_q, r"$\cos(Q\sum\epsilon^u,Q\rho)$"),
    )
    draw(lead, curves, exits, entries, title, "cos_sum_rho_pq.png", False)
    draw(lead, curves, exits, entries, title + f", from lead {ZOOM_LO}", "cos_sum_rho_pq_zoom.png", True)
    rho_title = r"stem 96085, $\cos(D\sum\epsilon^u,\rho^{\eta})$, latent retention residual and coarse $\rho^{z}$"
    rho_label = r"$\cos(D\sum\epsilon^u,\rho^{\eta}=\rho^{z})$"
    draw(lead, ((cos_dsum_rho, rho_label),), exits, entries, rho_title, "cos_dsum_rho_eta.png", False)
    draw(
        lead,
        ((cos_dsum_rho, rho_label),),
        exits,
        entries,
        rho_title + f", from lead {ZOOM_LO}",
        "cos_dsum_rho_eta_zoom.png",
        True,
    )
    np.savez_compressed(ROOT / "error_cosines" / "cos_sum_rho.npz", lead=lead, cos_sum_rho=cos_sum_rho)


def load_replay():
    cos = np.full(N_TOTAL + 1, np.nan, dtype=np.float64)
    path = OUT
    if not path.is_file():
        return 0, cos, None
    with np.load(path) as z:
        done = int(np.asarray(z["done"]))
        cos[: done + 1] = np.asarray(z["cos_dsum_eps_z"], dtype=np.float64)[: done + 1]
    state_path = OUT.with_name("dsum_eps_z_state.pt")
    print(f"resume replay at {done}", flush=True)
    return done, cos, state_path if state_path.is_file() else None


def save_replay(done, cos, sum_u) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_name("dsum_eps_z.tmp.npz")
    np.savez_compressed(
        tmp,
        done=np.asarray(done, dtype=np.int64),
        lead=np.arange(N_TOTAL + 1, dtype=np.int64),
        cos_dsum_eps_z=cos,
    )
    os.replace(tmp, OUT)
    blob = {"done": int(done), "sum_u": sum_u.detach().cpu()}
    tmp_pt = OUT.with_name("dsum_eps_z_state.tmp.pt")
    torch.save(blob, tmp_pt)
    os.replace(tmp_pt, OUT.with_name("dsum_eps_z_state.pt"))


def replay(device) -> None:
    done, cos, _ = load_replay()
    if done >= N_TOTAL:
        print("replay already complete", flush=True)
        return
    model, ema = load_l2(CKPT, device)
    dtype = next(ema.parameters()).dtype
    state_path = OUT.with_name("dsum_eps_z_state.pt")
    if done > 0 and state_path.is_file():
        try:
            blob = torch.load(state_path, map_location=device, weights_only=False)
        except TypeError:
            blob = torch.load(state_path, map_location=device)
        if int(blob["done"]) != done:
            raise RuntimeError(f"state done {blob['done']} != series {done}")
        sum_u = blob["sum_u"].to(device=device, dtype=dtype)
    else:
        sum_u = torch.zeros(1, 1, IMG, IMG, device=device, dtype=dtype)
        done = 0
        cos[0] = np.nan
    frames = Frames()
    print(
        f"host={os.uname().nodename} replay {done}/{N_TOTAL} "
        f"tf32_matmul={torch.backends.cuda.matmul.allow_tf32}",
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
        sum_u = (sum_u + eps_u).detach()
        cos[n + 1] = _cos(apply_D(sum_u, DS), eps_z)
        done = n + 1
        if done % 200 == 0 or done == N_TOTAL:
            save_replay(done, cos, sum_u)
        if done == started + 1 or done % 50 == 0 or done == N_TOTAL:
            rate = (done - started) / max(time.time() - t0, 1e-6)
            print(f"lead {done}/{N_TOTAL} {rate:.2f} step/s cos={cos[done]:.3f}", flush=True)
    print(f"wrote {OUT}", flush=True)


def plot_replay() -> None:
    exits, entries = marks()
    with np.load(OUT) as z:
        if int(z["done"]) < N_TOTAL:
            raise RuntimeError(f"replay stopped at {int(z['done'])}")
        lead = np.asarray(z["lead"])
        cos = np.asarray(z["cos_dsum_eps_z"], dtype=np.float64)
    label = r"$\cos(D\sum\epsilon^u,\epsilon^z)$"
    title = r"stem 96085, downsampled accumulation vs coarse injection"
    draw(lead, ((cos, label),), exits, entries, title, "cos_dsum_eps_z.png", False)
    draw(lead, ((cos, label),), exits, entries, title + f", from lead {ZOOM_LO}", "cos_dsum_eps_z_zoom.png", True)


def refresh_zip() -> None:
    if ZIP_PATH.is_file():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(PLOT_DIR.glob("*.png")):
            zf.write(path, f"error_cosines/plots/{path.name}")
        for name in (
            "energy_exits_entries.png",
            "energy_exits_entries_zoom.png",
            "pq_exits_entries.png",
            "pq_exits_entries_zoom.png",
        ):
            zf.write(ROOT / name, name)
        gt = ROOT / "gt_energy"
        if gt.is_dir():
            for path in sorted(gt.glob("*.png")):
                zf.write(path, f"gt_energy/{path.name}")
    print(f"wrote {ZIP_PATH}", flush=True)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("saved", "replay", "plot-replay", "all"), default="saved")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    if args.mode in ("saved", "all"):
        plot_saved()
        refresh_zip()
    if args.mode in ("replay", "all"):
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested and is not available")
        replay(torch.device(args.device))
        plot_replay()
        refresh_zip()
        print("STEM96085_DSUM_EPS_DONE", flush=True)
    if args.mode == "plot-replay":
        plot_replay()
        refresh_zip()


if __name__ == "__main__":
    main()
