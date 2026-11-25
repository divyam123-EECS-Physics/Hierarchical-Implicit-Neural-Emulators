#!/usr/bin/env python3
"""Kinetic energy of a free prediction, its coarse piece P, and its fine residual Q.

P = D+ D and Q = I - P act on the high-resolution prediction. The coarse-head
energy is computed on that head's own grid. No fields are written for a new rollout.
"""

from __future__ import annotations

import argparse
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
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.set_float32_matmul_precision("highest")

from eval.eval_kinetic_energy_survival import kinetic_energy_torch, make_wavenumber_tensors
from eval.eval_long_horizon_cases import (
    IMG,
    frame_path,
    init_latents,
    load_l2,
    load_l3,
    load_norm_frame,
    step_latents,
)
from l2_fd_jvp import apply_D, apply_Dplus

NORM = 10.0
N_STEPS = 62336
OUT = Path("/pscratch/sd/d/divyam/hine_runs/pq_prediction_energy")
K4 = "/pscratch/sd/d/divyam/training_data/paper_nx256_from10000"
K5 = "/pscratch/sd/d/divyam/training_data/paper_nx256_fkx5"

CASES = {
    "k5_l2": {
        "title": "wavenumber 5, L=2",
        "kind": "l2",
        "checkpoint": "/pscratch/sd/d/divyam/hine_runs/k5/l2/checkpoint-last.pth",
        "data": K5,
        "screen": "/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off/kinetic_energy_survival.npz",
        "levels": ({"name": "32", "ds": 8, "res": 32, "pred": "pred_coarse0.npy"},),
        "saved": {91620: "/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off/unstable/stem_91620"},
        "stems": (91620, 91625),
    },
    "k4_l2": {
        "title": "wavenumber 4, L=2",
        "kind": "l2",
        "checkpoint": "/pscratch/sd/d/divyam/hine_runs/plus_L2_m32/checkpoint-last.pth",
        "data": K4,
        "screen": "/pscratch/sd/d/divyam/hine_runs/plus_L2_m32/ke_long_20_tf32off/kinetic_energy_survival.npz",
        "levels": ({"name": "32", "ds": 8, "res": 32, "pred": "pred_coarse0.npy"},),
        "saved": {},
        "stems": (91625,),
    },
    "k4_l3": {
        "title": "wavenumber 4, L=3",
        "kind": "l3",
        "checkpoint": "/pscratch/sd/d/divyam/hine_runs/paper_1gpu/checkpoint-last.pth",
        "data": K4,
        "screen": "/pscratch/sd/d/divyam/hine_runs/paper_1gpu/ke_long_20/kinetic_energy_survival.npz",
        "levels": (
            {"name": "mid 32", "ds": 8, "res": 32, "pred": "pred_mid.npy"},
            {"name": "low 8", "ds": 32, "res": 8, "pred": "pred_low.npy"},
        ),
        "saved": {},
        "stems": (91625,),
    },
    "k5_l3": {
        "title": "wavenumber 5, L=3",
        "kind": "l3",
        "checkpoint": "/pscratch/sd/d/divyam/hine_runs/k5/l3/checkpoint-last.pth",
        "data": K5,
        "screen": "/pscratch/sd/d/divyam/hine_runs/k5/l3/ke_long_20/kinetic_energy_survival.npz",
        "levels": (
            {"name": "mid 32", "ds": 8, "res": 32, "pred": "pred_mid.npy"},
            {"name": "low 8", "ds": 32, "res": 8, "pred": "pred_low.npy"},
        ),
        "saved": {},
        "stems": (91625,),
    },
    "k4_l4": {
        "title": "wavenumber 4, L=4",
        "kind": "l2",
        "checkpoint": "/pscratch/sd/d/divyam/hine_runs/plus_L4_m64_32_8/checkpoint-last.pth",
        "data": K4,
        "screen": "/pscratch/sd/d/divyam/hine_runs/plus_L4_m64_32_8/ke_long_20/kinetic_energy_survival.npz",
        "levels": (
            {"name": "64", "ds": 4, "res": 64, "pred": "pred_coarse0.npy"},
            {"name": "32", "ds": 8, "res": 32, "pred": "pred_coarse1.npy"},
            {"name": "8", "ds": 32, "res": 8, "pred": "pred_coarse2.npy"},
        ),
        "saved": {91620: "/pscratch/sd/d/divyam/hine_runs/plus_L4_m64_32_8/ke_long_20/unstable/stem_91620"},
        "stems": (91620, 91625),
    },
    "k5_l4": {
        "title": "wavenumber 5, L=4",
        "kind": "l2",
        "checkpoint": "/pscratch/sd/d/divyam/hine_runs/k5/l4/checkpoint-last.pth",
        "data": K5,
        "screen": "/pscratch/sd/d/divyam/hine_runs/k5/l4/ke_long_20/kinetic_energy_survival.npz",
        "levels": (
            {"name": "64", "ds": 4, "res": 64, "pred": "pred_coarse0.npy"},
            {"name": "32", "ds": 8, "res": 32, "pred": "pred_coarse1.npy"},
            {"name": "8", "ds": 32, "res": 8, "pred": "pred_coarse2.npy"},
        ),
        "saved": {},
        "stems": (91625,),
    },
}


def stem_dir(tag: str, stem: int) -> Path:
    return OUT / tag / f"stem_{stem}"


def series_path(tag: str, stem: int) -> Path:
    return stem_dir(tag, stem) / "series.npz"


def screen_row(case: dict, stem: int) -> dict:
    with np.load(case["screen"]) as z:
        stems = np.asarray(z["ic_stem"], dtype=np.int64)
        row = int(np.where(stems == int(stem))[0][0])
        exit_index = int(np.asarray(z["first_exit"])[row])
        return {
            "ar_E": np.asarray(z["ar_E"][row], dtype=np.float64),
            "mu": float(np.asarray(z["mu_E"])),
            "sigma": float(np.asarray(z["sigma_E"])),
            "exit_lead": exit_index + 1 if exit_index >= 0 else -1,
            "lead": np.asarray(z["lead"], dtype=np.int64),
        }


class Waves:
    def __init__(self, device) -> None:
        self.device = device
        self._cache = {}

    def get(self, res: int):
        hit = self._cache.get(res)
        if hit is None:
            hit = make_wavenumber_tensors(res, res, self.device)[:3]
            self._cache[res] = hit
        return hit


def ke(field: torch.Tensor, waves) -> np.ndarray:
    omega = field[:, 0] * NORM
    return kinetic_energy_torch(omega, *waves).double().cpu().numpy()


def project(high: torch.Tensor, ds: int) -> tuple[torch.Tensor, torch.Tensor]:
    coarse = apply_D(high, ds)
    lifted = apply_Dplus(coarse, ds)
    return lifted, high - lifted


def energies_from_fields(high: torch.Tensor, coarses: list[torch.Tensor], levels, waves: Waves):
    e_high = ke(high, waves.get(IMG))
    e_p, e_q, e_c = [], [], []
    for level, coarse in zip(levels, coarses):
        lifted, residual = project(high, int(level["ds"]))
        e_p.append(ke(lifted, waves.get(IMG)))
        e_q.append(ke(residual, waves.get(IMG)))
        e_c.append(ke(coarse, waves.get(int(level["res"]))))
    return e_high, np.stack(e_p, axis=0), np.stack(e_q, axis=0), np.stack(e_c, axis=0)


def empty_arrays(n_levels: int):
    return {
        "E_high": np.full(N_STEPS, np.nan, dtype=np.float64),
        "E_P": np.full((n_levels, N_STEPS), np.nan, dtype=np.float64),
        "E_Q": np.full((n_levels, N_STEPS), np.nan, dtype=np.float64),
        "E_coarse": np.full((n_levels, N_STEPS), np.nan, dtype=np.float64),
    }


def save_series(tag, stem, done, arrays, meta, state=None) -> None:
    dest = stem_dir(tag, stem)
    dest.mkdir(parents=True, exist_ok=True)
    payload = {
        "done": np.asarray(done, dtype=np.int64),
        "n_steps": np.asarray(N_STEPS, dtype=np.int64),
        "stem": np.asarray(stem, dtype=np.int64),
        "lead": meta["lead"],
        "mu": np.asarray(meta["mu"]),
        "sigma": np.asarray(meta["sigma"]),
        "exit_lead": np.asarray(meta["exit_lead"], dtype=np.int64),
        "screen_E": np.asarray(meta["ar_E"][:N_STEPS], dtype=np.float64),
        "level_name": np.asarray([level["name"] for level in meta["levels"]]),
        "level_res": np.asarray([level["res"] for level in meta["levels"]], dtype=np.int64),
        **arrays,
    }
    tmp = dest / "series.tmp.npz"
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, dest / "series.npz")
    if state is None:
        return
    blob = {"done": int(done), "kind": state["kind"], "arrays": {key: np.asarray(val) for key, val in arrays.items()}}
    blob["high"] = state["high"].detach().cpu()
    if state["kind"] == "l3":
        blob["mid"] = state["mid"].detach().cpu()
        blob["low"] = state["low"].detach().cpu()
    else:
        blob["coarses"] = [c.detach().cpu() for c in state["coarses"]]
    tmp_pt = dest / "state.tmp.pt"
    torch.save(blob, tmp_pt)
    os.replace(tmp_pt, dest / "state.pt")


def load_series(tag, stem, n_levels):
    path = series_path(tag, stem)
    arrays = empty_arrays(n_levels)
    if not path.is_file():
        return 0, arrays
    with np.load(path) as z:
        done = int(np.asarray(z["done"]))
        for key in arrays:
            arrays[key] = np.asarray(z[key], dtype=np.float64)
    print(f"{tag} stem {stem} resume at {done}", flush=True)
    return done, arrays


def load_roll_state(tag, stem, device, dtype, kind):
    path = stem_dir(tag, stem) / "state.pt"
    if not path.is_file():
        return None, None, None
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    arrays = {key: np.asarray(val, dtype=np.float64) for key, val in blob["arrays"].items()}
    state = {"kind": kind, "high": blob["high"].to(device=device, dtype=dtype)}
    if kind == "l3":
        state["mid"] = blob["mid"].to(device=device, dtype=dtype)
        state["low"] = blob["low"].to(device=device, dtype=dtype)
        state["t"] = 2 * torch.ones(1, device=device, dtype=dtype)
    else:
        state["coarses"] = [c.to(device=device, dtype=dtype) for c in blob["coarses"]]
        state["t"] = None
    print(f"{tag} stem {stem} resume rollout at {int(blob['done'])}", flush=True)
    return int(blob["done"]), arrays, state


def run_saved(case, tag, stem, device) -> None:
    levels = case["levels"]
    meta = screen_row(case, stem)
    meta["levels"] = levels
    done, arrays = load_series(tag, stem, len(levels))
    if done >= N_STEPS:
        print(f"{tag} stem {stem} already complete", flush=True)
        return
    root = Path(case["saved"][stem])
    high_mm = np.load(root / "pred_high.npy", mmap_mode="r")
    coarse_mm = [np.load(root / level["pred"], mmap_mode="r") for level in levels]
    if high_mm.shape[0] < N_STEPS:
        raise RuntimeError(f"{root} pred_high has {high_mm.shape[0]} steps")
    waves = Waves(device)
    batch = 8 if device.type == "cpu" else 32
    t0 = time.time()
    started = done
    while done < N_STEPS:
        stop = min(done + batch, N_STEPS)
        high = torch.from_numpy(np.array(high_mm[done:stop], dtype=np.float32, copy=True)).to(device)
        coarses = [
            torch.from_numpy(np.array(mm[done:stop], dtype=np.float32, copy=True)).to(device)
            for mm in coarse_mm
        ]
        e_high, e_p, e_q, e_c = energies_from_fields(high, coarses, levels, waves)
        arrays["E_high"][done:stop] = e_high
        arrays["E_P"][:, done:stop] = e_p
        arrays["E_Q"][:, done:stop] = e_q
        arrays["E_coarse"][:, done:stop] = e_c
        done = stop
        if done == N_STEPS or done % 400 == 0:
            save_series(tag, stem, done, arrays, meta)
        if done == started + batch or done % 800 == 0 or done == N_STEPS:
            rate = (done - started) / max(time.time() - t0, 1e-6)
            print(f"{tag} stem {stem} saved {done}/{N_STEPS} {rate:.1f} step/s E={e_high[-1]:.4f}", flush=True)
    gap = np.nanmax(np.abs(arrays["E_high"] - meta["ar_E"][:N_STEPS]))
    print(f"{tag} stem {stem} max |E_high - screen| {gap:.3e}", flush=True)


def run_roll(case, tag, stem, device) -> None:
    levels = case["levels"]
    kind = case["kind"]
    meta = screen_row(case, stem)
    meta["levels"] = levels
    model, ema = (load_l3 if kind == "l3" else load_l2)(case["checkpoint"], device)
    dtype = next(ema.parameters()).dtype
    if kind == "l2":
        got = [(int(model.ds_factors[i]), int(model.latent_res[i])) for i in range(int(model.num_coarse))]
    else:
        got = [(int(model.ds_factor), int(model.ds_res)), (int(model.ds_factor_low), int(model.low_res))]
    expect = [(int(level["ds"]), int(level["res"])) for level in levels]
    if got != expect:
        raise RuntimeError(f"{tag} model levels {got} != {expect}")
    done, arrays = load_series(tag, stem, len(levels))
    state_done, state_arrays, state = load_roll_state(tag, stem, device, dtype, kind)
    if state is not None:
        done, arrays = state_done, state_arrays
    if done >= N_STEPS:
        print(f"{tag} stem {stem} rollout already complete", flush=True)
        save_series(tag, stem, done, arrays, meta)
        return
    if state is None:
        high0 = load_norm_frame(frame_path(Path(case["data"]), stem), NORM, device)
        state = init_latents(kind, ema, model, high0)
        state["kind"] = kind
    elif kind == "l2":
        state["t"] = float(model.num_coarse) * torch.ones(1, device=device, dtype=dtype)
    waves = Waves(device)
    t0 = time.time()
    started = done
    for step in range(done, N_STEPS):
        emitted = step_latents(kind, ema, state)
        high = state["high"].detach()
        coarses = [field.detach() for field in emitted]
        e_high, e_p, e_q, e_c = energies_from_fields(high, coarses, levels, waves)
        arrays["E_high"][step] = e_high[0]
        arrays["E_P"][:, step] = e_p[:, 0]
        arrays["E_Q"][:, step] = e_q[:, 0]
        arrays["E_coarse"][:, step] = e_c[:, 0]
        done = step + 1
        if done % 200 == 0 or done == N_STEPS:
            save_series(tag, stem, done, arrays, meta, state)
        if done == started + 1 or done % 50 == 0:
            rate = (done - started) / max(time.time() - t0, 1e-6)
            print(f"{tag} stem {stem} roll {done}/{N_STEPS} {rate:.2f} step/s E={float(e_high[0]):.4f}", flush=True)
    print(f"wrote {series_path(tag, stem)}", flush=True)


def plot_one(tag, case, stem) -> None:
    path = series_path(tag, stem)
    with np.load(path) as z:
        done = int(np.asarray(z["done"]))
        n_steps = int(np.asarray(z["n_steps"]))
        lead = np.asarray(z["lead"])
        e_high = np.asarray(z["E_high"], dtype=np.float64)
        screen_e = np.asarray(z["screen_E"], dtype=np.float64) if "screen_E" in z.files else None
        e_p = np.asarray(z["E_P"], dtype=np.float64)
        e_q = np.asarray(z["E_Q"], dtype=np.float64)
        e_c = np.asarray(z["E_coarse"], dtype=np.float64)
        names = [str(name) for name in np.asarray(z["level_name"])]
        mu = float(np.asarray(z["mu"]))
        sigma = float(np.asarray(z["sigma"]))
        exit_lead = int(np.asarray(z["exit_lead"]))
    if done < n_steps:
        raise RuntimeError(f"{tag} stem {stem} stopped at {done}/{n_steps}")
    n_levels = e_p.shape[0]
    fig, axes = plt.subplots(1 + n_levels, 1, figsize=(8.8, 3.1 * (1 + n_levels)), sharex=True)
    if n_levels == 0:
        axes = [axes]
    status = "unstable" if exit_lead > 0 else "stable"
    axes[0].plot(lead, e_high, lw=0.8, label=r"$E(\hat u)$")
    if screen_e is not None:
        axes[0].plot(lead, screen_e, lw=0.6, color="0.45", label="screen high-field energy")
    axes[0].axhline(mu, color="0.3", lw=0.8, label=r"$\mu$")
    axes[0].axhline(mu + 5 * sigma, color="0.5", ls=":", lw=0.8, label=r"$\mu\pm 5\sigma$")
    axes[0].axhline(mu - 5 * sigma, color="0.5", ls=":", lw=0.8)
    axes[0].set_ylabel("kinetic energy")
    axes[0].set_title(f"{case['title']}, stem {stem}, {status}")
    axes[0].grid(True, alpha=0.25)
    for i, name in enumerate(names):
        ax = axes[i + 1]
        ax.plot(lead, e_p[i], lw=0.8, label=rf"$E(P_{{{name}}}\hat u)$")
        ax.plot(lead, e_q[i], lw=0.8, label=rf"$E(Q_{{{name}}}\hat u)$")
        ax.plot(lead, e_c[i], lw=0.8, label=rf"$E$(coarse {name})")
        ax.set_ylabel("kinetic energy")
        ax.grid(True, alpha=0.25)
    if tag == "k5_l2" and int(stem) == 91620:
        labeled = False
        for lead_mark in (27995, 33072, 59606, 61923, 62305):
            for ax in axes:
                ax.axvline(
                    lead_mark,
                    color="C3",
                    ls="--",
                    lw=0.9,
                    label="instability boundary" if not labeled else None,
                )
            labeled = True
    elif exit_lead > 0:
        for ax in axes:
            ax.axvline(exit_lead, color="C3", ls="--", lw=0.9, label="instability boundary")
    for ax in axes:
        ax.legend(fontsize=8, frameon=False)
    axes[-1].set_xlabel("lead")
    fig.tight_layout()
    plot = stem_dir(tag, stem) / "energy.png"
    fig.savefig(plot, dpi=140)
    plt.close(fig)
    print(f"wrote {plot}", flush=True)


def write_zip() -> None:
    zip_path = OUT / "pq_prediction_energy.zip"
    if zip_path.is_file():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(OUT.glob("*/*/energy.png")):
            zf.write(path, f"{path.parent.parent.name}/{path.parent.name}/energy.png")
    print(f"wrote {zip_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True, choices=tuple(CASES))
    p.add_argument("--stem", type=int, required=True)
    p.add_argument("--mode", choices=("saved", "roll", "plot", "all"), default="all")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    case = CASES[args.tag]
    if args.stem not in case["stems"]:
        raise SystemExit(f"{args.tag} does not include stem {args.stem}")
    if args.mode == "plot":
        plot_one(args.tag, case, args.stem)
        write_zip()
        return
    saved = args.stem in case["saved"] and (Path(case["saved"][args.stem]) / "pred_high.npy").is_file()
    mode = "saved" if args.mode == "all" and saved else ("roll" if args.mode == "all" else args.mode)
    if mode == "saved" and not saved:
        raise RuntimeError(f"{args.tag} stem {args.stem} has no saved prediction")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is not available")
    device = torch.device(args.device if mode == "roll" or args.device == "cuda" else "cpu")
    if mode == "saved":
        run_saved(case, args.tag, args.stem, device)
    else:
        run_roll(case, args.tag, args.stem, device)
    if args.mode == "all":
        plot_one(args.tag, case, args.stem)
        write_zip()


if __name__ == "__main__":
    main()
