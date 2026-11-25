#!/usr/bin/env python3
"""Batch-size-1 L=2 screen of 100 evenly spaced eval stems.

Each stem is rolled alone. High and coarse fields are written during that roll.
If the high-field energy never leaves the band, those field files are deleted.
Unstable stems keep pred_high.npy and pred_coarse0.npy from this same roll.
"""

from __future__ import annotations

import argparse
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

import numpy as np
import torch
from torch.nn import functional as F

from eval.eval_long_horizon_cases import (  # noqa: E402  (sets TF32 off on import)
    EVAL_LO,
    EVAL_HI,
    IMG,
    NORM,
    SIGMA_MULT,
    field_energy,
    first_exit,
    frame_path,
    grid_stems,
    init_latents,
    levels_for,
    load_l2,
    load_norm_frame,
    load_physical,
    load_reference,
    open_memmap,
    plot_one_unstable,
    plot_screen,
    plot_unstable_overlay,
    restore_time,
    spatial_mse,
    step_latents,
    survival_curve,
    target_stem,
    wave_cache,
)
from eval.eval_ke_long_rollout import choose_ics

N_STEPS = 62336
N_ICS = 100


def eval_stems(n_ics: int) -> np.ndarray:
    grid = grid_stems(EVAL_LO, EVAL_HI)
    picked = grid[choose_ics(len(grid), n_ics)]
    if int(picked[0]) != 91625 or int(picked[-1]) != 105000:
        raise RuntimeError(f"eval spacing drifted: {int(picked[0])} .. {int(picked[-1])}")
    return picked


def stem_dir(save_dir: Path, stem: int) -> Path:
    return save_dir / "per_stem" / f"stem_{int(stem)}"


def load_done(folder: Path):
    path = folder / "energy.npz"
    if not path.is_file():
        return 0, None
    with np.load(path) as z:
        done = int(np.asarray(z["done"]))
        kept = z["kept_fields"] if "kept_fields" in z.files else None
        high = np.asarray(z["high_E"], dtype=np.float64)
        coarse = np.asarray(z["coarse_E"], dtype=np.float64)
    return done, {"high_E": high, "coarse_E": coarse, "kept_fields": None if kept is None else bool(np.asarray(kept))}


def save_energy(folder: Path, done: int, high_E, coarse_E, kept, stem: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "energy.tmp.npz"
    payload = dict(
        done=np.asarray(done, dtype=np.int64),
        n_steps=np.asarray(N_STEPS, dtype=np.int64),
        stem=np.asarray(stem, dtype=np.int64),
        high_E=np.asarray(high_E, dtype=np.float64),
        coarse_E=np.asarray(coarse_E, dtype=np.float64),
    )
    if kept is not None:
        payload["kept_fields"] = np.asarray(bool(kept))
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, folder / "energy.npz")


def drop_fields(folder: Path) -> None:
    for path in folder.glob("pred_*.npy"):
        path.unlink()
    state = folder / "state.pt"
    if state.exists():
        state.unlink()


def roll_stem(kind, ema, model, levels, stem, data_root, save_dir, device, waves_of, mu, sigma) -> None:
    unstable_energy = save_dir / "unstable" / f"stem_{int(stem)}" / "energy.npz"
    if unstable_energy.is_file():
        with np.load(unstable_energy) as z:
            if int(np.asarray(z["done"])) >= N_STEPS:
                print(f"stem {stem} already kept as unstable", flush=True)
                return
    folder = stem_dir(save_dir, stem)
    folder.mkdir(parents=True, exist_ok=True)
    done, prior = load_done(folder)
    if done >= N_STEPS and prior is not None and prior["kept_fields"] is not None:
        print(f"stem {stem} already finished kept={prior['kept_fields']}", flush=True)
        return
    n_levels = len(levels)
    high_E = np.full(N_STEPS, np.nan, dtype=np.float64)
    coarse_E = np.full((n_levels, N_STEPS), np.nan, dtype=np.float64)
    mse_high = np.full(N_STEPS, np.nan, dtype=np.float64)
    mse_coarse = np.full((n_levels, N_STEPS), np.nan, dtype=np.float64)
    consist = np.full((n_levels, N_STEPS), np.nan, dtype=np.float64)
    ke_gt = np.full((n_levels, N_STEPS), np.nan, dtype=np.float64)
    state_path = folder / "state.pt"
    if state_path.is_file():
        try:
            blob = torch.load(state_path, map_location=device, weights_only=False)
        except TypeError:
            blob = torch.load(state_path, map_location=device)
        done = int(blob["done"])
        high_E[:done] = np.asarray(blob["high_E"])[:done]
        coarse_E[:, :done] = np.asarray(blob["coarse_E"])[:, :done]
        mse_high[:done] = np.asarray(blob["mse_high"])[:done]
        mse_coarse[:, :done] = np.asarray(blob["mse_coarse"])[:, :done]
        consist[:, :done] = np.asarray(blob["consist"])[:, :done]
        ke_gt[:, :done] = np.asarray(blob["ke_gt"])[:, :done]
        state = {
            "high": blob["high"].to(device),
            "coarses": [c.to(device) for c in blob["coarses"]],
            "t": None,
        }
        restore_time("l2", state, model, 1)
        held_high = [t.to(device) for t in blob["held_high"]]
        held_coarse = [[c.to(device) for c in step_c] for step_c in blob["held_coarse"]]
        print(f"stem {stem} resume at {done}", flush=True)
    else:
        state = init_latents("l2", ema, model, load_norm_frame(frame_path(data_root, stem), NORM, device))
        done = 0
        held_high, held_coarse = [], []
    if done >= N_STEPS:
        finish_stem(folder, stem, high_E, coarse_E, mse_high, mse_coarse, consist, ke_gt, levels, mu, sigma, save_dir)
        return
    high_waves = waves_of(IMG)
    coarse_waves = [waves_of(int(level["res"])) for level in levels]
    pred_high = open_memmap(folder / "pred_high.npy", (N_STEPS, 1, IMG, IMG))
    pred_c = [
        open_memmap(folder / f"pred_{level['name']}.npy", (N_STEPS, 1, int(level["res"]), int(level["res"])))
        for level in levels
    ]
    max_lag = max(int(level["lag"]) for level in levels)
    t0 = time.time()
    started = done
    for step in range(done, N_STEPS):
        emitted = step_latents("l2", ema, state)
        pred_high[step] = state["high"].detach().float().cpu().numpy()[0]
        high_E[step] = float(field_energy(state["high"], NORM, high_waves)[0])
        for i, field in enumerate(emitted):
            pred_c[i][step] = field.detach().float().cpu().numpy()[0]
            coarse_E[i, step] = float(field_energy(field, NORM, coarse_waves[i])[0])
        high_gt = frame_path(data_root, target_stem(stem, step, 1))
        if high_gt.is_file():
            mse_high[step] = float(spatial_mse(state["high"], load_norm_frame(high_gt, NORM, device))[0])
        for i, level in enumerate(levels):
            gt_path = frame_path(data_root, target_stem(stem, step, int(level["gt_ahead"])))
            if gt_path.is_file():
                physical = load_physical(gt_path).to(device).view(1, 1, IMG, IMG)
                pooled = F.avg_pool2d(physical, kernel_size=int(level["ds"]), stride=int(level["ds"]))
                mse_coarse[i, step] = float(spatial_mse(emitted[i], pooled / float(NORM))[0])
                ke_gt[i, step] = float(field_energy(pooled / float(NORM), NORM, coarse_waves[i])[0])
        held_high.append(state["high"].detach())
        held_coarse.append([field.detach() for field in emitted])
        while len(held_high) > max_lag + 1:
            held_high.pop(0)
            held_coarse.pop(0)
        for i, level in enumerate(levels):
            lag = int(level["lag"])
            if step >= lag:
                pooled_pred = F.avg_pool2d(held_high[-1], kernel_size=int(level["ds"]), stride=int(level["ds"]))
                consist[i, step - lag] = float(spatial_mse(held_coarse[-1 - lag][i], pooled_pred)[0])
        done = step + 1
        if done % 1000 == 0 or done == N_STEPS:
            pred_high.flush()
            for mm in pred_c:
                mm.flush()
            blob = {
                "done": done,
                "kind": "l2",
                "high": state["high"].detach().cpu(),
                "coarses": [c.detach().cpu() for c in state["coarses"]],
                "high_E": high_E,
                "coarse_E": coarse_E,
                "mse_high": mse_high,
                "mse_coarse": mse_coarse,
                "consist": consist,
                "ke_gt": ke_gt,
                "held_high": [t.detach().cpu() for t in held_high],
                "held_coarse": [[c.detach().cpu() for c in step_c] for step_c in held_coarse],
            }
            tmp = folder / "state.tmp.pt"
            torch.save(blob, tmp)
            os.replace(tmp, state_path)
            save_energy(folder, done, high_E, coarse_E, None, stem)
        if done == started + 1 or done % 200 == 0:
            rate = (done - started) / max(time.time() - t0, 1e-6)
            print(f"stem {stem} {done}/{N_STEPS} {rate:.2f} step/s E={high_E[done-1]:.4f}", flush=True)
    del pred_high, pred_c
    finish_stem(folder, stem, high_E, coarse_E, mse_high, mse_coarse, consist, ke_gt, levels, mu, sigma, save_dir)


def finish_stem(folder, stem, high_E, coarse_E, mse_high, mse_coarse, consist, ke_gt, levels, mu, sigma, save_dir) -> None:
    exit_i = int(first_exit(high_E.reshape(1, -1), mu, sigma)[0])
    lead = np.arange(1, N_STEPS + 1, dtype=np.int64)
    if exit_i < 0:
        drop_fields(folder)
        save_energy(folder, N_STEPS, high_E, coarse_E, False, stem)
        print(f"stem {stem} stayed in band; fields deleted", flush=True)
        return
    dest = save_dir / "unstable" / f"stem_{stem}"
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(folder, dest)
    folder = dest
    tmp = folder / "errors.tmp.npz"
    np.savez_compressed(
        tmp,
        done=np.asarray(N_STEPS, dtype=np.int64),
        stem=np.asarray(stem, dtype=np.int64),
        lead=lead,
        mse_high=mse_high,
        mse_coarse=mse_coarse,
        consist=consist,
        ke_coarse=coarse_E,
        ke_coarse_gt=ke_gt,
        level_names=np.asarray([level["name"] for level in levels]),
        first_exit=np.asarray(exit_i, dtype=np.int64),
    )
    os.replace(tmp, folder / "errors.npz")
    state = folder / "state.pt"
    if state.exists():
        state.unlink()
    save_energy(folder, N_STEPS, high_E, coarse_E, True, stem)
    # energy.npz now lives under unstable/; also keep a pointer copy for the assembler
    link = stem_dir(save_dir, stem)
    link.parent.mkdir(parents=True, exist_ok=True)
    if not (link / "energy.npz").exists():
        os.symlink(folder / "energy.npz", link / "energy.npz")
    plot_one_unstable(folder, lead, mse_high, mse_coarse, consist, coarse_E, ke_gt, levels, stem)
    print(f"stem {stem} left the band at lead {exit_i + 1}; fields kept", flush=True)


def assemble(save_dir: Path, stems: np.ndarray, mu: float, sigma: float, names: list[str], checkpoint: str) -> None:
    highs, coarses, exits = [], [], []
    for stem in stems.tolist():
        folder = stem_dir(save_dir, int(stem))
        unstable = save_dir / "unstable" / f"stem_{int(stem)}" / "energy.npz"
        path = folder / "energy.npz" if (folder / "energy.npz").is_file() else unstable
        with np.load(path) as z:
            if int(z["done"]) < N_STEPS:
                raise RuntimeError(f"stem {stem} incomplete")
            highs.append(np.asarray(z["high_E"], dtype=np.float64))
            coarses.append(np.asarray(z["coarse_E"], dtype=np.float64))
        exits.append(int(first_exit(highs[-1].reshape(1, -1), mu, sigma)[0]))
    high_E = np.stack(highs, axis=0)
    coarse_E = np.stack(coarses, axis=0)
    exits_a = np.asarray(exits, dtype=np.int64)
    lead = np.arange(1, N_STEPS + 1, dtype=np.int64)
    split = np.asarray(["eval"] * stems.size)
    tmp = save_dir / "kinetic_energy_survival.tmp.npz"
    np.savez_compressed(
        tmp,
        lead=lead,
        ar_E=high_E,
        coarse_E=coarse_E,
        level_names=np.asarray(names),
        S_ar=survival_curve(high_E, mu, sigma, SIGMA_MULT),
        mu_E=np.asarray(mu),
        sigma_E=np.asarray(sigma),
        sigma_mult=np.asarray(SIGMA_MULT),
        ic_stem=stems,
        split=split,
        first_exit=exits_a,
        n_steps_done=np.asarray(N_STEPS, dtype=np.int64),
        n_steps_requested=np.asarray(N_STEPS, dtype=np.int64),
        checkpoint=np.asarray(checkpoint),
        kind=np.asarray("l2"),
        batch_ics=np.asarray(1, dtype=np.int64),
    )
    os.replace(tmp, save_dir / "kinetic_energy_survival.npz")
    plot_screen(save_dir, lead, high_E, coarse_E, names, mu, sigma, exits_a, split)
    unstable = stems[exits_a >= 0]
    unstable_exit = exits_a[exits_a >= 0]
    np.savez_compressed(
        save_dir / "unstable_ics.npz",
        ic_stem=unstable,
        first_exit=unstable_exit,
        lead_at_exit=np.where(unstable_exit >= 0, unstable_exit + 1, -1),
    )
    rows = []
    for stem in unstable.tolist():
        err = save_dir / "unstable" / f"stem_{int(stem)}" / "errors.npz"
        pred = save_dir / "unstable" / f"stem_{int(stem)}" / "pred_high.npy"
        if not err.is_file() or not pred.is_file():
            raise RuntimeError(f"unstable stem {int(stem)} is missing fields")
        rows.append((int(stem), err))
    plot_unstable_overlay(save_dir, rows)
    print(
        f"unstable {unstable.tolist()} first_exit={unstable_exit.tolist()} "
        f"S(end)={float(survival_curve(high_E, mu, sigma, SIGMA_MULT)[-1]):.3%}",
        flush=True,
    )
    print(f"LONG_BATCH1_DONE n_unstable={len(rows)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--ref-cache", type=Path, required=True)
    p.add_argument("--save-dir", type=Path, required=True)
    p.add_argument("--n-ics", type=int, default=N_ICS)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is not available")
    device = torch.device(args.device)
    stems = eval_stems(args.n_ics)
    mu, sigma, _ = load_reference(args.ref_cache)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.save_dir / "stems.npy", stems)
    print(
        f"host={os.uname().nodename} n_ics={stems.size} first={int(stems[0])} last={int(stems[-1])} "
        f"mu={mu:.8g} sigma={sigma:.8g} tf32_matmul={torch.backends.cuda.matmul.allow_tf32} "
        f"tf32_cudnn={torch.backends.cudnn.allow_tf32} precision={torch.get_float32_matmul_precision()}",
        flush=True,
    )
    print(f"stems={stems.tolist()}", flush=True)
    model, ema = load_l2(args.checkpoint, device)
    levels = levels_for("l2", model)
    if len(levels) != 1 or levels[0]["name"] != "coarse0":
        raise RuntimeError(f"expected one coarse0 level, got {levels}")
    cache = wave_cache(device)
    for stem in stems.tolist():
        roll_stem("l2", ema, model, levels, int(stem), args.data_root, args.save_dir, device, cache["get"], mu, sigma)
    assemble(args.save_dir, stems, mu, sigma, [level["name"] for level in levels], args.checkpoint)


if __name__ == "__main__":
    main()
