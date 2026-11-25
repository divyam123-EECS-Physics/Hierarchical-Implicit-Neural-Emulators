#!/usr/bin/env python3
"""Build one kinetic-energy reference cache on the short or long stem window.

The long window is stems 10000..416680 (406681 frames), the same end for both
wavenumbers. This script refuses to write the existing short caches.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
import scipy.io
import torch
from tqdm import tqdm

from eval.eval_kinetic_energy_survival import (
    IMG_SIZE,
    REF_BATCH,
    kinetic_energy_torch,
    make_wavenumber_tensors,
)
from eval.ke_horizon import (
    HORIZONS,
    STEM_MIN,
    assert_not_short_cache,
    stem_max as horizon_stem_max,
)

TRAIN_MAX = 91015
VAL_MAX = 91620


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--horizon", choices=HORIZONS, default="long")
    p.add_argument("--batch", type=int, default=REF_BATCH)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    return p.parse_args()


def frame_path(root: Path, stem: int) -> Path:
    if stem <= TRAIN_MAX:
        split = "train"
    elif stem <= VAL_MAX:
        split = "validation"
    else:
        split = "eval"
    return root / split / f"{stem}.mat"


def load_omega(path: Path) -> np.ndarray:
    omega = np.asarray(scipy.io.loadmat(path)["Omega"], dtype=np.float32)
    if omega.shape != (IMG_SIZE, IMG_SIZE):
        raise ValueError(f"{path}: expected {(IMG_SIZE, IMG_SIZE)}, got {omega.shape}")
    return omega


def main() -> None:
    args = parse_args()
    if args.batch < 1:
        raise ValueError(f"batch must be >= 1, got {args.batch}")
    stem_min = STEM_MIN
    stem_max = horizon_stem_max(args.horizon)
    out = args.out
    assert_not_short_cache(out)
    stems = np.arange(stem_min, stem_max + 1, dtype=np.int64)
    for probe in (int(stems[0]), int(stems[-1])):
        path = frame_path(args.data_root, probe)
        if not path.is_file():
            raise FileNotFoundError(path)

    if out.is_file():
        with np.load(out) as cached:
            cached_stems = np.asarray(cached["stems"], dtype=np.int64)
            mu = float(np.asarray(cached["mu_E"]))
            sigma = float(np.asarray(cached["sigma_E"]))
        if cached_stems.shape == stems.shape and np.array_equal(cached_stems, stems):
            print(
                f"already complete {out} n={cached_stems.size} mu={mu:.8g} sigma={sigma:.8g}",
                flush=True,
            )
            return
        raise RuntimeError(f"{out} exists with a different stem range; refusing to overwrite")

    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    partial = out.with_name(out.stem + ".partial.npz")
    energies = np.empty(stems.size, dtype=np.float64)
    done = 0
    if partial.is_file():
        with np.load(partial) as part:
            part_stems = np.asarray(part["stems"], dtype=np.int64)
            part_done = int(np.asarray(part["done"]))
            part_energies = np.asarray(part["energies"], dtype=np.float64)
        if part_stems.shape == stems.shape and np.array_equal(part_stems, stems):
            if part_energies.shape != stems.shape or not 0 <= part_done <= stems.size:
                raise RuntimeError(f"bad partial {partial}")
            energies[:part_done] = part_energies[:part_done]
            done = part_done
            print(f"resuming {partial} at {done}/{stems.size}", flush=True)
        else:
            raise RuntimeError(f"{partial} is for a different stem range")

    print(
        f"host={os.uname().nodename} device={device} horizon={args.horizon} "
        f"stems={stem_min}..{stem_max} n={stems.size} out={out}",
        flush=True,
    )
    Kx, Ky, invKsq = make_wavenumber_tensors(IMG_SIZE, IMG_SIZE, device)[:3]
    t0 = time.time()
    started = done
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for start in tqdm(range(done, stems.size, args.batch), desc="reference KE"):
            chunk = stems[start : start + args.batch]
            batch = np.stack([load_omega(frame_path(args.data_root, int(s))) for s in chunk])
            omega = torch.from_numpy(batch).to(device)
            energies[start : start + chunk.size] = (
                kinetic_energy_torch(omega, Kx, Ky, invKsq).double().cpu().numpy()
            )
            done = start + int(chunk.size)
            if done == stems.size or done % (args.batch * 128) == 0:
                tmp_partial = partial.with_name(partial.stem + ".tmp.npz")
                np.savez(
                    tmp_partial,
                    energies=energies,
                    stems=stems,
                    done=np.asarray(done, dtype=np.int64),
                )
                os.replace(tmp_partial, partial)
                rate = (done - started) / max(time.time() - t0, 1e-6)
                print(f"checkpoint {done}/{stems.size}  {rate:.1f} frames/s", flush=True)

    mu = float(energies.mean())
    sigma = float(energies.std(ddof=0))
    if not np.isfinite(mu) or not np.isfinite(sigma) or sigma <= 0:
        raise RuntimeError(f"bad reference mu={mu} sigma={sigma}")
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        energies=energies,
        stems=stems,
        mu_E=np.asarray(mu),
        sigma_E=np.asarray(sigma),
        stem_min=np.asarray(stem_min, dtype=np.int64),
        stem_max=np.asarray(stem_max, dtype=np.int64),
    )
    os.replace(tmp, out)
    if partial.exists():
        partial.unlink()
    print(f"wrote {out} n={energies.size} mu={mu:.8g} sigma={sigma:.8g}", flush=True)


if __name__ == "__main__":
    main()
