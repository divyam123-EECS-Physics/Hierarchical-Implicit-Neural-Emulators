#!/usr/bin/env python3
"""Field alignment cosines for the stem-96085 free rollout through lead 77336.

The saved TF32-off dump stops at lead 62336. --mode roll continues that free
state for 15000 steps and writes the missing high and coarse fields. --mode
cosine streams three cosines against ground truth and against the coarse
prediction. --mode plot draws them with the first exit and the last entry.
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
for _path in (_REPO, _EVAL):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from eval.eval_long_horizon_cases import (  # noqa: E402
    frame_path,
    load_l2,
    step_latents,
)
from eval.eval_stem96085_error_cosines import DATA, Frames

IC = 96085
STRIDE = 5
N_SAVED = 62336
N_TAIL = 15000
N_TOTAL = N_SAVED + N_TAIL
DS = 8
IMG = 256
NORM = 10.0
FIRST_EXIT = 56127
LAST_ENTRY = 65815
CKPT = "/pscratch/sd/d/divyam/hine_runs/k5/l2/checkpoint-last.pth"
SAVED = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off/unstable/stem_96085")
OUT = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end")
ZIP_PATH = Path("/global/homes/d/divyam/stem96085_field_cosines.zip")
HIGH_TAIL = OUT / "pred_high_tail.npy"
COARSE_TAIL = OUT / "pred_coarse0_tail.npy"
TAIL_STATE = OUT / "field_tail_state.pt"
COSINE_PATH = OUT / "field_cosines.npz"


def _open_tail(path: Path, shape: tuple[int, ...]) -> np.memmap:
    if path.is_file():
        mm = np.lib.format.open_memmap(path, mode="r+")
        if tuple(mm.shape) != shape:
            raise RuntimeError(f"{path} shape {mm.shape} != {shape}")
        return mm
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)


def _load_tail_done(device: torch.device) -> tuple[int, dict | None]:
    if not TAIL_STATE.is_file():
        return 0, None
    try:
        blob = torch.load(TAIL_STATE, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(TAIL_STATE, map_location=device)
    return int(blob["done"]), blob


def roll(device: torch.device) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    high_mm = _open_tail(HIGH_TAIL, (N_TAIL, 1, IMG, IMG))
    coarse_mm = _open_tail(COARSE_TAIL, (N_TAIL, 1, 32, 32))
    done, blob = _load_tail_done(device)
    if done >= N_TAIL:
        print(f"[roll] already complete {done}/{N_TAIL}", flush=True)
        return
    model, ema = load_l2(CKPT, device)
    del model
    if blob is None or done == 0:
        prefix_h = np.load(SAVED / "pred_high.npy", mmap_mode="r")
        prefix_c = np.load(SAVED / "pred_coarse0.npy", mmap_mode="r")
        high = torch.from_numpy(np.array(prefix_h[-1], dtype=np.float32, copy=True)).to(device)
        coarse = torch.from_numpy(np.array(prefix_c[-1], dtype=np.float32, copy=True)).to(device)
        state = {
            "high": high.view(1, 1, IMG, IMG),
            "coarses": [coarse.view(1, 1, 32, 32)],
            "t": torch.ones(1, device=device, dtype=high.dtype),
        }
        done = 0
        print("[roll] start from saved lead 62336", flush=True)
    else:
        state = {
            "high": blob["high"].to(device),
            "coarses": [c.to(device) for c in blob["coarses"]],
            "t": torch.ones(1, device=device, dtype=blob["high"].dtype),
        }
        print(f"[roll] resume at tail {done}/{N_TAIL}", flush=True)
    t0 = time.time()
    started = done
    while done < N_TAIL:
        emitted = step_latents("l2", ema, state)
        high_mm[done] = state["high"].detach().float().cpu().numpy()[0]
        coarse_mm[done] = emitted[0].detach().float().cpu().numpy()[0]
        done += 1
        if done % 1000 == 0 or done == N_TAIL:
            high_mm.flush()
            coarse_mm.flush()
            tmp = TAIL_STATE.with_suffix(".tmp.pt")
            torch.save(
                {
                    "done": done,
                    "high": state["high"].detach().cpu(),
                    "coarses": [c.detach().cpu() for c in state["coarses"]],
                },
                tmp,
            )
            os.replace(tmp, TAIL_STATE)
        if done == started + 1 or done % 200 == 0 or done == N_TAIL:
            rate = (done - started) / max(time.time() - t0, 1e-6)
            print(f"[roll] lead {N_SAVED + done}/{N_TOTAL} {rate:.2f} step/s", flush=True)
    print("[roll] done", flush=True)


class Forecast:
    """Lead L (1..77336) reads prefix[L-1] or the tail written after lead 62336."""

    def __init__(self) -> None:
        self.high = np.load(SAVED / "pred_high.npy", mmap_mode="r")
        self.coarse = np.load(SAVED / "pred_coarse0.npy", mmap_mode="r")
        self.high_tail = np.load(HIGH_TAIL, mmap_mode="r")
        self.coarse_tail = np.load(COARSE_TAIL, mmap_mode="r")
        if self.high.shape[0] != N_SAVED or self.high_tail.shape[0] != N_TAIL:
            raise RuntimeError(
                f"forecast lengths {self.high.shape[0]} + {self.high_tail.shape[0]} != {N_TOTAL}"
            )

    def pair(self, lead: int) -> tuple[np.ndarray, np.ndarray]:
        if lead < 1 or lead > N_TOTAL:
            raise IndexError(lead)
        if lead <= N_SAVED:
            return self.high[lead - 1, 0], self.coarse[lead - 1, 0]
        index = lead - N_SAVED - 1
        return self.high_tail[index, 0], self.coarse_tail[index, 0]


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    left = np.asarray(a, dtype=np.float64).reshape(-1)
    right = np.asarray(b, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(left))
    nb = float(np.linalg.norm(right))
    if na == 0.0 or nb == 0.0 or not np.isfinite(na) or not np.isfinite(nb):
        return float("nan")
    return float(np.dot(left, right) / (na * nb))


def _pool8(field: np.ndarray) -> np.ndarray:
    image = np.asarray(field, dtype=np.float64).reshape(IMG, IMG)
    return image.reshape(32, DS, 32, DS).mean(axis=(1, 3))


def _load_cosine(path: Path) -> dict[str, np.ndarray]:
    empty = {
        "lead": np.arange(N_TOTAL + 1, dtype=np.int64),
        "cos_high": np.full(N_TOTAL + 1, np.nan, dtype=np.float64),
        "cos_coarse": np.full(N_TOTAL + 1, np.nan, dtype=np.float64),
        "cos_DH_z": np.full(N_TOTAL + 1, np.nan, dtype=np.float64),
        "done": np.int64(0),
    }
    if not path.is_file():
        return empty
    with np.load(path) as stored:
        done = int(np.asarray(stored["done"]).reshape(-1)[0])
        for key in ("cos_high", "cos_coarse", "cos_DH_z"):
            empty[key][: done + 1] = np.asarray(stored[key], dtype=np.float64)[: done + 1]
        empty["done"] = np.int64(done)
    return empty


def _save_cosine(path: Path, payload: dict[str, np.ndarray]) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, path)


def cosine() -> None:
    forecast = Forecast()
    frames = Frames()
    payload = _load_cosine(COSINE_PATH)
    done = int(payload["done"])
    print(f"[cosine] resume at lead {done}", flush=True)
    t0 = time.time()
    started = done
    for lead in range(done + 1, N_TOTAL + 1):
        high_hat, coarse_hat = forecast.pair(lead)
        truth = np.asarray(frames.omega(lead), dtype=np.float64) / NORM
        truth_next = np.asarray(frames.omega(lead + 1), dtype=np.float64) / NORM
        coarse_truth = _pool8(truth_next)
        payload["cos_high"][lead] = _cosine(high_hat, truth)
        payload["cos_coarse"][lead] = _cosine(coarse_hat, coarse_truth)
        payload["cos_DH_z"][lead] = _cosine(_pool8(high_hat), coarse_hat)
        payload["done"] = np.int64(lead)
        if lead == started + 1 or lead % 2000 == 0 or lead == N_TOTAL:
            _save_cosine(COSINE_PATH, payload)
            rate = (lead - started) / max(time.time() - t0, 1e-6)
            print(
                f"[cosine] lead {lead}/{N_TOTAL} {rate:.1f} lead/s "
                f"high={payload['cos_high'][lead]:.4f} "
                f"coarse={payload['cos_coarse'][lead]:.4f} "
                f"Dz={payload['cos_DH_z'][lead]:.4f}",
                flush=True,
            )
    print(f"[cosine] wrote {COSINE_PATH}", flush=True)


def _panel(ax, lead, values, title: str) -> None:
    ax.plot(lead, values, color="C0", lw=0.8)
    ax.axvline(FIRST_EXIT, color="C3", lw=1.1, label="first exit 56127")
    ax.axvline(LAST_ENTRY, color="C2", lw=1.1, label="last entry 65815")
    ax.set_xlim(1, N_TOTAL)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("rollout lead")
    ax.set_ylabel("cosine")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)


def plot() -> None:
    with np.load(COSINE_PATH) as stored:
        if int(np.asarray(stored["done"]).reshape(-1)[0]) < N_TOTAL:
            raise RuntimeError(f"cosine series incomplete: done={int(stored['done'])}")
        lead = np.asarray(stored["lead"])
        series = (
            (np.asarray(stored["cos_high"]), r"$\cos(\hat u, u)$", "cos_high.png"),
            (np.asarray(stored["cos_coarse"]), r"$\cos(\hat z, Du_{L+1})$", "cos_coarse.png"),
            (np.asarray(stored["cos_DH_z"]), r"$\cos(D\hat u, \hat z)$", "cos_DH_z.png"),
        )
    plot_dir = OUT / "field_cosine_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    # Lead 0 is unused.
    show = lead >= 1
    for values, title, name in series:
        fig, ax = plt.subplots(figsize=(11.5, 4.2))
        _panel(ax, lead[show], values[show], title + ", kf=5 L=2 stem 96085")
        fig.tight_layout()
        fig.savefig(plot_dir / name, dpi=140)
        plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 9.2), sharex=True)
    for ax, (values, title, _name) in zip(axes, series):
        _panel(ax, lead[show], values[show], title)
    fig.tight_layout()
    fig.savefig(plot_dir / "overview.png", dpi=140)
    plt.close(fig)
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(plot_dir.glob("*.png")):
            archive.write(path, path.name)
    print(f"[plot] wrote {plot_dir} and {ZIP_PATH}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("roll", "cosine", "plot"), required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.mode == "roll":
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("cuda requested but unavailable")
        roll(torch.device(args.device if torch.cuda.is_available() else "cpu"))
    elif args.mode == "cosine":
        cosine()
    else:
        plot()
    print("STEM96085_FIELD_COSINES_DONE", flush=True)


if __name__ == "__main__":
    main()
