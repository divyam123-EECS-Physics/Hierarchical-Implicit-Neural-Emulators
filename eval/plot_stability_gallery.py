#!/usr/bin/env python3
"""Stability-rate comparison and energy-band gallery from the 20-IC screens.

Does not roll the models again and does not write into ke_long_20.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_EVAL = Path(__file__).resolve().parent
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_l_energy_bands import plot_one

GALLERY = Path("/global/homes/d/divyam/l_scale_rollout/stability_gallery")
STABLE_STEM = 91625
CURVE_STYLE = {
    2: ("C0", "-"),
    3: ("C1", "--"),
    4: ("C2", "-."),
    5: ("C3", ":"),
}

SCREENS = (
    {
        "L": 2,
        "k": 4,
        "title": "wavenumber-4 L=2",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/plus_L2_m32/ke_long_20_tf32off/kinetic_energy_survival.npz"),
        "res": (32,),
    },
    {
        "L": 2,
        "k": 5,
        "title": "wavenumber-5 L=2",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off/kinetic_energy_survival.npz"),
        "res": (32,),
    },
    {
        "L": 3,
        "k": 4,
        "title": "wavenumber-4 L=3",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/paper_1gpu/ke_long_20/kinetic_energy_survival.npz"),
        "res": (32, 8),
    },
    {
        "L": 3,
        "k": 5,
        "title": "wavenumber-5 L=3",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/k5/l3/ke_long_20/kinetic_energy_survival.npz"),
        "res": (32, 8),
    },
    {
        "L": 4,
        "k": 4,
        "title": "wavenumber-4 L=4",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/plus_L4_m64_32_8/ke_long_20/kinetic_energy_survival.npz"),
        "res": (64, 32, 8),
    },
    {
        "L": 4,
        "k": 5,
        "title": "wavenumber-5 L=4",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/k5/l4/ke_long_20/kinetic_energy_survival.npz"),
        "res": (64, 32, 8),
    },
    {
        "L": 5,
        "k": 4,
        "title": "wavenumber-4 L=5",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/plus_L5_m128_64_32_8/ke_long_20/kinetic_energy_survival.npz"),
        "res": (128, 64, 32, 8),
    },
    {
        "L": 5,
        "k": 5,
        "title": "wavenumber-5 L=5",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/k5/l5/ke_long_20/kinetic_energy_survival.npz"),
        "res": (128, 64, 32, 8),
    },
)


def load_screen(path: Path) -> dict:
    screen = np.load(path)
    return {
        "lead": np.asarray(screen["lead"], dtype=np.int64),
        "high": np.asarray(screen["ar_E"], dtype=np.float64),
        "coarse": np.asarray(screen["coarse_E"], dtype=np.float64),
        "stems": np.asarray(screen["ic_stem"], dtype=np.int64),
        "exits": np.asarray(screen["first_exit"], dtype=np.int64),
        "names": [str(item) for item in np.asarray(screen["level_names"])],
        "mu": float(np.asarray(screen["mu_E"])),
        "sigma": float(np.asarray(screen["sigma_E"])),
        "S": np.asarray(screen["S_ar"], dtype=np.float64),
    }


def display_curve(lead: np.ndarray, rate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    change = np.flatnonzero(np.diff(rate)) + 1
    stride = np.arange(0, lead.size, 200)
    index = np.unique(np.concatenate([stride, change, [lead.size - 1]]))
    return lead[index], rate[index]


def plot_stability(loaded: list[tuple[dict, dict]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, constrained_layout=True)
    for spec, data in sorted(loaded, key=lambda item: -item[0]["L"]):
        ax = axes[0] if spec["k"] == 4 else axes[1]
        color, linestyle = CURVE_STYLE[spec["L"]]
        x, y = display_curve(data["lead"], data["S"])
        ax.plot(
            x,
            y,
            color=color,
            ls=linestyle,
            lw=1.8,
            label=f"L={spec['L']} ({float(data['S'][-1]):.2f})",
        )
    for ax, k in zip(axes, (4, 5)):
        ax.set_ylim(0.8, 1.02)
        ax.set_xlabel("lead (autoregressive step)")
        ax.set_title(f"wavenumber {k}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left", fontsize=8)
    axes[0].set_ylabel(r"stability rate $S(n)$")
    out = GALLERY / "stability_rate_k4_k5.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}", flush=True)


def plot_band(spec: dict, data: dict, row: int, out_path: Path) -> None:
    plot_one(
        spec["title"],
        int(data["stems"][row]),
        data["lead"],
        data["high"][row],
        data["coarse"][row],
        data["names"],
        spec["res"],
        data["mu"],
        data["sigma"],
        int(data["exits"][row]),
        out_path,
    )
    print(f"wrote {out_path}", flush=True)


def main() -> None:
    missing = [str(spec["screen"]) for spec in SCREENS if not spec["screen"].is_file()]
    if missing:
        raise SystemExit("missing screens\n" + "\n".join(missing))
    loaded = [(spec, load_screen(spec["screen"])) for spec in SCREENS]
    plot_stability(loaded)
    for spec, data in loaded:
        unstable = np.flatnonzero(data["exits"] >= 0)
        print(
            f"L={spec['L']} k={spec['k']} unstable={data['stems'][unstable].tolist()} "
            f"S_end={float(data['S'][-1]):.2f}",
            flush=True,
        )
        for row in unstable:
            stem = int(data["stems"][row])
            plot_band(
                spec,
                data,
                int(row),
                GALLERY / "unstable" / f"L{spec['L']}_k{spec['k']}_stem_{stem}.png",
            )
        match = np.flatnonzero(data["stems"] == STABLE_STEM)
        if match.size != 1:
            raise SystemExit(f"stem {STABLE_STEM} missing for L={spec['L']} k={spec['k']}")
        row = int(match[0])
        if int(data["exits"][row]) >= 0:
            raise SystemExit(f"stem {STABLE_STEM} left the band for L={spec['L']} k={spec['k']}")
        plot_band(
            spec,
            data,
            row,
            GALLERY / "stable" / f"L{spec['L']}_k{spec['k']}_stem_{STABLE_STEM}.png",
        )


if __name__ == "__main__":
    main()
