#!/usr/bin/env python3
"""Energy-band traces for L=4 and L=5 initial conditions that leave the band.

Reads kinetic_energy_survival.npz from the 20-initial-condition screen. Does
not roll the model again.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = (
    {
        "name": "k4_l4",
        "title": "wavenumber-4 L=4",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/plus_L4_m64_32_8/ke_long_20/kinetic_energy_survival.npz"),
        "res": (64, 32, 8),
    },
    {
        "name": "k4_l5",
        "title": "wavenumber-4 L=5",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/plus_L5_m128_64_32_8/ke_long_20/kinetic_energy_survival.npz"),
        "res": (128, 64, 32, 8),
    },
    {
        "name": "k5_l4",
        "title": "wavenumber-5 L=4",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/k5/l4/ke_long_20/kinetic_energy_survival.npz"),
        "res": (64, 32, 8),
    },
    {
        "name": "k5_l5",
        "title": "wavenumber-5 L=5",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/k5/l5/ke_long_20/kinetic_energy_survival.npz"),
        "res": (128, 64, 32, 8),
    },
)
HOME = Path("/global/homes/d/divyam/l_scale_rollout")
COARSE_COLORS = ("C1", "C2", "C4", "C5")


def plot_one(title: str, stem: int, lead, high, coarse, names, res, mu, sigma, exit_index, out_path: Path) -> None:
    lo, hi = mu - 5.0 * sigma, mu + 5.0 * sigma
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.axhline(mu, color="k", lw=1.2, label=r"$\mu_E$")
    ax.axhline(lo, color="k", ls="--", lw=1.0, label=r"$\mu_E \pm 5\sigma_E$")
    ax.axhline(hi, color="k", ls="--", lw=1.0)
    ax.plot(lead, high, color="C0", lw=0.8, label="high-field $E$")
    for level, name in enumerate(names):
        grid = res[level] if level < len(res) else name
        ax.plot(
            lead,
            coarse[level],
            color=COARSE_COLORS[level % len(COARSE_COLORS)],
            lw=0.8,
            label=f"{grid}$^2$ $E$",
        )
    if int(exit_index) >= 0:
        exit_lead = int(exit_index) + 1
        ax.axvline(exit_lead, color="C3", ls=":", lw=1.2, label=f"first exit {exit_lead}")
    ax.set_xlabel("lead (autoregressive step)")
    ax.set_ylabel("kinetic energy $E$")
    ax.set_title(f"{title} stem {stem}")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    missing = [str(run["screen"]) for run in RUNS if not run["screen"].is_file()]
    if missing:
        raise SystemExit("waiting for\n" + "\n".join(missing))
    for run in RUNS:
        screen = np.load(run["screen"])
        lead = np.asarray(screen["lead"], dtype=np.int64)
        high = np.asarray(screen["ar_E"], dtype=np.float64)
        coarse = np.asarray(screen["coarse_E"], dtype=np.float64)
        stems = np.asarray(screen["ic_stem"], dtype=np.int64)
        exits = np.asarray(screen["first_exit"], dtype=np.int64)
        names = [str(item) for item in np.asarray(screen["level_names"])]
        mu = float(np.asarray(screen["mu_E"]))
        sigma = float(np.asarray(screen["sigma_E"]))
        unstable = np.flatnonzero(exits >= 0)
        print(
            f"{run['name']} windows={stems.size} unstable={stems[unstable].tolist()} "
            f"exit={exits[unstable].tolist()}",
            flush=True,
        )
        home_dir = HOME / run["name"]
        home_dir.mkdir(parents=True, exist_ok=True)
        for row in unstable:
            out = run["screen"].parent / "unstable" / f"stem_{int(stems[row])}" / "energy_band_vs_lead.png"
            plot_one(
                run["title"],
                int(stems[row]),
                lead,
                high[row],
                coarse[row],
                names,
                run["res"],
                mu,
                sigma,
                int(exits[row]),
                out,
            )
            copied = home_dir / f"energy_band_stem_{int(stems[row])}.png"
            shutil.copy2(out, copied)
            print(f"wrote {copied}", flush=True)
        if unstable.size == 0:
            print(f"{run['name']} no high-field exit", flush=True)


if __name__ == "__main__":
    main()
