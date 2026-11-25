#!/usr/bin/env python3
"""Pearson correlation of high-field kinetic energy with each coarse level.

Unstable and stable initial conditions are kept separate. An initial condition
is unstable when the saved screen records a first exit from the ±5σ band.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("/pscratch/sd/d/divyam/hine_runs/ke_level_correlation")
SCREENS = (
    {
        "tag": "k4_l2",
        "L": 2,
        "k": 4,
        "title": "wavenumber 4, L=2",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/plus_L2_m32/ke_long_20_tf32off/kinetic_energy_survival.npz"),
        "res": (32,),
    },
    {
        "tag": "k5_l2",
        "L": 2,
        "k": 5,
        "title": "wavenumber 5, L=2",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off/kinetic_energy_survival.npz"),
        "res": (32,),
    },
    {
        "tag": "k4_l3",
        "L": 3,
        "k": 4,
        "title": "wavenumber 4, L=3",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/paper_1gpu/ke_long_20/kinetic_energy_survival.npz"),
        "res": (32, 8),
    },
    {
        "tag": "k5_l3",
        "L": 3,
        "k": 5,
        "title": "wavenumber 5, L=3",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/k5/l3/ke_long_20/kinetic_energy_survival.npz"),
        "res": (32, 8),
    },
    {
        "tag": "k4_l4",
        "L": 4,
        "k": 4,
        "title": "wavenumber 4, L=4",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/plus_L4_m64_32_8/ke_long_20/kinetic_energy_survival.npz"),
        "res": (64, 32, 8),
    },
    {
        "tag": "k5_l4",
        "L": 4,
        "k": 5,
        "title": "wavenumber 5, L=4",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/k5/l4/ke_long_20/kinetic_energy_survival.npz"),
        "res": (64, 32, 8),
    },
    {
        "tag": "k4_l5",
        "L": 5,
        "k": 4,
        "title": "wavenumber 4, L=5",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/plus_L5_m128_64_32_8/ke_long_20/kinetic_energy_survival.npz"),
        "res": (128, 64, 32, 8),
    },
    {
        "tag": "k5_l5",
        "L": 5,
        "k": 5,
        "title": "wavenumber 5, L=5",
        "screen": Path("/pscratch/sd/d/divyam/hine_runs/k5/l5/ke_long_20/kinetic_energy_survival.npz"),
        "res": (128, 64, 32, 8),
    },
)


def pearson_rows(high: np.ndarray, coarse: np.ndarray) -> np.ndarray:
    """Pearson r of each row. high and coarse are (n, time)."""
    a = high.astype(np.float64, copy=False)
    b = coarse.astype(np.float64, copy=False)
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    num = np.sum(a * b, axis=1)
    den = np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))
    out = np.full(high.shape[0], np.nan, dtype=np.float64)
    ok = den > 0.0
    out[ok] = num[ok] / den[ok]
    return out


def load_screen(spec: dict) -> dict:
    with np.load(spec["screen"]) as z:
        high = np.asarray(z["ar_E"], dtype=np.float64)
        coarse = np.asarray(z["coarse_E"], dtype=np.float64)
        stems = np.asarray(z["ic_stem"], dtype=np.int64)
        first_exit = np.asarray(z["first_exit"], dtype=np.int64)
        names = [str(name) for name in np.asarray(z["level_names"])]
    res = tuple(int(r) for r in spec["res"])
    if high.ndim != 2 or coarse.ndim != 3 or coarse.shape[0] != high.shape[0]:
        raise RuntimeError(f"{spec['tag']} unexpected energy shapes {high.shape} {coarse.shape}")
    if coarse.shape[1] != len(res) or len(names) != len(res):
        raise RuntimeError(f"{spec['tag']} levels {names} res {res} coarse {coarse.shape}")
    unstable = first_exit >= 0
    per_ic = np.column_stack(
        [pearson_rows(high, coarse[:, level, :]) for level in range(coarse.shape[1])]
    )
    return {
        "spec": spec,
        "stems": stems,
        "unstable": unstable,
        "names": names,
        "res": res,
        "per_ic": per_ic,
        "high": high,
        "coarse": coarse,
    }


def mean_correlation(high: np.ndarray, coarse: np.ndarray) -> np.ndarray:
    """Correlation of the group-mean curves. Undefined for fewer than two members."""
    if high.shape[0] < 2:
        return np.full(coarse.shape[1], np.nan, dtype=np.float64)
    mean_high = high.mean(axis=0, keepdims=True)
    return np.array(
        [float(pearson_rows(mean_high, coarse[:, level, :].mean(axis=0, keepdims=True))[0]) for level in range(coarse.shape[1])],
        dtype=np.float64,
    )


def level_labels(record: dict) -> list[str]:
    labels = []
    for name, res in zip(record["names"], record["res"]):
        if name in ("mid", "low"):
            labels.append(f"{name} {res}$^2$")
        else:
            labels.append(f"{res}$^2$")
    return labels


def heatmap(path: Path, record: dict, mask: np.ndarray, group: str) -> None:
    rows = np.where(mask)[0]
    if rows.size == 0:
        return
    values = record["per_ic"][rows]
    stems = record["stems"][rows]
    labels = level_labels(record)
    fig_h = max(3.2, 0.38 * len(stems) + 1.4)
    fig, ax = plt.subplots(figsize=(1.5 * len(labels) + 3.2, fig_h))
    image = ax.imshow(values, vmin=-1.0, vmax=1.0, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticks(np.arange(len(stems)))
    ax.set_yticklabels([str(int(stem)) for stem in stems])
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=8, color="black")
    ax.set_xlabel("coarse grid")
    ax.set_ylabel("initial condition")
    ax.set_title(f"{record['spec']['title']}, {group}, high field vs coarse kinetic energy")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def summary_figure(path: Path, records: list[dict]) -> None:
    columns = [128, 64, 32, 8]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2), sharey=True, layout="constrained")
    for ax, group, mask_name in (
        (axes[0], "stable", False),
        (axes[1], "unstable", True),
    ):
        grid = np.full((len(records), len(columns)), np.nan, dtype=np.float64)
        notes = np.full((len(records), len(columns)), "", dtype=object)
        for i, record in enumerate(records):
            chosen = record["unstable"] if mask_name else ~record["unstable"]
            count = int(chosen.sum())
            if count == 0:
                continue
            if count >= 2:
                values = record["mean_unstable" if mask_name else "mean_stable"]
                note = "mean"
            else:
                values = record["per_ic"][chosen][0]
                note = str(int(record["stems"][chosen][0]))
            for value, res in zip(values, record["res"]):
                grid[i, columns.index(int(res))] = value
                notes[i, columns.index(int(res))] = note
        image = ax.imshow(grid, vmin=-1.0, vmax=1.0, cmap="RdBu_r", aspect="auto")
        ax.set_xticks(np.arange(len(columns)))
        ax.set_xticklabels([f"{res}$^2$" for res in columns])
        ax.set_yticks(np.arange(len(records)))
        ax.set_yticklabels([record["spec"]["title"] for record in records])
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if not np.isfinite(grid[i, j]):
                    continue
                tag = notes[i, j]
                text = f"{grid[i, j]:.2f}" if tag == "mean" else f"{grid[i, j]:.2f}\n{tag}"
                ax.text(j, i, text, ha="center", va="center", fontsize=7, color="black")
        ax.set_title(group)
        ax.set_xlabel("coarse grid")
    fig.colorbar(image, ax=axes, fraction=0.03, pad=0.02, label="Pearson r")
    fig.suptitle("High-field kinetic energy against each coarse level")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plot_dir = OUT / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    records = []
    saved = {}
    for spec in SCREENS:
        record = load_screen(spec)
        record["mean_stable"] = mean_correlation(record["high"][~record["unstable"]], record["coarse"][~record["unstable"]])
        record["mean_unstable"] = mean_correlation(record["high"][record["unstable"]], record["coarse"][record["unstable"]])
        records.append(record)
        tag = spec["tag"]
        saved[f"{tag}_stem"] = record["stems"]
        saved[f"{tag}_unstable"] = record["unstable"]
        saved[f"{tag}_res"] = np.asarray(record["res"], dtype=np.int64)
        saved[f"{tag}_per_ic"] = record["per_ic"]
        saved[f"{tag}_mean_stable"] = record["mean_stable"]
        saved[f"{tag}_mean_unstable"] = record["mean_unstable"]
        saved[f"{tag}_level"] = np.asarray(record["names"])
        heatmap(plot_dir / f"{tag}_stable.png", record, ~record["unstable"], "stable")
        if int(record["unstable"].sum()) > 0:
            heatmap(plot_dir / f"{tag}_unstable.png", record, record["unstable"], "unstable")
        unstable_stems = record["stems"][record["unstable"]]
        print(
            f"{spec['title']}: stable {int((~record['unstable']).sum())}, "
            f"unstable {unstable_stems.tolist() or 'none'}",
            flush=True,
        )
        for label, value in zip(level_labels(record), record["mean_stable"]):
            print(f"  stable mean {label} r={value:.4f}", flush=True)
        if int(record["unstable"].sum()) >= 2:
            for label, value in zip(level_labels(record), record["mean_unstable"]):
                print(f"  unstable mean {label} r={value:.4f}", flush=True)
        elif int(record["unstable"].sum()) == 1:
            for label, value in zip(level_labels(record), record["per_ic"][record["unstable"]][0]):
                print(f"  unstable {int(unstable_stems[0])} {label} r={value:.4f}", flush=True)
    summary_figure(plot_dir / "summary.png", records)
    np.savez_compressed(OUT / "correlation.npz", **saved)
    zip_path = OUT / "ke_level_correlation.zip"
    if zip_path.is_file():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(plot_dir.glob("*.png")):
            zf.write(path, f"plots/{path.name}")
    print(f"wrote {plot_dir}", flush=True)
    print(f"wrote {zip_path}", flush=True)


if __name__ == "__main__":
    main()
