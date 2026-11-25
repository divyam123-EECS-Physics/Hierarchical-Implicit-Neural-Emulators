#!/usr/bin/env python3
"""Figures for the spatial-pooling traces. Reads saved tables only."""

from __future__ import annotations

import csv
import json
import shutil
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_EVAL = Path(__file__).resolve().parent
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from spatial_trace_ops import BASE_PANELS, FEEDBACK_PANELS, FOURIER_EXCLUSION, NINE_PANELS

ROOT = Path("/pscratch/sd/d/divyam/hine_runs/spatial_traces")
OUT = Path("/global/homes/d/divyam/spatial_trace_slides")
ZIP = Path("/global/homes/d/divyam/HINE_L2_kf4_vs_kf5_spatial_trace_comparisons.zip")
MARKERS = {0: "o", 20: "s", 38: "D", 1: "^"}


def _load(path: Path) -> dict:
    stored = np.load(path)
    return {key: np.asarray(stored[key]) for key in stored.files}


def _runs(root: Path) -> list[dict]:
    catalog = (
        ("l2_k4", 4, plt.get_cmap("plasma_r")(0.32)),
        ("l2_k5", 5, plt.get_cmap("cool_r")(0.42)),
    )
    found = []
    for name, forcing, color in catalog:
        path = root / name / "metrics.npz"
        if not path.is_file():
            continue
        meta_path = root / name / "spatial_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        found.append(
            {
                "name": name,
                "forcing": int(meta.get("forcing", forcing)),
                "label": rf"L=2, $k_f={int(meta.get('forcing', forcing))}$",
                "color": color,
                "data": _load(path),
                "meta": meta,
                "dir": root / name,
            }
        )
    return found


def _finite_span(values, errors) -> tuple[float, float] | None:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    errors = np.asarray(errors, dtype=np.float64).reshape(-1)
    if errors.size != values.size:
        errors = np.zeros_like(values)
    errors = np.where(np.isfinite(errors), errors, 0.0)
    mask = np.isfinite(values)
    if not np.any(mask):
        return None
    low = float(np.min(values[mask] - errors[mask]))
    high = float(np.max(values[mask] + errors[mask]))
    return low, high


def _limits(spans: list[tuple[float, float] | None]) -> tuple[float, float]:
    usable = [item for item in spans if item is not None]
    if not usable:
        return -1.0, 1.0
    low = min(item[0] for item in usable)
    high = max(item[1] for item in usable)
    span = high - low or abs(high) or 1.0
    pad = 0.08 * span
    return low - pad, high + pad


def _strip(ax, series: list[dict], ylim: tuple[float, float], show_legend: bool) -> None:
    for position, item in enumerate(series):
        values = np.asarray(item["values"], dtype=np.float64).reshape(-1)
        errors = np.asarray(item["errors"], dtype=np.float64).reshape(-1)
        steps = np.asarray(item["steps"], dtype=np.int64).reshape(-1)
        stems = np.asarray(item["stems"], dtype=np.int64).reshape(-1)
        if errors.size != values.size:
            errors = np.full(values.shape, np.nan)
        finite = []
        for stem, step, value, error in zip(stems, steps, values, errors):
            if not np.isfinite(value):
                continue
            finite.append(value)
            jitter = float(np.random.default_rng(int(stem) + 17 * int(step)).uniform(-0.12, 0.12))
            yerr = float(error) if np.isfinite(error) else None
            ax.errorbar(
                position + jitter,
                value,
                yerr=None if yerr is None else [[yerr], [yerr]],
                fmt=MARKERS.get(int(step), "o"),
                color=item["color"],
                markersize=5.5,
                elinewidth=0.6,
                capsize=1.5,
                zorder=3,
            )
        if finite:
            low, med, high = np.percentile(finite, [25, 50, 75])
            ax.plot([position, position], [low, high], color="black", lw=1.6, zorder=4)
            ax.plot([position - 0.16, position + 0.16], [med, med], color="black", lw=1.6, zorder=5)
        ax.scatter([], [], color=item["color"], marker="o", s=26, label=item["label"])
    ax.set_xlim(-0.6, max(len(series) - 0.4, 0.6))
    ax.set_ylim(*ylim)
    ax.set_xticks(range(len(series)))
    ax.set_xticklabels([item["label"] for item in series], fontsize=8)
    if show_legend and series:
        ax.legend(frameon=False, fontsize=7)
    if ylim[0] <= 0.0 <= ylim[1]:
        ax.axhline(0.0, color="0.45", lw=0.6, ls="--", zorder=1)


def _series(run: dict, key: str) -> dict:
    data = run["data"]
    return {
        "label": run["label"],
        "color": run["color"],
        "values": data[f"{key}_norm"],
        "errors": data[f"{key}_norm_se"],
        "steps": data["step"],
        "stems": data["stem"],
    }


def _zero(ax) -> None:
    ax.axhline(0.0, color="0.2", lw=1.2)
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(-1.0, 1.0)
    ax.set_xticks([])
    ax.text(0.0, 0.15, "exact trace 0", ha="center", va="bottom", fontsize=8)


def _undefined(ax, text: str) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=8, transform=ax.transAxes, wrap=True)


def _nine(path: Path, runs: list[dict], limits: dict[str, tuple[float, float]]) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(11.2, 8.4))
    for panel, ax in zip(NINE_PANELS, axes.ravel()):
        if panel["status"] == "exact_zero":
            _zero(ax)
        elif panel["status"] == "undefined":
            message = "trace undefined: N x M" if panel["block"] == "QB" else "trace undefined: M x N"
            _undefined(ax, message + "\nsee the two-step figure")
        else:
            _strip(ax, [_series(run, panel["key"]) for run in runs], limits[panel["key"]], show_legend=len(runs) > 1)
        title = panel["operator"] or panel["block"]
        ax.set_title(f"{panel['col']}\n{title}", fontsize=8)
    for index, label in enumerate(("block-average output", "within-block output", "latent output")):
        axes[index, 0].set_ylabel(label, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _grid(path: Path, panels: tuple, runs: list[dict], limits: dict[str, tuple[float, float]], columns: int) -> None:
    rows = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.6 * rows), squeeze=False)
    shared = _limits(
        [
            _finite_span(run["data"][f"{panel['key']}_norm"], run["data"][f"{panel['key']}_norm_se"])
            for run in runs
            for panel in panels
            if panel.get("share") == "latent"
        ]
    )
    for panel, ax in zip(panels, axes.ravel()):
        ylim = shared if panel.get("share") == "latent" else limits[panel["key"]]
        _strip(ax, [_series(run, panel["key"]) for run in runs], ylim, show_legend=True)
        title = panel["operator"]
        if panel["block"] in ("B", "C"):
            title = title + "\nnot tr(" + panel["block"] + ")"
        ax.set_title(title, fontsize=9)
    for ax in axes.ravel()[len(panels) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _median(values) -> float:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    return float(np.median(values))


def _findings(path: Path, runs: list[dict]) -> None:
    lines = [
        "# Spatial-pooling traces",
        "",
        "Primary values are normalized and unshifted. PAP uses denominator M, QAQ uses N-M, A uses N, and K uses M.",
        "tr(DB)/M and tr(C D+)/M are coordinate diagnostics. They are not tr(B) or tr(C).",
        "PAQ and QAP are exact zeros. QB and CQ have no ordinary trace.",
        "The normalized panels do not add to tr(A)/N, because the denominators differ. The raw sums are the checked identities.",
        FOURIER_EXCLUSION,
        "",
    ]
    for run in runs:
        data = run["data"]
        lines.append(f"## {run['label']} ({data['step'].size} snapshots)")
        if int(data["step"].size) < 60:
            lines.append(
                f"Finished snapshots only: {int(data['step'].size)} of the requested 60. "
                "The later windows are not in this file."
            )
        lines.append(
            "medians: "
            f"PAP/M {_median(data['pap_norm']):.6g}, "
            f"QAQ/(N-M) {_median(data['qaq_norm']):.6g}, "
            f"DB/M {_median(data['db_norm']):.6g}, "
            f"CD+/M {_median(data['cd_norm']):.6g}, "
            f"K/M {_median(data['k_norm']):.6g}, "
            f"A/N {_median(data['a_norm']):.6g}."
        )
        lines.append(
            "feedback medians: "
            f"P B C P / M {_median(data['fine_p_norm']):.6g}, "
            f"Q B C Q / (N-M) {_median(data['fine_q_norm']):.6g}, "
            f"C P B / M {_median(data['lat_p_norm']):.6g}, "
            f"C Q B / M {_median(data['lat_q_norm']):.6g}."
        )
        lines.append("")
    lines.extend(
        [
            "kf=4 is the more stable rollout and kf=5 is the less stable rollout in the existing evaluations.",
            "These traces measure average return per degree of freedom. A difference here is not, by itself, the reason one rollout stays smaller.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def _csv(path: Path, runs: list[dict]) -> None:
    panels = list(NINE_PANELS) + [panel for panel in BASE_PANELS if panel["block"] in ("A", "B", "C")] + list(FEEDBACK_PANELS)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "forcing",
                "stem",
                "step",
                "block",
                "plotted_operator",
                "status",
                "raw_trace",
                "raw_se",
                "denominator",
                "normalized",
                "normalized_se",
                "factor",
                "N",
                "M",
                "n_probes",
                "seed",
                "checkpoint_sha256",
            ],
        )
        writer.writeheader()
        for run in runs:
            data = run["data"]
            meta = run["meta"]
            count = int(data["step"].size)
            for index in range(count):
                n_fine = float(data["N"][index])
                n_coarse = float(data["M"][index])
                denoms = {"N": n_fine, "M": n_coarse, "NM": n_fine - n_coarse, "": ""}
                for panel in panels:
                    status = panel["status"]
                    if status == "exact_zero":
                        raw = 0.0
                        error = ""
                        norm = 0.0
                        norm_error = ""
                    elif status == "undefined":
                        raw = error = norm = norm_error = ""
                    else:
                        key = panel["key"]
                        raw = float(data[f"{key}_raw"][index])
                        error = float(data[f"{key}_se"][index])
                        norm = float(data[f"{key}_norm"][index])
                        norm_error = float(data[f"{key}_norm_se"][index])
                    writer.writerow(
                        {
                            "forcing": run["forcing"],
                            "stem": int(data["stem"][index]),
                            "step": int(data["step"][index]),
                            "block": panel["block"],
                            "plotted_operator": panel["operator"],
                            "status": status,
                            "raw_trace": raw,
                            "raw_se": error,
                            "denominator": denoms[panel["denom"]],
                            "normalized": norm,
                            "normalized_se": norm_error,
                            "factor": int(data["factor"][index]),
                            "N": int(n_fine),
                            "M": int(n_coarse),
                            "n_probes": meta.get("n_probes", ""),
                            "seed": meta.get("seed", ""),
                            "checkpoint_sha256": meta.get("checkpoint_sha256", ""),
                        }
                    )


def _panel_limits(runs: list[dict], panels) -> dict[str, tuple[float, float]]:
    limits = {}
    for panel in panels:
        key = panel.get("key") or ""
        if not key:
            continue
        limits[key] = _limits(
            [_finite_span(run["data"][f"{key}_norm"], run["data"][f"{key}_norm_se"]) for run in runs]
        )
    return limits


def plot_available(root: Path = ROOT, out: Path = OUT, zip_path: Path = ZIP) -> list[Path]:
    runs = _runs(root)
    if not runs:
        print(f"no metrics under {root}")
        return []
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    nine_limits = _panel_limits(runs, NINE_PANELS)
    base_limits = _panel_limits(runs, BASE_PANELS)
    feed_limits = _panel_limits(runs, FEEDBACK_PANELS)
    written = []
    for run in runs:
        path = out / f"nine_kf{run['forcing']}.png"
        _nine(path, [run], nine_limits)
        written.append(path)
    if len(runs) == 2:
        _nine(out / "nine_compare.png", runs, nine_limits)
        _grid(out / "base_compare.png", BASE_PANELS, runs, base_limits, 2)
        _grid(out / "twostep_compare.png", FEEDBACK_PANELS, runs, feed_limits, 2)
        written.extend([out / "nine_compare.png", out / "base_compare.png", out / "twostep_compare.png"])
    _findings(out / "FINDINGS.md", runs)
    _csv(out / "snapshots.csv", runs)
    (out / "definitions.json").write_text(
        json.dumps(
            {
                "nine": list(NINE_PANELS),
                "base": list(BASE_PANELS),
                "feedback": list(FEEDBACK_PANELS),
                "fourier_excluded": FOURIER_EXCLUSION,
            },
            indent=2,
        )
        + "\n"
    )
    for run in runs:
        for name in ("spatial_meta.json", "task1_audit.json"):
            source = run["dir"] / name
            if source.is_file():
                shutil.copyfile(source, out / f"{run['name']}_{name}")
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(out.rglob("*")):
            if path.is_file():
                handle.write(path, path.relative_to(out.parent))
    print(f"zip {zip_path} files {len(list(out.rglob('*.png')))}")
    return written


if __name__ == "__main__":
    plot_available()
