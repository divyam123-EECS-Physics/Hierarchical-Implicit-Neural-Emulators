#!/usr/bin/env python3
"""Spatial-pooling traces for one L=2 checkpoint. One GPU, no Arnoldi."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

_REPO = Path(__file__).resolve().parents[1]
_EVAL = Path(__file__).resolve().parent
for entry in (_REPO, _EVAL):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from coarse_lift_budget import step_fn_at, teacher_points
from coarse_lift_ops import TWOSTEP_STEPS, LiftedBlocks, inspect_checkpoint_downsampler
from eval_l2_coarse_lift import check_spacing, load_manifest, load_window, sha256_file
from l2_fd_jvp import assert_l2, load_ema_float64
from spatial_trace_ops import FOURIER_EXCLUSION, RAW_KEYS, aggregate_probes, identity_ok, spatial_probe

TASK1_DIRS = {
    "k5/l2": Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/task1_l2_latent_channels_fkx5"),
    "plus_L2_m32": Path("/pscratch/sd/d/divyam/hine_runs/plus_L2_m32/task1_l2_n20_float64_py2d_dt05"),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="/pscratch/sd/d/divyam/hine_runs/plus_L2_m32/checkpoint-last.pth",
    )
    parser.add_argument(
        "--sample-index",
        default="/pscratch/sd/d/divyam/hine_runs/plus_L2_m32/task1_l2_n20_float64_py2d_dt05/sample_index.json",
    )
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--norm", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--n-probes", type=int, default=32)
    parser.add_argument("--steps", default="")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--forcing", type=int, default=0)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", action="store_false", dest="resume")
    return parser.parse_args(argv)


def _steps(args) -> list[int]:
    if args.smoke:
        return [0, 1]
    text = str(args.steps or "").strip()
    if not text:
        return [int(step) for step in TWOSTEP_STEPS]
    return [int(part) for part in text.split(",") if part.strip()]


def _probes(args) -> int:
    if args.smoke:
        return 2
    if int(args.n_probes) < 1:
        raise ValueError(f"n-probes must be positive, got {args.n_probes}")
    return int(args.n_probes)


def _forcing(args) -> int:
    if int(args.forcing) in (4, 5):
        return int(args.forcing)
    text = str(args.checkpoint).replace("\\", "/")
    return 5 if "k5/l2" in text else 4


def _rademacher(shape, rng) -> np.ndarray:
    return rng.choice(np.asarray([-1.0, 1.0]), size=shape).astype(np.float64)


def _snapshot(save_dir: Path, sample: int, step: int) -> Path:
    return save_dir / f"spatial_s{int(sample):02d}_t{int(step):02d}.npz"


def _done(path: Path) -> bool:
    if not path.is_file():
        return False
    stored = np.load(path)
    return "complete" in stored.files and int(np.asarray(stored["complete"]).reshape(-1)[0]) == 1


SCALAR_KEYS = [
    "sample",
    "step",
    "stem",
    "N",
    "M",
    "factor",
    "action_rel",
    *[f"{key}_{suffix}" for key in RAW_KEYS for suffix in ("raw", "se", "norm", "norm_se")],
    "id_fine_mean",
    "id_fine_se",
    "id_round_fine_mean",
    "id_round_fine_se",
    "id_round_lat_mean",
    "id_round_lat_se",
]


def _row_from_file(path: Path) -> dict:
    stored = np.load(path)
    return {key: float(np.asarray(stored[key]).reshape(-1)[0]) for key in SCALAR_KEYS}


def _task1_dir(checkpoint: str) -> Path | None:
    text = checkpoint.replace("\\", "/")
    for key, path in TASK1_DIRS.items():
        if key in text and (path / "results.npz").is_file() and (path / "metadata.json").is_file():
            return path
    return None


def _audit(checkpoint: str, rows: list[dict]) -> dict:
    """Compare recomputed step-0 means with Task 1. Probes are not the same."""
    note = {
        "fourier_excluded": FOURIER_EXCLUSION,
        "task1": "step 0 only; tr(DB) is compared raw, never tr_DB_over_N",
        "plotted_series": "recomputed so PAP, QAQ, and the round trips share probes",
        "matches": [],
    }
    folder = _task1_dir(checkpoint)
    if folder is None:
        note["task1_dir"] = ""
        return note
    note["task1_dir"] = str(folder)
    meta = json.loads((folder / "metadata.json").read_text())
    stored = np.load(folder / "results.npz")
    stems = [int(window["stems"][0]) for window in meta["windows"]]
    by_stem = {int(row["stem"]): row for row in rows if int(row["step"]) == 0}
    n_coarse = np.asarray(stored["n_coarse"], dtype=np.float64)
    columns = {
        "a": np.asarray(stored["tr_A_mean"], dtype=np.float64),
        "db": np.asarray(stored["tr_DB_mean"], dtype=np.float64),
        "k": np.asarray(stored["tr_K_over_M"], dtype=np.float64) * n_coarse,
    }
    if "tr_C_Dplus_mean" in stored.files:
        columns["cd"] = np.asarray(stored["tr_C_Dplus_mean"], dtype=np.float64)
    for index, stem in enumerate(stems):
        if stem not in by_stem:
            continue
        fresh = by_stem[stem]
        for key, values in columns.items():
            old = float(values[index])
            new = float(fresh[f"{key}_raw"])
            denom = max(abs(old), 1.0)
            note["matches"].append(
                {
                    "stem": stem,
                    "quantity": key,
                    "task1_raw": old,
                    "recomputed_raw": new,
                    "rel": abs(new - old) / denom,
                }
            )
    return note


def run(args) -> int:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda was requested but is not available")
    device = torch.device(args.device)
    steps = _steps(args)
    n_probes = _probes(args)
    forcing = _forcing(args)
    samples = load_manifest(Path(args.sample_index))["samples"]
    for index, entry in enumerate(samples):
        entry["sample"] = int(index)
    if args.smoke:
        samples = samples[:1]
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.sample_index, save_dir / "sample_index.json")
    model, ema = load_ema_float64(args.checkpoint, device)
    assert_l2(model)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    factor = int(model.ds_factors[0])
    checkpoint_sha = sha256_file(Path(args.checkpoint))
    meta = {
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": checkpoint_sha,
        "sample_index": args.sample_index,
        "forcing": forcing,
        "norm": float(args.norm),
        "factor": factor,
        "seed": int(args.seed),
        "n_probes": n_probes,
        "steps": steps,
        "smoke": bool(args.smoke),
        "probe": "unnormalized Rademacher ±1; P and Q are not rescaled",
        "normalization": "primary plots divide raw traces by M, N, or N-M; identity is not subtracted",
        "fourier_excluded": FOURIER_EXCLUSION,
    }
    (save_dir / "spatial_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    collected = []
    last = max(steps)
    for entry in samples:
        frames, times = load_window(entry)
        check_spacing(times, args.dt, f"sample {entry['sample']}")
        if len(frames) < last + 4:
            raise RuntimeError(f"sample {entry['sample']} has {len(frames)} frames, need {last + 4}")
        points = teacher_points(frames, model, device, torch.float64, args.norm, last + 2)
        report = inspect_checkpoint_downsampler(model, points[0].u * float(args.norm))
        if not report.ok or int(report.factor) != factor:
            raise RuntimeError(f"downsampler check failed: {report.as_dict()}")
        n_fine = int(points[0].u.numel())
        n_coarse = int(points[0].z.numel())
        if n_coarse != int(report.latent_res) ** 2 or n_fine - n_coarse <= 0:
            raise RuntimeError(f"unexpected dimensions N={n_fine} M={n_coarse}")
        ops = [LiftedBlocks(step_fn_at(ema, point), point, factor, args.norm) for point in points]
        rebuilt = ops[0].D(ops[0].D_dagger(points[0].z))
        gap = rebuilt.detach() - points[0].z.detach()
        scale = max(float(points[0].z.detach().reshape(-1).double().norm()), 1e-12)
        if float(gap.reshape(-1).double().norm()) / scale > 1e-8:
            raise RuntimeError("D D+ is not the coarse identity, so rank(P) is not M")
        for step in steps:
            path = _snapshot(save_dir, int(entry["sample"]), step)
            stem = int(entry["stems"][step])
            if args.resume and _done(path):
                collected.append(_row_from_file(path))
                print(f"[spatial] skip sample {entry['sample']} step {step}", flush=True)
                continue
            fine_rng = np.random.default_rng(int(args.seed) + stem + 10007 * int(step))
            latent_rng = np.random.default_rng(int(args.seed) + stem + 10007 * int(step) + 20011)
            fine_shape = points[step].u.shape[-2:]
            coarse_shape = points[step].z.shape[-2:]
            samples_out = []
            for probe_index in range(n_probes):
                fine = _rademacher(fine_shape, fine_rng)
                latent = _rademacher(coarse_shape, latent_rng)
                samples_out.append(
                    spatial_probe(
                        ops[step],
                        ops[step + 1],
                        fine,
                        latent,
                        check_actions=probe_index == 0,
                    )
                )
            summary = aggregate_probes(samples_out, n_fine, n_coarse)
            factor_se = 12.706 if n_probes < 8 else 5.0
            if not identity_ok(summary, se_factor=factor_se):
                detail = {
                    name: [float(item[name]) for item in samples_out]
                    for name in ("id_fine", "id_round_fine", "id_round_lat", "bc", "a")
                }
                raise RuntimeError(
                    f"sample {entry['sample']} step {step} failed the paired trace identity: "
                    f"fine {summary['id_fine_mean']:.3g}±{summary['id_fine_se']:.3g}, "
                    f"round {summary['id_round_fine_mean']:.3g}±{summary['id_round_fine_se']:.3g}, "
                    f"latent {summary['id_round_lat_mean']:.3g}±{summary['id_round_lat_se']:.3g}, "
                    f"action {summary['action_rel']:.3g}, probes {detail}"
                )
            row = {
                "sample": float(entry["sample"]),
                "step": float(step),
                "stem": float(stem),
                "N": float(n_fine),
                "M": float(n_coarse),
                "factor": float(factor),
                **summary,
            }
            payload = {key: np.asarray(row[key]) for key in SCALAR_KEYS}
            for key in RAW_KEYS:
                payload[f"{key}_probes"] = np.asarray([item[key] for item in samples_out], dtype=np.float64)
            payload["complete"] = np.int64(1)
            payload["meta_json"] = np.asarray(json.dumps({**meta, "sample": int(entry["sample"]), "step": int(step), "stem": stem}))
            np.savez_compressed(path, **payload)
            collected.append({key: row[key] for key in SCALAR_KEYS})
            print(
                f"[spatial] sample {entry['sample']} step {step} stem {stem} "
                f"PAP/M {row['pap_norm']:.4g} QAQ/(N-M) {row['qaq_norm']:.4g} "
                f"A/N {row['a_norm']:.4g} K/M {row['k_norm']:.4g} "
                f"DB/M {row['db_norm']:.4g} CD+/M {row['cd_norm']:.4g}",
                flush=True,
            )
    packed = {key: np.asarray([row[key] for row in collected], dtype=np.float64) for key in SCALAR_KEYS}
    np.savez_compressed(save_dir / "metrics.npz", **packed)
    audit = _audit(args.checkpoint, collected)
    (save_dir / "task1_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"[spatial] wrote {save_dir / 'metrics.npz'} snapshots={len(collected)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
