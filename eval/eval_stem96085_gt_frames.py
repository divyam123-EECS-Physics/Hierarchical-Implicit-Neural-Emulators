#!/usr/bin/env python3
"""Spectra and traces at nine ground-truth times from the stem-96085 rollout.

The free rollout only chooses the leads. Each Jacobian is the kf=5 L=2 map
at the true frame stem = 96085 + 5 * lead, with the training coarse stagger.
Numbers are written before any figure. Plotting reads only the npz files.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

_REPO = Path(__file__).resolve().parents[1]
_EVAL = Path(__file__).resolve().parent
for _path in (_REPO, _EVAL):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import eval_jacobian_frame_spectrum as frame_eigs
import eval_jacobian_frame_sv as frame_sv
from coarse_lift_budget import step_fn_at, teacher_points
from coarse_lift_ops import LiftedBlocks, inspect_checkpoint_downsampler
from eval_jacobian_manual_mse import load_kept_paths
from eval_l2_stability_task1 import _mat_frame
from eval_trace_compare import (
    SCALAR_KEYS,
    _build_operators,
    _record_stems,
    evaluate_index,
    load_setting_model,
)
from feedback_trace import _evaluate_step, _rademacher
from jacobian_blocks_lib import parse_block_tag
from l2_fd_jvp import assert_l2, load_ema_float64
from spatial_trace_ops import RAW_KEYS, aggregate_probes, identity_ok, spatial_probe

CKPT = "/pscratch/sd/d/divyam/hine_runs/k5/l2/checkpoint-last.pth"
EVAL_DIR = "/pscratch/sd/d/divyam/training_data/paper_nx256_fkx5/eval"
SAVE_DIR = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_gt_frames")
ENERGY = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end/energy.npz")
ZIP_PATH = Path("/global/homes/d/divyam/stem96085_gt_frames_plots.zip")
IC_STEM = 96085
LEADS = (
    30000,
    42000,
    50000,
    52000,
    56126,
    56127,
    56128,
    58000,
    60000,
    62000,
    63000,
    64500,
    65500,
    65814,
    65815,
    65816,
    67000,
    71000,
    75000,
)
K_SPEC = 5
N_PROBES = 32
HORIZONS = (1, 2, 4)
NORM = 10.0
SEED = 0
# Block tags: A=∂u/∂u, B=∂u/∂z, C=∂z/∂u, K=∂z/∂z.
SV_TAGS = (
    ("Z1-U", "sv_zu.npz", r"$B=\partial u/\partial z$"),
    ("U-Z1", "sv_uz.npz", r"$C=\partial z/\partial u$"),
    ("Z1-Z1", "sv_zz.npz", r"$K=\partial z/\partial z$"),
)

# (key, short name, plotted expression). The expression matches the probe average
# written into traces.npz for that key. A,B,C,K are the Jacobian blocks.
CAT_PLOTS = (
    ("tau", "direct trace of $A$", r"$\mathrm{Tr}(A-I)/N$"),
    ("energy", "isolated energy change of $A$", r"$\|Av\|^2/N-1$"),
    ("tau_K", "latent trace of $K$", r"$\mathrm{Tr}(K-I)/M$"),
    ("tau_BC", "frozen loop $BC$", r"$\mathrm{Tr}(BC)/N$"),
    ("tau_loop_next", "consecutive loop $B_{n+1}C_n$", r"$\mathrm{Tr}(B_{n+1}C_n)/N$"),
    (
        "loop_net",
        "loop net effect of $B_{n+1}C_n$",
        r"$\left(2(A_{n+1}A_nv)\cdot(B_{n+1}C_nv)+\|B_{n+1}C_nv\|^2\right)/N$",
    ),
    ("scale_P", "block-average scale of $A$", r"$\mathrm{Tr}(PAP)/M$"),
    ("scale_Q", "fluctuation scale of $A$", r"$\mathrm{Tr}(QAQ)/(N-M)$"),
    ("b_gain", "Frobenius gain of $B$", r"$\|B\|_F^2/M$"),
    ("direct", "two-step direct path $A_{n+1}A_n$", r"$\|A_{n+1}A_nv\|^2/N$"),
    ("loop", "two-step loop path $B_{n+1}C_n$", r"$\|B_{n+1}C_nv\|^2/N$"),
    ("interference", "two-step $A$–$BC$ interference", r"$2(A_{n+1}A_nv)\cdot(B_{n+1}C_nv)/N$"),
    ("dir_tau", "error-direction trace of $A$", r"$e^\top(A-I)e/\|e\|^2$"),
    ("dir_energy", "error-direction energy of $A$", r"$\|Ae\|^2/\|e\|^2-1$"),
)
SP_PLOTS = (
    ("pap_norm", "block-average scale of $A$", r"$\mathrm{tr}(PAP)/M$"),
    ("qaq_norm", "fluctuation scale of $A$", r"$\mathrm{tr}(QAQ)/(N-M)$"),
    ("a_norm", "trace of $A$", r"$\mathrm{tr}(A)/N$"),
    ("k_norm", "trace of $K$", r"$\mathrm{tr}(K)/M$"),
    ("db_norm", "downsampled gain of $B$", r"$\mathrm{tr}(DB)/M$"),
    ("cd_norm", "lifted gain of $C$", r"$\mathrm{tr}(CD^+)/M$"),
    ("fine_p_norm", "fine $BC$ on averages", r"$\mathrm{tr}(PBCP)/M$"),
    ("fine_q_norm", "fine $BC$ on fluctuations", r"$\mathrm{tr}(QBCQ)/(N-M)$"),
    ("lat_p_norm", "latent $CPB$ through averages", r"$\mathrm{tr}(CPB)/M$"),
    ("lat_q_norm", "latent $CQB$ through fluctuations", r"$\mathrm{tr}(CQB)/M$"),
)
FB_PLOTS = (
    ("tau_a", "lift part of $BC$", r"$\tau_a=\mathrm{Tr}(D^+C)/N$"),
    ("tau_b", "revise part of $BC$", r"$\tau_b=\mathrm{Tr}((B-D^+)C)/N$"),
    ("tau_loop", "full loop $BC$", r"$\tau_{\mathrm{loop}}=\mathrm{Tr}(BC)/N$"),
    (
        "delta_loop",
        "energy change from $B_{n+1}C_n$",
        r"$\delta_{\mathrm{loop}}=\left(2(A_{n+1}A_nv)\cdot(B_{n+1}C_nv)+\|B_{n+1}C_nv\|^2\right)/N$",
    ),
    ("rms_lift", "RMS lift of $C e$", r"$\mathrm{RMS}(D^+C\,e)$"),
    ("rms_revise", "RMS revise of $BC e$", r"$\mathrm{RMS}((B-D^+)C\,e)$"),
    ("rms_loop", "RMS of $BC e$", r"$\mathrm{RMS}(BC\,e)$"),
    ("cos_lift_revise", "lift–revise alignment in $BC$", r"$\cos(D^+Ce,\ (B-D^+)Ce)$"),
    ("cos_lift_loop", "lift–loop alignment in $BC$", r"$\cos(D^+Ce,\ BCe)$"),
)


def stem_of(lead: int) -> int:
    return IC_STEM + 5 * int(lead)


def worker_leads(text: str | None) -> tuple[int, ...]:
    """Disjoint subset of the nine rollout leads. None keeps every lead."""
    if text is None:
        return LEADS
    pieces = [piece.strip() for piece in text.split(",") if piece.strip()]
    chosen = tuple(int(piece) for piece in pieces)
    if not chosen or len(chosen) != len(set(chosen)) or any(lead not in LEADS for lead in chosen):
        raise ValueError(f"--leads must be a unique subset of {LEADS}, got {text}")
    return chosen


def _done(path: Path) -> bool:
    if not path.is_file():
        return False
    with np.load(path) as stored:
        return "complete" in stored.files and int(np.asarray(stored["complete"]).reshape(-1)[0]) == 1


def _window(kept, stem: int, count: int):
    stems = [int(item[0]) for item in kept]
    if stem not in stems:
        raise ValueError(f"stem {stem} is not a kept eval frame")
    pos = stems.index(stem)
    if pos + count > len(kept):
        raise ValueError(f"stem {stem} needs {count} kept frames, {len(kept) - pos} remain")
    chosen = kept[pos : pos + count]
    frames, out_stems, times = [], [], []
    for item_stem, path in chosen:
        omega, stamp = _mat_frame(path)
        frames.append(np.asarray(omega))
        out_stems.append(int(item_stem))
        times.append(float(stamp))
    return frames, out_stems, times


def _pad(values: np.ndarray, residual: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values)
    residual = np.asarray(residual, dtype=np.float64)
    if values.size > k:
        values = values[:k]
        residual = residual[:k]
    if values.size < k:
        pad = k - values.size
        if np.iscomplexobj(values):
            values = np.concatenate([values, np.full(pad, np.nan + 0j, dtype=np.complex128)])
        else:
            values = np.concatenate([values, np.full(pad, np.nan, dtype=np.float64)])
        residual = np.concatenate([residual, np.full(pad, np.nan)])
    return values, residual


def _spectrum_k(matvec, n_in: int, lead: int) -> dict:
    attempts = ((0, 0), (48, 1200), (96, 3000))
    last = None
    for attempt, (ncv, maxiter) in enumerate(attempts, start=1):
        try:
            spec = frame_eigs.spectrum(matvec, n_in, K_SPEC, ncv, maxiter, 1e-3, SEED + lead + attempt)
        except frame_eigs.spla.ArpackNoConvergence:
            print(
                f"[eigs] lead {lead} attempt {attempt} returned 0/{K_SPEC}, retrying",
                flush=True,
            )
            continue
        last = spec
        returned = int(np.asarray(spec["k_returned"]))
        if returned >= K_SPEC and bool(np.asarray(spec["converged"])):
            return spec
        print(
            f"[eigs] lead {lead} attempt {attempt} returned {returned}/{K_SPEC}, retrying",
            flush=True,
        )
    if last is None:
        raise RuntimeError(f"lead {lead} returned no eigenvalues after {len(attempts)} attempts")
    return last


def _compute_square_eigs(
    device: torch.device,
    leads: tuple[int, ...],
    tag: str,
    part_suffix: str,
    log_name: str,
) -> None:
    """Top-k eigenvalues of one square Jacobian block (A=U-U or K=Z1-Z1)."""
    family = frame_sv.peek_family(CKPT)
    if family != "plus":
        raise RuntimeError(f"{CKPT} is {family}, expected FutureINNPlus")
    model, ema = frame_sv.load_plus(CKPT, device)
    allowed = ("U",) + tuple(f"Z{i + 1}" for i in range(int(model.num_coarse)))
    if allowed != ("U", "Z1"):
        raise RuntimeError(f"expected one coarse level, got {allowed}")
    dtype = next(ema.parameters()).dtype
    kept = load_kept_paths(EVAL_DIR, 5, "mod")
    part = SAVE_DIR / "parts"
    part.mkdir(parents=True, exist_ok=True)
    block = parse_block_tag(tag, allowed)
    for lead in leads:
        dest = part / f"lead_{lead}_{part_suffix}.npz"
        if _done(dest):
            print(f"[{log_name}] skip lead {lead}", flush=True)
            continue
        stem = stem_of(lead)
        started = time.time()
        frames, _stems = frame_sv.frames_at_stem(kept, stem, int(model.num_coarse))
        levels, forward = frame_sv.prepare_frame(family, model, ema, frames, device, dtype, NORM, allowed)
        matvec, _rmatvec, n_in, n_out = frame_sv.operators(
            ema, levels, allowed, block.inputs, block.outputs, forward
        )
        if n_in != n_out:
            raise RuntimeError(f"{tag} is not square: {n_in} -> {n_out}")
        spec = _spectrum_k(matvec, n_in, lead)
        values, residual = _pad(spec["eigenvalues"], spec["residual"], K_SPEC)
        np.savez_compressed(
            dest,
            complete=np.int64(1),
            lead=np.int64(lead),
            stem=np.int64(stem),
            tag=np.asarray(tag),
            eigenvalues=np.asarray(values, dtype=np.complex128),
            residual=residual,
            converged=np.asarray(spec["converged"]),
            k_returned=np.asarray(spec["k_returned"], dtype=np.int64),
        )
        print(
            f"[{log_name}] lead {lead} stem {stem} |λ|_max={float(np.nanmax(np.abs(values))):.6g} "
            f"seconds={time.time() - started:.1f}",
            flush=True,
        )
    del model, ema
    if device.type == "cuda":
        torch.cuda.empty_cache()


def compute_eigs(device: torch.device, leads: tuple[int, ...]) -> None:
    _compute_square_eigs(device, leads, "U-U", "eigs", "eigs-A")


def compute_eigs_zz(device: torch.device, leads: tuple[int, ...]) -> None:
    """Top-5 eigenvalues of K = ∂z/∂z."""
    _compute_square_eigs(device, leads, "Z1-Z1", "eigs_zz", "eigs-K")


def compute_sv(device: torch.device, leads: tuple[int, ...]) -> None:
    family = frame_sv.peek_family(CKPT)
    model, ema = frame_sv.load_plus(CKPT, device)
    allowed = ("U", "Z1")
    dtype = next(ema.parameters()).dtype
    kept = load_kept_paths(EVAL_DIR, 5, "mod")
    part = SAVE_DIR / "parts"
    part.mkdir(parents=True, exist_ok=True)
    for lead in leads:
        dest = part / f"lead_{lead}_sv.npz"
        if _done(dest):
            print(f"[sv] skip lead {lead}", flush=True)
            continue
        stem = stem_of(lead)
        started = time.time()
        frames, _stems = frame_sv.frames_at_stem(kept, stem, int(model.num_coarse))
        levels, forward = frame_sv.prepare_frame(family, model, ema, frames, device, dtype, NORM, allowed)
        payload = {"complete": np.int64(1), "lead": np.int64(lead), "stem": np.int64(stem)}
        for tag, _name, _label in SV_TAGS:
            block = parse_block_tag(tag, allowed)
            matvec, rmatvec, n_in, n_out = frame_sv.operators(
                ema, levels, allowed, block.inputs, block.outputs, forward
            )
            spec = frame_sv.largest_singular_values(
                matvec, rmatvec, n_out, n_in, K_SPEC, 0, 0, 1e-3, SEED + lead
            )
            values, residual = _pad(spec["singular_values"], spec["residual"], K_SPEC)
            slug = tag.replace("-", "_")
            payload[f"{slug}_values"] = np.asarray(values, dtype=np.float64)
            payload[f"{slug}_residual"] = residual
            payload[f"{slug}_converged"] = np.asarray(bool(spec["converged"]))
            print(
                f"[sv] lead {lead} {tag} largest={float(values[0]):.6g} "
                f"converged={bool(spec['converged'])}",
                flush=True,
            )
        np.savez_compressed(dest, **payload)
        print(f"[sv] lead {lead} seconds={time.time() - started:.1f}", flush=True)
    del model, ema
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _sv_k(matvec, rmatvec, n_out: int, n_in: int, lead: int) -> dict:
    """Top singular values of one block, with the same retry ladder as the eigenvalues."""
    attempts = ((0, 0), (48, 1200), (96, 3000))
    last = None
    for attempt, (ncv, maxiter) in enumerate(attempts, start=1):
        try:
            spec = frame_sv.largest_singular_values(
                matvec, rmatvec, n_out, n_in, K_SPEC, ncv, maxiter, 1e-3, SEED + lead + attempt
            )
        except frame_sv.spla.ArpackNoConvergence:
            print(f"[sv-uu] lead {lead} attempt {attempt} returned 0/{K_SPEC}, retrying", flush=True)
            continue
        returned = int(np.isfinite(np.asarray(spec["singular_values"], dtype=np.float64)).sum())
        last = spec
        if returned >= K_SPEC and bool(spec["converged"]):
            return spec
        print(
            f"[sv-uu] lead {lead} attempt {attempt} returned {returned}/{K_SPEC}, retrying",
            flush=True,
        )
    if last is None:
        raise RuntimeError(f"lead {lead} returned no singular values after {len(attempts)} attempts")
    return last


def compute_sv_uu(device: torch.device, leads: tuple[int, ...]) -> None:
    """Top-5 singular values of the square fine block ∂u/∂u. Separate from its eigenvalues."""
    family = frame_sv.peek_family(CKPT)
    model, ema = frame_sv.load_plus(CKPT, device)
    allowed = ("U", "Z1")
    dtype = next(ema.parameters()).dtype
    kept = load_kept_paths(EVAL_DIR, 5, "mod")
    part = SAVE_DIR / "parts"
    part.mkdir(parents=True, exist_ok=True)
    block = parse_block_tag("U-U", allowed)
    for lead in leads:
        dest = part / f"lead_{lead}_sv_uu.npz"
        if _done(dest):
            print(f"[sv-uu] skip lead {lead}", flush=True)
            continue
        stem = stem_of(lead)
        started = time.time()
        frames, _stems = frame_sv.frames_at_stem(kept, stem, int(model.num_coarse))
        levels, forward = frame_sv.prepare_frame(family, model, ema, frames, device, dtype, NORM, allowed)
        matvec, rmatvec, n_in, n_out = frame_sv.operators(
            ema, levels, allowed, block.inputs, block.outputs, forward
        )
        spec = _sv_k(matvec, rmatvec, n_out, n_in, lead)
        values, residual = _pad(spec["singular_values"], spec["residual"], K_SPEC)
        np.savez_compressed(
            dest,
            complete=np.int64(1),
            lead=np.int64(lead),
            stem=np.int64(stem),
            values=np.asarray(values, dtype=np.float64),
            residual=residual,
            converged=np.asarray(bool(spec["converged"])),
        )
        print(
            f"[sv-uu] lead {lead} stem {stem} largest={float(values[0]):.6g} "
            f"converged={bool(spec['converged'])} seconds={time.time() - started:.1f}",
            flush=True,
        )
    del model, ema
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _category_row(model, ema, frames, stems, device) -> tuple[dict, np.ndarray]:
    operators = _build_operators(ema, model, 2, frames, device, torch.float64, NORM)
    if len(operators) < max(HORIZONS):
        raise RuntimeError(f"built {len(operators)} operators, need {max(HORIZONS)}")
    _record_stems(operators, stems)
    eps_u, eps_z = operators[0].teacher_residual()
    eps_next_u, eps_next_z = operators[1].teacher_residual()
    row = evaluate_index(
        operators,
        0,
        N_PROBES,
        SEED + int(stems[0]),
        list(HORIZONS),
        eps_u,
        eps_z,
        eps_next_u,
        eps_next_z,
        NORM,
    )
    row["eps_u_norm"] = float(np.linalg.norm(eps_u) * NORM)
    row["eps_z_norm"] = float(np.linalg.norm(eps_z) * NORM)
    row["e_norm"] = row["eps_u_norm"]
    row["eta_norm"] = row["eps_z_norm"]
    row["I_norm"] = 0.0
    row["R_value"] = row["e_norm"]
    row["rho_norm"] = row["e_norm"]
    side = int(frames[0].shape[-1])
    return row, (np.asarray(eps_u) * NORM).reshape(side, side)


def _spatial_row(ema, model, frames, stem: int, device) -> dict:
    points = teacher_points(frames, model, device, torch.float64, NORM, 2)
    factor = int(model.ds_factors[0])
    report = inspect_checkpoint_downsampler(model, points[0].u * NORM)
    if not report.ok or int(report.factor) != factor:
        raise RuntimeError(f"downsampler check failed: {report.as_dict()}")
    ops = [LiftedBlocks(step_fn_at(ema, point), point, factor, NORM) for point in points]
    n_fine = int(points[0].u.numel())
    n_coarse = int(points[0].z.numel())
    fine_rng = np.random.default_rng(SEED + int(stem) + 10007)
    latent_rng = np.random.default_rng(SEED + int(stem) + 20011)
    samples = []
    fine_shape = points[0].u.shape[-2:]
    coarse_shape = points[0].z.shape[-2:]
    for probe_index in range(N_PROBES):
        fine = fine_rng.choice(np.asarray([-1.0, 1.0]), size=fine_shape).astype(np.float64)
        latent = latent_rng.choice(np.asarray([-1.0, 1.0]), size=coarse_shape).astype(np.float64)
        samples.append(
            spatial_probe(ops[0], ops[1], fine, latent, check_actions=probe_index == 0)
        )
    summary = aggregate_probes(samples, n_fine, n_coarse)
    summary["identity_ok"] = float(identity_ok(summary))
    summary["N"] = float(n_fine)
    summary["M"] = float(n_coarse)
    return summary


def _feedback_row(ema, model, frames, device, residual_field: np.ndarray) -> dict:
    points = teacher_points(frames, model, device, torch.float64, NORM, 2)
    factor = int(model.ds_factors[0])
    ops = [LiftedBlocks(step_fn_at(ema, point), point, factor, NORM) for point in points]
    fine_rng = np.random.default_rng(SEED + 30013)
    latent_rng = np.random.default_rng(SEED + 40017)
    probes = [_rademacher(points[0].u.shape[-2:], fine_rng) for _ in range(N_PROBES)]
    latent_probes = [_rademacher(points[0].z.shape[-2:], latent_rng) for _ in range(N_PROBES)]
    errors = [residual_field, np.zeros_like(residual_field)]
    row = _evaluate_step(ops, errors, 0, probes, latent_probes, None, frames[0], NORM, device)
    keep = {key: value for key, value in row.items() if not key.endswith("_probes")}
    return keep


def compute_traces(device: torch.device, leads: tuple[int, ...]) -> None:
    spec = {
        "level": 2,
        "checkpoint": CKPT,
        "eval_dir": EVAL_DIR,
        "fkx": 5,
        "label": "L=2 · k_f=5",
    }
    model, ema = load_setting_model(spec, device, torch.float64)
    assert_l2(model)
    kept = load_kept_paths(EVAL_DIR, 5, "mod")
    need = max(HORIZONS) + 2
    part = SAVE_DIR / "parts"
    part.mkdir(parents=True, exist_ok=True)
    for lead in leads:
        dest = part / f"lead_{lead}_traces.npz"
        if _done(dest):
            print(f"[traces] skip lead {lead}", flush=True)
            continue
        stem = stem_of(lead)
        started = time.time()
        frames, stems, _times = _window(kept, stem, need)
        if stems[0] != stem:
            raise RuntimeError(f"window starts at {stems[0]}, expected {stem}")
        category, residual_field = _category_row(model, ema, frames, stems, device)
        spatial = _spatial_row(ema, model, frames, stem, device)
        feedback = _feedback_row(ema, model, frames, device, residual_field)
        payload = {
            "complete": np.int64(1),
            "lead": np.int64(lead),
            "stem": np.int64(stem),
            "spatial_identity_ok": np.float64(spatial["identity_ok"]),
        }
        for key in SCALAR_KEYS:
            value = category.get(key, np.nan)
            if np.ndim(value) != 0:
                continue
            payload[f"cat_{key}"] = np.float64(value)
        payload["cat_memory_frozen"] = np.asarray(category["memory_frozen"], dtype=np.float64)
        payload["cat_memory_varying"] = np.asarray(category["memory_varying"], dtype=np.float64)
        for key, value in spatial.items():
            if np.ndim(value) == 0:
                payload[f"sp_{key}"] = np.float64(value)
        for key, value in feedback.items():
            if np.ndim(value) == 0:
                payload[f"fb_{key}"] = np.float64(value)
        np.savez_compressed(dest, **payload)
        print(
            f"[traces] lead {lead} stem {stem} tau={float(category['tau']):.4e} "
            f"PAP/M={float(spatial['pap_norm']):.4e} tau_a={float(feedback['tau_a']):.4e} "
            f"spatial_ok={bool(spatial['identity_ok'])} seconds={time.time() - started:.1f}",
            flush=True,
        )
    del model, ema
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _load_parts(suffix: str) -> list[dict]:
    rows = []
    for lead in LEADS:
        path = SAVE_DIR / "parts" / f"lead_{lead}_{suffix}.npz"
        if not _done(path):
            raise RuntimeError(f"missing {path}")
        with np.load(path) as stored:
            rows.append({key: stored[key] for key in stored.files})
    return rows


def stack() -> None:
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    leads = np.asarray(LEADS, dtype=np.int64)
    stems = np.asarray([stem_of(lead) for lead in LEADS], dtype=np.int64)
    eigs = _load_parts("eigs")
    np.savez_compressed(
        SAVE_DIR / "eigs_uu.npz",
        leads=leads,
        stems=stems,
        tag=np.asarray("U-U"),
        eigenvalues=np.stack([row["eigenvalues"] for row in eigs]),
        residual=np.stack([row["residual"] for row in eigs]),
        converged=np.asarray([bool(np.asarray(row["converged"]).reshape(-1)[0]) for row in eigs]),
        k_returned=np.asarray([int(np.asarray(row["k_returned"]).reshape(-1)[0]) for row in eigs]),
    )
    if all(_done(SAVE_DIR / "parts" / f"lead_{lead}_eigs_zz.npz") for lead in LEADS):
        eigs_zz = _load_parts("eigs_zz")
        np.savez_compressed(
            SAVE_DIR / "eigs_zz.npz",
            leads=leads,
            stems=stems,
            tag=np.asarray("Z1-Z1"),
            eigenvalues=np.stack([row["eigenvalues"] for row in eigs_zz]),
            residual=np.stack([row["residual"] for row in eigs_zz]),
            converged=np.asarray(
                [bool(np.asarray(row["converged"]).reshape(-1)[0]) for row in eigs_zz]
            ),
            k_returned=np.asarray(
                [int(np.asarray(row["k_returned"]).reshape(-1)[0]) for row in eigs_zz]
            ),
        )
    sv = _load_parts("sv")
    for tag, name, _label in SV_TAGS:
        slug = tag.replace("-", "_")
        np.savez_compressed(
            SAVE_DIR / name,
            leads=leads,
            stems=stems,
            tag=np.asarray(tag),
            singular_values=np.stack([row[f"{slug}_values"] for row in sv]),
            residual=np.stack([row[f"{slug}_residual"] for row in sv]),
            converged=np.asarray([bool(np.asarray(row[f"{slug}_converged"]).reshape(-1)[0]) for row in sv]),
        )
    sv_uu = _load_parts("sv_uu")
    np.savez_compressed(
        SAVE_DIR / "sv_uu.npz",
        leads=leads,
        stems=stems,
        tag=np.asarray("U-U"),
        singular_values=np.stack([row["values"] for row in sv_uu]),
        residual=np.stack([row["residual"] for row in sv_uu]),
        converged=np.asarray([bool(np.asarray(row["converged"]).reshape(-1)[0]) for row in sv_uu]),
    )
    traces = _load_parts("traces")
    scalar_keys = sorted(
        {
            key
            for row in traces
            for key in row
            if key not in {"complete", "lead", "stem", "cat_memory_frozen", "cat_memory_varying"}
            and np.ndim(row[key]) == 0
        }
    )
    payload = {"leads": leads, "stems": stems, "horizons": np.asarray(HORIZONS, dtype=np.int64)}
    for key in scalar_keys:
        payload[key] = np.asarray([float(np.asarray(row[key])) for row in traces], dtype=np.float64)
    payload["cat_memory_frozen"] = np.stack([np.asarray(row["cat_memory_frozen"], dtype=np.float64) for row in traces])
    payload["cat_memory_varying"] = np.stack(
        [np.asarray(row["cat_memory_varying"], dtype=np.float64) for row in traces]
    )
    np.savez_compressed(SAVE_DIR / "traces.npz", **payload)
    meta = {
        "checkpoint": CKPT,
        "eval_dir": EVAL_DIR,
        "ic_stem": IC_STEM,
        "leads": list(LEADS),
        "stems": [stem_of(lead) for lead in LEADS],
        "k": K_SPEC,
        "n_probes": N_PROBES,
        "horizons": list(HORIZONS),
        "norm": NORM,
        "linearization": "ground truth at stem=96085+5*lead; coarse is the training stagger",
        "directional": (
            "dir_* and feedback RMS/cosines use the one-step teacher residual at that "
            "ground-truth state, not the long free rollout of stem 96085"
        ),
        "raw_keys_saved": list(RAW_KEYS),
    }
    (SAVE_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[stack] wrote {SAVE_DIR}", flush=True)


def _marks(ax, lo: float, hi: float) -> None:
    energy = np.load(ENERGY)
    exits = np.asarray(energy["exit_lead"])
    entries = np.asarray(energy["entry_lead"])
    labeled_exit = False
    labeled_entry = False
    for value in exits:
        if lo <= float(value) <= hi:
            ax.axvline(
                float(value),
                color="C3",
                lw=0.45,
                alpha=0.75,
                zorder=0,
                label="band exit" if not labeled_exit else None,
            )
            labeled_exit = True
    for value in entries:
        if lo <= float(value) <= hi:
            ax.axvline(
                float(value),
                color="C2",
                lw=0.45,
                alpha=0.75,
                zorder=0,
                label="band entry" if not labeled_entry else None,
            )
            labeled_entry = True


def _rank_colors(k: int):
    cmap = plt.get_cmap("plasma_r")
    norm = Normalize(vmin=1, vmax=max(k, 1))
    return cmap, norm, [cmap(norm(rank)) for rank in range(1, k + 1)]


def _series(ax, leads, values, ylabel: str, title: str) -> None:
    """One column per lead, equally spaced. Ranks share that x and stack by magnitude.

    Markers are not connected: a line would run through the transition cluster.
    """
    leads = np.asarray(leads, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    k = values.shape[1]
    x = _lead_axis(ax, leads)
    _cmap, norm, colors = _rank_colors(k)
    for rank in range(k):
        ax.scatter(
            x,
            values[:, rank],
            color=colors[rank],
            s=48,
            zorder=3 + (k - rank),
            label=f"rank {rank + 1}",
            edgecolors="0.15",
            linewidths=0.35,
        )
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8, ncol=2)
    if k > 1:
        bar = ax.figure.colorbar(ScalarMappable(norm=norm, cmap=plt.get_cmap("plasma_r")), ax=ax, fraction=0.046, pad=0.04)
        bar.set_label("rank, 1 = hottest")


def _lead_axis(ax, leads) -> np.ndarray:
    """Equal columns for the saved leads; shade the crossing interval; mark first exit / last entry."""
    leads = np.asarray(leads, dtype=np.int64)
    x = np.arange(len(leads), dtype=float)
    inside = (leads >= 56127) & (leads <= 65815)
    if np.any(inside):
        ax.axvspan(
            float(x[inside][0]) - 0.45,
            float(x[inside][-1]) + 0.45,
            color="0.75",
            alpha=0.35,
            zorder=0,
            label="137 band crossings",
        )
    for lead_mark, color, name in ((56127, "C3", "first exit"), (65815, "C2", "last entry")):
        hits = np.flatnonzero(leads == lead_mark)
        if hits.size:
            ax.axvline(float(x[hits[0]]), color=color, lw=1.3, zorder=1, label=name)
    ax.set_xlim(-0.65, len(leads) - 0.35)
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(lead)) for lead in leads], rotation=40, ha="right")
    ax.set_xlabel("rollout lead, equally spaced")
    return x


def _trace_panel(leads, values, name: str, expression: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    x = _lead_axis(ax, leads)
    ax.plot(x, values, color="C0", marker="o", ms=7, lw=1.4, zorder=3)
    ax.set_ylabel(expression)
    ax.set_title(f"{name}: {expression}\nkf=5 L=2 at ground truth")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot() -> None:
    plot_dir = SAVE_DIR / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    eigs = np.load(SAVE_DIR / "eigs_uu.npz")
    leads = np.asarray(eigs["leads"])
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    _series(
        ax,
        leads,
        np.abs(eigs["eigenvalues"]),
        r"$|\lambda|$",
        r"$A=\partial u/\partial u$ eigenvalues, top 5",
    )
    fig.tight_layout()
    fig.savefig(plot_dir / "eigs_uu_magnitude.png", dpi=140)
    plt.close(fig)
    if (SAVE_DIR / "eigs_zz.npz").is_file():
        eigs_zz = np.load(SAVE_DIR / "eigs_zz.npz")
        fig, ax = plt.subplots(figsize=(11.5, 4.6))
        _series(
            ax,
            np.asarray(eigs_zz["leads"]),
            np.abs(eigs_zz["eigenvalues"]),
            r"$|\lambda|$",
            r"$K=\partial z/\partial z$ eigenvalues, top 5",
        )
        fig.tight_layout()
        fig.savefig(plot_dir / "eigs_zz_magnitude.png", dpi=140)
        plt.close(fig)
    for _tag, name, label in SV_TAGS:
        stored = np.load(SAVE_DIR / name)
        fig, ax = plt.subplots(figsize=(11.5, 4.6))
        _series(
            ax,
            np.asarray(stored["leads"]),
            stored["singular_values"],
            "singular value",
            f"{label} singular values, top 5",
        )
        fig.tight_layout()
        fig.savefig(plot_dir / name.replace(".npz", ".png"), dpi=140)
        plt.close(fig)
    stored = np.load(SAVE_DIR / "sv_uu.npz")
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    _series(
        ax,
        np.asarray(stored["leads"]),
        stored["singular_values"],
        "singular value",
        r"$A=\partial u/\partial u$ singular values, top 5",
    )
    fig.tight_layout()
    fig.savefig(plot_dir / "sv_uu.png", dpi=140)
    plt.close(fig)
    traces = np.load(SAVE_DIR / "traces.npz")
    leads = np.asarray(traces["leads"])
    for key, short, expression in CAT_PLOTS:
        name = f"cat_{key}"
        if name not in traces.files:
            continue
        _trace_panel(leads, traces[name], short, expression, plot_dir / f"{name}.png")
    for key, short, expression in SP_PLOTS:
        name = f"sp_{key}"
        if name not in traces.files:
            continue
        _trace_panel(leads, traces[name], short, expression, plot_dir / f"{name}.png")
    for key, short, expression in FB_PLOTS:
        name = f"fb_{key}"
        if name not in traces.files:
            continue
        _trace_panel(leads, traces[name], short, expression, plot_dir / f"{name}.png")
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(plot_dir.glob("*.png")):
            archive.write(path, path.name)
    print(f"[plot] wrote {plot_dir} and {ZIP_PATH}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--part",
        choices=("eigs", "eigs-zz", "sv", "sv-uu", "traces", "stack", "plot", "all"),
        default="all",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--leads",
        default=None,
        help="comma-separated subset of the nine rollout leads; stack and plot always use all nine",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    leads = worker_leads(args.leads)
    print(f"[leads] part={args.part} leads={list(leads)}", flush=True)
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    needs_gpu = args.part in {"eigs", "eigs-zz", "sv", "sv-uu", "traces", "all"}
    device = torch.device("cpu")
    if needs_gpu:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("cuda requested but unavailable")
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.part in {"eigs", "all"}:
        compute_eigs(device, leads)
    if args.part in {"eigs-zz", "all"}:
        compute_eigs_zz(device, leads)
    if args.part in {"sv", "all"}:
        compute_sv(device, leads)
    if args.part in {"sv-uu", "all"}:
        compute_sv_uu(device, leads)
    if args.part in {"traces", "all"}:
        compute_traces(device, leads)
    if args.part in {"stack", "all"}:
        stack()
    if args.part in {"plot", "all"}:
        plot()
    print("STEM96085_GT_FRAMES_DONE", flush=True)


if __name__ == "__main__":
    main()
