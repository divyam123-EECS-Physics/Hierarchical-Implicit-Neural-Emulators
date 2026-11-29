#!/usr/bin/env python3
"""Matrix-free kinetic-energy error channels for wavenumber-5 L=2 stem 96085.

The directions are the realized free-rollout errors from Section 5,

    e_n = u_hat_n - u_n
    eta_n = z_hat_{n+1} - D u_{n+1}

not the teacher-forced injections, and not the Section 7 off-graph error.
Two autograd JVPs per sampled input lead supply A e, C e, B eta and K eta.
Physical kinetic energy uses EnergyMetric on the vorticity, after one
multiplication by NORM. Sample spacing is a set of one-step Jacobians.

Plot mode reads the saved scalars and does not load the checkpoint.

GPU campaigns, from this directory:

    python eval/eval_stem96085_energy_errors.py --mode all --smoke-test --device cuda

    python eval/eval_stem96085_energy_errors.py --mode all --device cuda \\
        --jacobian-dtype float64 \\
        --leads 50000,56126,56127,56128,60000,65814,65815,65816,67000 \\
        --output-dir /pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end/energy_error_channels/nine

    python eval/eval_stem96085_energy_errors.py --mode compute --device cuda \\
        --lead-start 0 --lead-end 77335 --sample-every 100 --checkpoint-every 20 --resume \\
        --output-dir /pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end/energy_error_channels/every100

    python eval/eval_stem96085_energy_errors.py --mode compute --device cuda \\
        --lead-start 54126 --lead-end 66999 --sample-every 10 --checkpoint-every 50 --resume \\
        --output-dir /pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end/energy_error_channels/recovery

    python eval/eval_stem96085_energy_errors.py --mode compute --device cuda \\
        --lead-start 56120 --lead-end 56140 --sample-every 1 \\
        --output-dir /pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end/energy_error_channels/dense_exit

    python eval/eval_stem96085_energy_errors.py --mode plot \\
        --output-dir /pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end/energy_error_channels/every100
"""

from __future__ import annotations

import argparse
import csv
import json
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

from energy_metric import EnergyMetric
from l2_fd_jvp import L2Point, apply_D, jvp_both_u, jvp_both_z, lock_precision, make_point, model_step

STEM = 96085
STRIDE = 5
DS = 8
IMG = 256
COARSE = 32
NORM = 10.0
N_SAVED = 62336
N_TOTAL = 77336
MAX_INPUT = N_TOTAL - 1
ZOOM_LO = 54127
ZOOM_HI = 67000
FIRST_EXIT = 56127
LAST_ENTRY = 65815
SIGN_TOL = 1e-8
NINE_LEADS = (50000, 56126, 56127, 56128, 60000, 65814, 65815, 65816, 67000)
SMOKE_LEADS = (56126, 56127, 60000)

DATA = Path("/global/homes/d/divyam/TACSLAB/k5_data")
CKPT = "/pscratch/sd/d/divyam/hine_runs/k5/l2/checkpoint-last.pth"
SAVED = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off/unstable/stem_96085")
ENERGY = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end/energy.npz")
GT_ENERGY = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end/gt_energy.npz")
DEFAULT_OUT = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end/energy_error_channels")

INT_KEYS = ("input_lead", "arrival_lead", "input_stem", "arrival_stem")
FLOAT_KEYS = (
    "T_A",
    "T_B",
    "T_C",
    "T_K",
    "delta_E_u",
    "delta_E_z",
    "delta_E_u_input",
    "delta_E_z_input",
    "T_eps_u",
    "T_eps_z",
    "T_residual_u",
    "T_residual_z",
    "D_A",
    "D_K",
    "R_A",
    "R_B",
    "R_C",
    "R_K",
    "E_high",
    "E_high_gt",
    "E_coarse",
    "E_coarse_gt",
    "linearized_budget_u",
    "linearized_budget_z",
    "complete_budget_u",
    "complete_budget_z",
    "closure_u",
    "closure_z",
    "increment_closure_u",
    "increment_closure_z",
    "delta_squared_energy_error_u",
    "delta_squared_energy_error_z",
)
SPEC_KEYS = (
    "lead_start",
    "lead_end",
    "sample_every",
    "explicit_leads",
    "include_events",
    "jacobian_dtype",
    "checkpoint",
    "sign_tol",
    "norm",
    "resolved_leads",
)

DEFINITIONS = {
    "e_n": "e_n = u_hat_n - u_n",
    "eta_n": "eta_n = z_hat_{n+1} - D u_{n+1}. This is the Section 5 latent error, not the Section 7 off-graph error nu.",
    "linearization_point": "Teacher-forced (u_n, D u_{n+1}) from make_point. The JVP directions are the free-rollout errors (e_n, eta_n), not the teacher-forced injections.",
    "blocks": "A = dg/du, B = dg/dz, C = dh/du, K = dh/dz. jvp_both_u returns (A e, C e). jvp_both_z returns (B eta, K eta).",
    "injections": "eps_u = g(u_n, D u_{n+1}) - u_{n+1}, eps_z = h(u_n, D u_{n+1}) - D u_{n+2}.",
    "residuals": "r_u = e_{n+1} - A e_n - B eta_n - eps_u, r_z = eta_{n+1} - C e_n - K eta_n - eps_z.",
    "midpoint": "m_u = (u_hat + u) / 2 and m_z = (z_hat + D u) / 2 at the arrival state. Delta E = <m, G e> exactly for this kinetic-energy inner product.",
    "T_A": "T_A(n) = <m_{n+1}^u, G_H A_n e_n>, plotted at arrival lead n+1.",
    "T_B": "T_B(n) = <m_{n+1}^u, G_H B_n eta_n>, plotted at arrival lead n+1.",
    "T_C": "T_C(n) = <m_{n+1}^z, G_L C_n e_n>, plotted at arrival lead n+1.",
    "T_K": "T_K(n) = <m_{n+1}^z, G_L K_n eta_n>, plotted at arrival lead n+1.",
    "delta_E_u": "delta_E_u is E_H(u_hat_{n+1}) - E_H(u_{n+1}). delta_E_u_input is the same difference at input lead n.",
    "delta_E_z": "delta_E_z is E_L(z_hat_{n+2}) - E_L(D u_{n+2}). delta_E_z_input is E_L(z_hat_{n+1}) - E_L(D u_{n+1}).",
    "budgets": "linearized_budget_u = T_A + T_B + T_eps_u. complete_budget_u adds T_residual_u. closure_u = delta_E_u - complete_budget_u.",
    "closure_meaning": "closure near zero is bookkeeping. A large residual with a closed complete budget means the linear map missed the step.",
    "restoration": "D_A = T_A - delta_E_u_input, D_K = T_K - delta_E_z_input. R_A = -sign(delta_E_u_input) D_A, and likewise R_B, R_C, R_K. Positive R opposes the current signed energy error. It is not a proof of contraction.",
    "sign_tol": "If the absolute input energy error is below sign_tol, the sign is undefined and R_A, R_B or R_C, R_K are NaN. numpy.sign(0) is not used.",
    "normalization": "Stored fields and network outputs are vorticity / NORM. NORM multiplies model-space fields and JVP outputs once, before the physical inner product. Kinetic energy is not half the squared vorticity.",
    "sample_every": "A sample interval selects input leads for a one-step Jacobian. It does not build a multi-step Jacobian.",
    "indexing": "pred_high[n-1] is u_hat_n and pred_coarse[n-1] is z_hat_{n+1} for n >= 1. Lead 0 is the rollout initial condition.",
}


_WAVE_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def restoring_score(delta: float, term: float, tol: float) -> float:
    """-sign(delta) * term. NaN when the current energy error is negligible."""
    delta_f = float(delta)
    term_f = float(term)
    if not np.isfinite(delta_f) or not np.isfinite(term_f) or abs(delta_f) < float(tol):
        return float("nan")
    sign = 1.0 if delta_f > 0.0 else -1.0
    return float(-sign * term_f)


def select_input_leads(
    start: int,
    end: int,
    every: int | None,
    explicit: list[int] | tuple[int, ...],
    events: list[int] | tuple[int, ...] | np.ndarray,
    include_events: bool,
    max_input: int = MAX_INPUT,
) -> np.ndarray:
    """Input leads for one-step JVPs. Events contribute n and n-1 inside the window."""
    start_i = int(start)
    end_i = int(end)
    cap = int(max_input)
    if start_i > end_i:
        raise ValueError(f"lead-start {start_i} is after lead-end {end_i}")
    chosen: set[int] = set()
    if explicit:
        for lead in explicit:
            n = int(lead)
            if n < 0 or n > cap:
                raise ValueError(f"input lead {n} is outside 0..{cap}")
            chosen.add(n)
    if every is not None:
        step = int(every)
        if step < 1:
            raise ValueError(f"sample-every must be positive, got {step}")
        if start_i < 0 or end_i > cap:
            raise ValueError(f"grid {start_i}..{end_i} is outside 0..{cap}")
        chosen.update(range(start_i, end_i + 1, step))
    if not chosen:
        raise ValueError("no input leads: pass --leads or --sample-every")
    if include_events:
        lo = start_i if every is not None or not explicit else min(chosen)
        hi = end_i if every is not None or not explicit else max(chosen)
        if every is None and explicit:
            lo = min(chosen)
            hi = max(chosen)
        for event in np.asarray(events, dtype=np.int64).tolist():
            for n in (int(event), int(event) - 1):
                if 0 <= n <= cap and lo <= n <= hi:
                    chosen.add(n)
    return np.asarray(sorted(chosen), dtype=np.int64)


def connect_lines(input_leads: np.ndarray) -> bool:
    """A line is drawn only when every consecutive input lead was sampled."""
    leads = np.asarray(input_leads, dtype=np.int64)
    if leads.size <= 1:
        return True
    return bool(np.all(np.diff(np.sort(leads)) == 1))


def saved_model_field(array: np.ndarray, lead: int) -> np.ndarray:
    """pred_*[lead - 1] is the free field whose high component is at `lead`."""
    n = int(lead)
    if n < 1:
        raise ValueError("lead 0 is the initial condition and is not a saved row")
    index = n - 1
    if index < 0 or index >= int(array.shape[0]):
        raise IndexError(f"lead {n} is outside the saved array of length {array.shape[0]}")
    return array[index]


def pool_mean(field: np.ndarray, ds: int) -> np.ndarray:
    src = np.asarray(field, dtype=np.float64)
    if src.ndim != 2:
        raise ValueError(f"pool_mean expects a 2d field, got {src.shape}")
    factor = int(ds)
    height, width = src.shape
    if height % factor or width % factor:
        raise ValueError(f"shape {src.shape} is not divisible by {factor}")
    reduced = src.reshape(height // factor, factor, width // factor, factor).mean(axis=(1, 3))
    return np.asarray(reduced, dtype=np.float64)


def _np2d(array: np.ndarray) -> np.ndarray:
    src = np.asarray(array, dtype=np.float64)
    if src.ndim == 3 and src.shape[0] == 1:
        src = src[0]
    if src.ndim != 2:
        raise ValueError(f"expected HxW, got {src.shape}")
    return src


def free_errors_from_saved(
    pred_high_n: np.ndarray,
    pred_coarse_n: np.ndarray,
    omega_n: np.ndarray,
    omega_next: np.ndarray,
    norm: float,
    ds: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Model-space (e_n, eta_n). eta_n is scored against frame n+1, not frame n."""
    scale = float(norm)
    fine = _np2d(pred_high_n)
    coarse = _np2d(pred_coarse_n)
    e_n = fine - _np2d(omega_n) / scale
    eta_n = coarse - pool_mean(_np2d(omega_next) / scale, ds)
    return e_n, eta_n


def _waves(metric: EnergyMetric, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (metric.nx, metric.ny, metric.lx, metric.ly, str(ref.device), str(ref.dtype))
    hit = _WAVE_CACHE.get(key)
    if hit is None:
        hit = (
            metric._inv_t.to(device=ref.device, dtype=ref.dtype),
            metric._kx_t.to(device=ref.device, dtype=ref.dtype),
            metric._ky_t.to(device=ref.device, dtype=ref.dtype),
        )
        _WAVE_CACHE[key] = hit
    return hit


def field2d(value: torch.Tensor | np.ndarray) -> torch.Tensor:
    tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
    if tensor.ndim == 4:
        if int(tensor.shape[0]) != 1 or int(tensor.shape[1]) != 1:
            raise ValueError(f"expected a single field, got {tuple(tensor.shape)}")
        tensor = tensor[0, 0]
    elif tensor.ndim == 3:
        if int(tensor.shape[0]) != 1:
            raise ValueError(f"expected a single field, got {tuple(tensor.shape)}")
        tensor = tensor[0]
    if tensor.ndim != 2:
        raise ValueError(f"expected HxW, got {tuple(tensor.shape)}")
    return tensor


def velocities_torch(metric: EnergyMetric, omega: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Physical vorticity to velocity. Leading dimensions are a batch."""
    height, width = int(omega.shape[-2]), int(omega.shape[-1])
    if (height, width) != (metric.ny, metric.nx):
        raise ValueError(f"field {(height, width)} does not match metric {(metric.ny, metric.nx)}")
    inv, kx, ky = _waves(metric, omega)
    hat = torch.fft.rfft2(omega)
    psi = hat * inv
    velocity_u = torch.fft.irfft2(1j * ky * psi, s=(height, width))
    velocity_v = torch.fft.irfft2(-1j * kx * psi, s=(height, width))
    return velocity_u, velocity_v


def inner_G_torch(metric: EnergyMetric, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """<left, G right> with the kinetic_energy_torch velocity convention.

    left and right are physical vorticity. A leading batch on `right` is kept.
    """
    left_s = left if left.ndim >= 2 else field2d(left)
    right_s = right if right.ndim >= 2 else field2d(right)
    if left_s.ndim > 2 and int(np.prod(left_s.shape[:-2])) == 1:
        left_s = left_s.reshape(left_s.shape[-2:])
    if right_s.ndim > 3:
        right_s = right_s.reshape(-1, right_s.shape[-2], right_s.shape[-1])
    velocity_ul, velocity_vl = velocities_torch(metric, left_s)
    velocity_ur, velocity_vr = velocities_torch(metric, right_s)
    return (velocity_ul * velocity_ur + velocity_vl * velocity_vr).mean(dim=(-2, -1))


def energy_torch(metric: EnergyMetric, field: torch.Tensor) -> torch.Tensor:
    return 0.5 * inner_G_torch(metric, field, field)


def _scalar_inner(metric: EnergyMetric, left: torch.Tensor, right: torch.Tensor) -> float:
    value = inner_G_torch(metric, field2d(left), field2d(right))
    return float(value.reshape(-1)[0].detach())


def _energy_scalar(metric: EnergyMetric, field: torch.Tensor) -> float:
    value = energy_torch(metric, field2d(field))
    return float(value.reshape(-1)[0].detach())


def channel_quantities(
    step_fn,
    point: L2Point,
    e_n: torch.Tensor,
    eta_n: torch.Tensor,
    e_next: torch.Tensor,
    eta_next: torch.Tensor,
    metric_h: EnergyMetric,
    metric_l: EnergyMetric,
    norm: float,
    sign_tol: float = SIGN_TOL,
) -> dict[str, float]:
    """One-step signed energy channels at the teacher-forced point.

    Errors are model-space. NORM is applied once before the physical inner product.
    The Jacobian calls are not wrapped in inference mode.
    """
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Jacobian JVPs cannot run under torch.inference_mode")
    scale = float(norm)
    direction_u = e_n.detach().to(device=point.u.device, dtype=point.u.dtype)
    direction_z = eta_n.detach().to(device=point.z.device, dtype=point.z.dtype)
    arrival_u = e_next.detach().to(device=point.u.device, dtype=point.u.dtype)
    arrival_z = eta_next.detach().to(device=point.z.device, dtype=point.z.dtype)
    if tuple(direction_u.shape) != tuple(point.u.shape):
        raise ValueError(f"e_n shape {tuple(direction_u.shape)} != {tuple(point.u.shape)}")
    if tuple(direction_z.shape) != tuple(point.z.shape):
        raise ValueError(f"eta_n shape {tuple(direction_z.shape)} != {tuple(point.z.shape)}")

    action_u, action_c = jvp_both_u(step_fn, point, direction_u, 0.0)
    action_b, action_k = jvp_both_z(step_fn, point, direction_z, 0.0)
    action_u = action_u.detach()
    action_c = action_c.detach()
    action_b = action_b.detach()
    action_k = action_k.detach()
    with torch.no_grad():
        pred_u, pred_z = step_fn(point.u, point.z)
        eps_u = (pred_u - point.u_next).detach()
        eps_z = (pred_z - point.z_next).detach()
    residual_u = (arrival_u - action_u - action_b - eps_u).detach()
    residual_z = (arrival_z - action_c - action_k - eps_z).detach()

    fine_mid = (point.u_next.detach() + 0.5 * arrival_u) * scale
    coarse_mid = (point.z_next.detach() + 0.5 * arrival_z) * scale
    fine_terms = torch.stack(
        [field2d(action_u * scale), field2d(action_b * scale), field2d(eps_u * scale), field2d(residual_u * scale)],
        dim=0,
    )
    coarse_terms = torch.stack(
        [field2d(action_c * scale), field2d(action_k * scale), field2d(eps_z * scale), field2d(residual_z * scale)],
        dim=0,
    )
    fine_scores = inner_G_torch(metric_h, field2d(fine_mid), fine_terms).detach().reshape(-1)
    coarse_scores = inner_G_torch(metric_l, field2d(coarse_mid), coarse_terms).detach().reshape(-1)
    t_a, t_b, t_eps_u, t_res_u = (float(v) for v in fine_scores.cpu())
    t_c, t_k, t_eps_z, t_res_z = (float(v) for v in coarse_scores.cpu())

    u_hat_arrival = (point.u_next.detach() + arrival_u) * scale
    u_arrival = point.u_next.detach() * scale
    u_hat_input = (point.u.detach() + direction_u) * scale
    u_input = point.u.detach() * scale
    z_hat_arrival = (point.z_next.detach() + arrival_z) * scale
    z_arrival = point.z_next.detach() * scale
    z_hat_input = (point.z.detach() + direction_z) * scale
    z_input = point.z.detach() * scale
    e_high = _energy_scalar(metric_h, u_hat_arrival)
    e_high_gt = _energy_scalar(metric_h, u_arrival)
    e_coarse = _energy_scalar(metric_l, z_hat_arrival)
    e_coarse_gt = _energy_scalar(metric_l, z_arrival)
    delta_u = e_high - e_high_gt
    delta_z = e_coarse - e_coarse_gt
    delta_u_input = _energy_scalar(metric_h, u_hat_input) - _energy_scalar(metric_h, u_input)
    delta_z_input = _energy_scalar(metric_l, z_hat_input) - _energy_scalar(metric_l, z_input)

    d_a = t_a - delta_u_input
    d_k = t_k - delta_z_input
    linearized_u = t_a + t_b + t_eps_u
    linearized_z = t_c + t_k + t_eps_z
    complete_u = linearized_u + t_res_u
    complete_z = linearized_z + t_res_z
    increment_u = d_a + t_b + t_eps_u + t_res_u
    increment_z = d_k + t_c + t_eps_z + t_res_z
    del action_u, action_c, action_b, action_k, pred_u, pred_z, eps_u, eps_z, residual_u, residual_z
    del fine_terms, coarse_terms, fine_scores, coarse_scores
    return {
        "T_A": t_a,
        "T_B": t_b,
        "T_C": t_c,
        "T_K": t_k,
        "delta_E_u": delta_u,
        "delta_E_z": delta_z,
        "delta_E_u_input": delta_u_input,
        "delta_E_z_input": delta_z_input,
        "T_eps_u": t_eps_u,
        "T_eps_z": t_eps_z,
        "T_residual_u": t_res_u,
        "T_residual_z": t_res_z,
        "D_A": d_a,
        "D_K": d_k,
        "R_A": restoring_score(delta_u_input, d_a, sign_tol),
        "R_B": restoring_score(delta_u_input, t_b, sign_tol),
        "R_C": restoring_score(delta_z_input, t_c, sign_tol),
        "R_K": restoring_score(delta_z_input, d_k, sign_tol),
        "E_high": e_high,
        "E_high_gt": e_high_gt,
        "E_coarse": e_coarse,
        "E_coarse_gt": e_coarse_gt,
        "linearized_budget_u": linearized_u,
        "linearized_budget_z": linearized_z,
        "complete_budget_u": complete_u,
        "complete_budget_z": complete_z,
        "closure_u": delta_u - complete_u,
        "closure_z": delta_z - complete_z,
        "increment_closure_u": (delta_u - delta_u_input) - increment_u,
        "increment_closure_z": (delta_z - delta_z_input) - increment_z,
        "delta_squared_energy_error_u": delta_u * delta_u - delta_u_input * delta_u_input,
        "delta_squared_energy_error_z": delta_z * delta_z - delta_z_input * delta_z_input,
    }


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def spec_payload(
    lead_start: int,
    lead_end: int,
    sample_every: int | None,
    explicit: list[int],
    include_events: bool,
    jacobian_dtype: str,
    checkpoint: str,
    sign_tol: float,
    norm: float,
    resolved: np.ndarray,
) -> dict:
    return {
        "lead_start": int(lead_start),
        "lead_end": int(lead_end),
        "sample_every": None if sample_every is None else int(sample_every),
        "explicit_leads": [int(v) for v in explicit],
        "include_events": bool(include_events),
        "jacobian_dtype": str(jacobian_dtype),
        "checkpoint": str(checkpoint),
        "sign_tol": float(sign_tol),
        "norm": float(norm),
        "resolved_leads": [int(v) for v in np.asarray(resolved, dtype=np.int64).tolist()],
    }


def assert_same_spec(saved: dict, new: dict) -> None:
    for key in SPEC_KEYS:
        left = saved.get(key)
        right = new.get(key)
        if key in ("sign_tol", "norm"):
            if abs(float(left) - float(right)) > 1e-12:
                raise RuntimeError(f"checkpoint {key} is {left}, this run uses {right}")
            continue
        if left != right:
            raise RuntimeError(f"checkpoint {key} does not match this run")


def rows_from_arrays(blob: np.lib.npyio.NpzFile | dict) -> list[dict]:
    leads = np.asarray(blob["input_lead"], dtype=np.int64)
    rows = []
    for index in range(int(leads.shape[0])):
        row = {key: int(np.asarray(blob[key])[index]) for key in INT_KEYS}
        row.update({key: float(np.asarray(blob[key])[index]) for key in FLOAT_KEYS})
        rows.append(row)
    return rows


def append_row(rows: list[dict], row: dict) -> list[dict]:
    """Keep an existing lead as it was saved. Do not replace or duplicate it."""
    lead = int(row["input_lead"])
    if any(int(item["input_lead"]) == lead for item in rows):
        return rows
    merged = list(rows)
    merged.append({key: row[key] for key in INT_KEYS + FLOAT_KEYS})
    merged.sort(key=lambda item: int(item["input_lead"]))
    return merged


def arrays_from_rows(rows: list[dict], band: dict, spec: dict, completed: bool) -> dict[str, np.ndarray]:
    payload: dict[str, np.ndarray] = {}
    for key in INT_KEYS:
        payload[key] = np.asarray([int(row[key]) for row in rows], dtype=np.int64)
    for key in FLOAT_KEYS:
        payload[key] = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
    payload["exit_lead"] = np.asarray(band["exit_lead"], dtype=np.int64)
    payload["entry_lead"] = np.asarray(band["entry_lead"], dtype=np.int64)
    payload["mu_E"] = np.asarray(float(band["mu_E"]), dtype=np.float64)
    payload["sigma_E"] = np.asarray(float(band["sigma_E"]), dtype=np.float64)
    payload["sign_tol"] = np.asarray(float(spec["sign_tol"]), dtype=np.float64)
    every = spec["sample_every"]
    payload["sample_every"] = np.asarray(-1 if every is None else int(every), dtype=np.int64)
    payload["completed"] = np.asarray(int(bool(completed)), dtype=np.int64)
    return payload


def atomic_npz(path: Path, payload: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, path)


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def atomic_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.csv")
    fields = list(INT_KEYS + FLOAT_KEYS)
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fields})
    os.replace(tmp, path)


def channel_path(directory: Path) -> Path:
    return directory / "energy_error_channels.npz"


def metadata_path(directory: Path) -> Path:
    return directory / "metadata.json"


def load_channel_state(directory: Path) -> tuple[dict | None, list[dict], bool]:
    path = channel_path(directory)
    meta_file = metadata_path(directory)
    if not path.is_file() or not meta_file.is_file():
        return None, [], False
    spec = json.loads(meta_file.read_text())["spec"]
    with np.load(path) as blob:
        rows = rows_from_arrays(blob)
        completed = bool(int(np.asarray(blob["completed"])))
    return spec, rows, completed


def done_prefix(resolved: np.ndarray, rows: list[dict]) -> int:
    got = [int(row["input_lead"]) for row in rows]
    wanted = [int(v) for v in np.asarray(resolved, dtype=np.int64).tolist()]
    if got != wanted[: len(got)]:
        raise RuntimeError(
            "saved input leads are not a prefix of the requested list; use a new --output-dir"
        )
    return len(got)


def write_channel_bundle(
    directory: Path,
    spec: dict,
    rows: list[dict],
    band: dict,
    completed: bool,
    extra_meta: dict | None = None,
) -> None:
    atomic_npz(channel_path(directory), arrays_from_rows(rows, band, spec, completed))
    atomic_csv(directory / "energy_error_channels.csv", rows)
    meta = base_metadata(spec, band, completed)
    if extra_meta:
        meta.update(extra_meta)
    atomic_json(metadata_path(directory), meta)


def base_metadata(spec: dict, band: dict, completed: bool) -> dict:
    return {
        "spec": spec,
        "experiment": {
            "stem": STEM,
            "wavenumber": 5,
            "L": 2,
            "fine_resolution": [IMG, IMG],
            "coarse_resolution": [COARSE, COARSE],
            "downsampling": DS,
            "frame_stride": STRIDE,
            "norm": float(spec["norm"]),
            "saved_rollout_length": N_SAVED,
            "total_rollout_length": N_TOTAL,
            "first_exit": FIRST_EXIT,
            "last_entry": LAST_ENTRY,
        },
        "checkpoint": spec["checkpoint"],
        "precision": {
            "jacobian_dtype": spec["jacobian_dtype"],
            "rollout_dtype": "float32",
            "tf32": False,
            "autocast": False,
            "diagnostic_model_is_separate_from_rollout": True,
        },
        "sampling": {
            "lead_start": spec["lead_start"],
            "lead_end": spec["lead_end"],
            "sample_every": spec["sample_every"],
            "explicit_leads": spec["explicit_leads"],
            "include_events": spec["include_events"],
            "n_resolved": len(spec["resolved_leads"]),
            "connect_lines": connect_lines(np.asarray(spec["resolved_leads"], dtype=np.int64)),
        },
        "sign_tol": spec["sign_tol"],
        "definitions": DEFINITIONS,
        "band": {
            "exit_lead": [int(v) for v in np.asarray(band["exit_lead"]).tolist()],
            "entry_lead": [int(v) for v in np.asarray(band["entry_lead"]).tolist()],
            "mu_E": float(band["mu_E"]),
            "sigma_E": float(band["sigma_E"]),
        },
        "completed": bool(completed),
        "rolling_window": 0,
    }


def write_actual_arrays(
    directory: Path,
    lead: np.ndarray,
    high: np.ndarray,
    high_gt: np.ndarray,
    coarse: np.ndarray,
    coarse_gt: np.ndarray,
    exits: np.ndarray,
    entries: np.ndarray,
    mu: float,
    sigma: float,
) -> None:
    lead_a = np.asarray(lead, dtype=np.int64)
    high_a = np.asarray(high, dtype=np.float64)
    high_gt_a = np.asarray(high_gt, dtype=np.float64)
    coarse_a = np.asarray(coarse, dtype=np.float64)
    coarse_gt_a = np.asarray(coarse_gt, dtype=np.float64)
    atomic_npz(
        directory / "actual_energy_errors.npz",
        {
            "lead": lead_a,
            "stem": np.asarray(STEM + STRIDE * lead_a, dtype=np.int64),
            "delta_E_u": high_a - high_gt_a,
            "delta_E_z": coarse_a - coarse_gt_a,
            "E_high": high_a,
            "E_high_gt": high_gt_a,
            "E_coarse": coarse_a,
            "E_coarse_gt": coarse_gt_a,
            "exit_lead": np.asarray(exits, dtype=np.int64),
            "entry_lead": np.asarray(entries, dtype=np.int64),
            "mu_E": np.asarray(float(mu), dtype=np.float64),
            "sigma_E": np.asarray(float(sigma), dtype=np.float64),
        },
    )


def write_actual_from_gt(gt_path: Path, directory: Path) -> None:
    if not gt_path.is_file():
        raise FileNotFoundError(gt_path)
    with np.load(gt_path) as blob:
        if "gap_high" not in blob.files or "E_high_gt" not in blob.files:
            raise RuntimeError(f"{gt_path} is missing the ground-truth energy series")
        write_actual_arrays(
            directory,
            np.asarray(blob["lead"], dtype=np.int64),
            np.asarray(blob["E_high"], dtype=np.float64),
            np.asarray(blob["E_high_gt"], dtype=np.float64),
            np.asarray(blob["E_coarse"], dtype=np.float64),
            np.asarray(blob["E_coarse_gt"], dtype=np.float64),
            np.asarray(blob["exit_lead"], dtype=np.int64),
            np.asarray(blob["entry_lead"], dtype=np.int64),
            float(np.asarray(blob["mu_E"])),
            float(np.asarray(blob["sigma_E"])),
        )


def load_band(energy_path: Path) -> dict:
    if not energy_path.is_file():
        raise FileNotFoundError(energy_path)
    with np.load(energy_path) as blob:
        high = np.asarray(blob["high_E"], dtype=np.float64)
        return {
            "exit_lead": np.asarray(blob["exit_lead"], dtype=np.int64),
            "entry_lead": np.asarray(blob["entry_lead"], dtype=np.int64),
            "mu_E": float(np.asarray(blob["mu_E"])),
            "sigma_E": float(np.asarray(blob["sigma_E"])),
            "high_E": high,
        }


def _style_marker(n_points: int, connect: bool) -> dict:
    if connect:
        return {"linestyle": "-", "linewidth": 0.7, "marker": None}
    size = 6.0 if n_points <= 30 else 3.0 if n_points <= 2000 else 1.6
    return {"linestyle": "None", "marker": "o", "markersize": size, "linewidth": 0.0}


def mark_events(
    ax,
    exits: np.ndarray,
    entries: np.ndarray,
    xlim: tuple[float, float],
    label_events: bool = True,
) -> None:
    ax.axhline(0.0, color="0.45", lw=0.6, zorder=0)
    lo, hi = float(xlim[0]), float(xlim[1])

    def draw(values, color, ordinary: str) -> None:
        used = False
        for value in np.asarray(values, dtype=np.int64).tolist():
            x = int(value)
            if x < lo or x > hi:
                continue
            if x in (FIRST_EXIT, LAST_ENTRY):
                continue
            ax.axvline(
                x,
                color=color,
                lw=0.45,
                alpha=0.55,
                label=ordinary if label_events and not used else None,
                zorder=1,
            )
            used = True

    draw(exits, "C3", "band exit")
    draw(entries, "C2", "band entry")
    if lo <= FIRST_EXIT <= hi:
        ax.axvline(
            FIRST_EXIT,
            color="C3",
            lw=1.35,
            label=f"first exit {FIRST_EXIT}" if label_events else None,
            zorder=2,
        )
    if lo <= LAST_ENTRY <= hi:
        ax.axvline(
            LAST_ENTRY,
            color="C2",
            lw=1.35,
            label=f"last entry {LAST_ENTRY}" if label_events else None,
            zorder=2,
        )


def _save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _limits(x: np.ndarray, zoom: bool) -> tuple[float, float] | None:
    if zoom:
        return float(ZOOM_LO), float(ZOOM_HI)
    finite = np.asarray(x, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None
    return float(finite.min()), float(finite.max())


def _draw_series(ax, x, y, label: str, connect: bool, color: str) -> None:
    style = _style_marker(int(np.asarray(x).size), connect)
    ax.plot(np.asarray(x), np.asarray(y, dtype=np.float64), color=color, label=label, **style)


def _finish(ax, exits, entries, xlim, ylabel: str, title: str, label_events: bool = True) -> None:
    mark_events(ax, exits, entries, xlim, label_events=label_events)
    ax.set_xlim(*xlim)
    ax.set_xlabel("rollout lead")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)


def _rolling(y: np.ndarray, window: int) -> np.ndarray | None:
    if int(window) <= 1:
        return None
    src = np.asarray(y, dtype=np.float64)
    out = np.full(src.shape, np.nan, dtype=np.float64)
    kernel = int(window)
    if src.size < kernel:
        return out
    csum = np.cumsum(np.insert(np.nan_to_num(src, nan=0.0), 0, 0.0))
    counts = np.cumsum(np.insert(np.isfinite(src).astype(np.float64), 0, 0.0))
    total = csum[kernel:] - csum[:-kernel]
    count = counts[kernel:] - counts[:-kernel]
    averaged = np.full(total.shape, np.nan, dtype=np.float64)
    good = count > 0
    averaged[good] = total[good] / count[good]
    out[kernel - 1 :] = averaged
    return out


Y_ENERGY = "physical kinetic energy"
EXPRESSIONS = {
    "T_A": r"$T_A(n)=\langle m_{n+1}^{u},G_H A_n e_n\rangle$",
    "T_B": r"$T_B(n)=\langle m_{n+1}^{u},G_H B_n\eta_n\rangle$",
    "T_C": r"$T_C(n)=\langle m_{n+1}^{z},G_L C_n e_n\rangle$",
    "T_K": r"$T_K(n)=\langle m_{n+1}^{z},G_L K_n\eta_n\rangle$",
    "delta_E_u": r"$\Delta\mathcal{E}^{u}=\mathcal{E}_H(\hat u)-\mathcal{E}_H(u)$",
    "delta_E_z": r"$\Delta\mathcal{E}^{z}=\mathcal{E}_L(\hat z)-\mathcal{E}_L(Du)$",
    "D_A": r"$D_A=T_A-\Delta\mathcal{E}_n^{u}$",
    "D_K": r"$D_K=T_K-\Delta\mathcal{E}_n^{z}$",
    "R_A": r"$R_A=-\mathrm{sign}(\Delta\mathcal{E}_n^{u})\,D_A$",
    "R_B": r"$R_B=-\mathrm{sign}(\Delta\mathcal{E}_n^{u})\,T_B$",
    "R_C": r"$R_C=-\mathrm{sign}(\Delta\mathcal{E}_n^{z})\,T_C$",
    "R_K": r"$R_K=-\mathrm{sign}(\Delta\mathcal{E}_n^{z})\,D_K$",
    "T_eps_u": r"$T_{\varepsilon^{u}}=\langle m_{n+1}^{u},G_H\varepsilon_n^{u}\rangle$",
    "T_eps_z": r"$T_{\varepsilon^{z}}=\langle m_{n+1}^{z},G_L\varepsilon_n^{z}\rangle$",
    "T_residual_u": r"$T_{r^{u}}=\langle m_{n+1}^{u},G_H r_n^{u}\rangle$",
    "T_residual_z": r"$T_{r^{z}}=\langle m_{n+1}^{z},G_L r_n^{z}\rangle$",
    "linearized_budget_u": r"$T_A+T_B+T_{\varepsilon^{u}}$",
    "complete_budget_u": r"$T_A+T_B+T_{\varepsilon^{u}}+T_{r^{u}}$",
    "linearized_budget_z": r"$T_C+T_K+T_{\varepsilon^{z}}$",
    "complete_budget_z": r"$T_C+T_K+T_{\varepsilon^{z}}+T_{r^{z}}$",
}


def _maybe_roll(ax, x, y, window: int, color: str) -> None:
    rolled = _rolling(np.asarray(y, dtype=np.float64), window)
    if rolled is None:
        return
    ax.plot(x, rolled, color=color, lw=1.2, alpha=0.9, label=f"rolling mean, window {int(window)}")


def plot_directory(directory: Path, rolling_window: int = 0) -> list[Path]:
    """Figures from saved scalars. This function does not load a model."""
    directory = Path(directory)
    actual_file = directory / "actual_energy_errors.npz"
    channel_file = channel_path(directory)
    if not actual_file.is_file() and not channel_file.is_file():
        raise FileNotFoundError(f"no scalar data in {directory}")
    actual = None
    if actual_file.is_file():
        with np.load(actual_file) as blob:
            actual = {key: np.asarray(blob[key]) for key in blob.files}
    channel = None
    if channel_file.is_file():
        with np.load(channel_file) as blob:
            channel = {key: np.asarray(blob[key]) for key in blob.files}
    exits = np.asarray((channel if channel is not None else actual)["exit_lead"], dtype=np.int64)
    entries = np.asarray((channel if channel is not None else actual)["entry_lead"], dtype=np.int64)
    mu = float(np.asarray((channel if channel is not None else actual)["mu_E"]))
    sigma = float(np.asarray((channel if channel is not None else actual)["sigma_E"]))
    connect = False
    arrival = None
    if channel is not None and int(channel["input_lead"].size):
        arrival = np.asarray(channel["arrival_lead"], dtype=np.int64)
        connect = connect_lines(np.asarray(channel["input_lead"], dtype=np.int64))
    title_stem = f"wavenumber 5, L=2, stem {STEM}"
    plot_dir = directory / "plots"
    written: list[Path] = []

    def one(name: str, x, y, expression: str, zoom: bool, note: str) -> None:
        xlim = _limits(x, zoom)
        if xlim is None:
            return
        fig, ax = plt.subplots(figsize=(11.2, 4.2))
        label = expression if connect or name.endswith("total") else expression + " (sampled)"
        use_line = connect or name.endswith("total")
        _draw_series(ax, x, y, label, use_line, "C0")
        _maybe_roll(ax, x, y, rolling_window, "C1")
        suffix = f", leads {ZOOM_LO}–{ZOOM_HI}" if zoom else ""
        _finish(ax, exits, entries, xlim, Y_ENERGY, f"{title_stem}, {note}{suffix}")
        dest = plot_dir / f"{name}{'_zoom' if zoom else ''}.png"
        fig.tight_layout()
        _save_figure(fig, dest)
        written.append(dest)

    singles = (
        ("energy_error_A_fine_self", "T_A", "high resolution, fine self-channel"),
        ("energy_error_B_coarse_to_fine", "T_B", "high resolution, coarse-to-fine channel"),
        ("energy_error_C_fine_to_coarse", "T_C", "coarse resolution, fine-to-coarse channel"),
        ("energy_error_K_coarse_self", "T_K", "coarse resolution, coarse self-channel"),
    )
    if channel is not None and arrival is not None:
        for name, key, note in singles:
            for zoom in (False, True):
                one(name, arrival, channel[key], EXPRESSIONS[key], zoom, note)
    if actual is not None:
        lead = np.asarray(actual["lead"], dtype=np.int64)
        for zoom in (False, True):
            one(
                "energy_error_fine_total",
                lead,
                actual["delta_E_u"],
                EXPRESSIONS["delta_E_u"],
                zoom,
                "high-resolution kinetic-energy error",
            )
            one(
                "energy_error_coarse_total",
                lead,
                actual["delta_E_z"],
                EXPRESSIONS["delta_E_z"],
                zoom,
                "coarse-resolution kinetic-energy error",
            )

    def overlay(name: str, keys: tuple[str, str], colors: tuple[str, str], note: str, zoom: bool) -> None:
        if channel is None or arrival is None:
            return
        xlim = _limits(arrival, zoom)
        if xlim is None:
            return
        fig, ax = plt.subplots(figsize=(11.2, 4.4))
        for key, color in zip(keys, colors):
            label = EXPRESSIONS[key] if connect else EXPRESSIONS[key] + " (sampled)"
            _draw_series(ax, arrival, channel[key], label, connect, color)
        suffix = f", leads {ZOOM_LO}–{ZOOM_HI}" if zoom else ""
        _finish(ax, exits, entries, xlim, Y_ENERGY, f"{title_stem}, {note}{suffix}")
        fig.tight_layout()
        dest = plot_dir / f"{name}{'_zoom' if zoom else ''}.png"
        _save_figure(fig, dest)
        written.append(dest)

    for zoom in (False, True):
        overlay("energy_error_fine_self_vs_cross", ("T_A", "T_B"), ("C0", "C1"), "high resolution, $T_A$ and $T_B$", zoom)
        overlay("energy_error_coarse_self_vs_cross", ("T_K", "T_C"), ("C0", "C1"), "coarse resolution, $T_K$ and $T_C$", zoom)

    def four(zoom: bool) -> None:
        if channel is None or arrival is None:
            return
        xlim = _limits(arrival, zoom)
        if xlim is None:
            return
        fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.2), sharex=True)
        panels = (
            (axes[0, 0], "T_A", "C0", "high resolution"),
            (axes[0, 1], "T_B", "C1", "high resolution"),
            (axes[1, 0], "T_C", "C0", "coarse resolution"),
            (axes[1, 1], "T_K", "C1", "coarse resolution"),
        )
        for index, (ax, key, color, resolution) in enumerate(panels):
            label = EXPRESSIONS[key] if connect else EXPRESSIONS[key] + " (sampled)"
            _draw_series(ax, arrival, channel[key], label, connect, color)
            _finish(ax, exits, entries, xlim, Y_ENERGY, resolution, label_events=index == 0)
        suffix = f", leads {ZOOM_LO}–{ZOOM_HI}" if zoom else ""
        fig.suptitle(f"{title_stem}, four Jacobian channels{suffix}")
        fig.tight_layout()
        dest = plot_dir / f"energy_error_all_four_channels{'_zoom' if zoom else ''}.png"
        _save_figure(fig, dest)
        written.append(dest)

    def budget(prefix: str, actual_key: str, lin_key: str, comp_key: str, parts: tuple[str, ...], note: str, zoom: bool) -> None:
        if channel is None or arrival is None:
            return
        xlim = _limits(arrival, zoom)
        if xlim is None:
            return
        fig, axes = plt.subplots(2, 1, figsize=(11.4, 6.6), sharex=True)
        for key, color in ((actual_key, "C0"), (lin_key, "C1"), (comp_key, "C2")):
            label = EXPRESSIONS[key] if connect else EXPRESSIONS[key] + " (sampled)"
            _draw_series(axes[0], arrival, channel[key], label, connect, color)
        _finish(axes[0], exits, entries, xlim, Y_ENERGY, "actual, linearized, and complete budgets", label_events=True)
        for index, key in enumerate(parts):
            label = EXPRESSIONS[key] if connect else EXPRESSIONS[key] + " (sampled)"
            _draw_series(axes[1], arrival, channel[key], label, connect, f"C{index}")
        _finish(axes[1], exits, entries, xlim, Y_ENERGY, "signed pathway contributions", label_events=False)
        suffix = f", leads {ZOOM_LO}–{ZOOM_HI}" if zoom else ""
        fig.suptitle(f"{title_stem}, {note}{suffix}")
        fig.tight_layout()
        dest = plot_dir / f"{prefix}{'_zoom' if zoom else ''}.png"
        _save_figure(fig, dest)
        written.append(dest)

    def restoration(name: str, keys: tuple[str, str, str, str], note: str, zoom: bool) -> None:
        if channel is None or arrival is None:
            return
        xlim = _limits(arrival, zoom)
        if xlim is None:
            return
        fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.2), sharex=True)
        for index, (ax, key) in enumerate(zip(axes.ravel(), keys)):
            label = EXPRESSIONS[key] if connect else EXPRESSIONS[key] + " (sampled)"
            _draw_series(ax, arrival, channel[key], label, connect, "C0")
            _finish(ax, exits, entries, xlim, Y_ENERGY, EXPRESSIONS[key], label_events=index == 0)
        suffix = f", leads {ZOOM_LO}–{ZOOM_HI}" if zoom else ""
        fig.suptitle(f"{title_stem}, {note}{suffix}")
        fig.tight_layout()
        dest = plot_dir / f"{name}{'_zoom' if zoom else ''}.png"
        _save_figure(fig, dest)
        written.append(dest)

    def residual(zoom: bool) -> None:
        if channel is None or arrival is None:
            return
        xlim = _limits(arrival, zoom)
        if xlim is None:
            return
        fig, axes = plt.subplots(2, 1, figsize=(11.4, 6.6), sharex=True)
        pairs = (
            (axes[0], "delta_E_u", "T_residual_u", "high resolution"),
            (axes[1], "delta_E_z", "T_residual_z", "coarse resolution"),
        )
        for index, (ax, energy_key, residual_key, note) in enumerate(pairs):
            energy_label = EXPRESSIONS[energy_key] if connect else EXPRESSIONS[energy_key] + " (sampled)"
            residual_label = EXPRESSIONS[residual_key] if connect else EXPRESSIONS[residual_key] + " (sampled)"
            _draw_series(ax, arrival, channel[energy_key], energy_label, connect, "C0")
            _draw_series(ax, arrival, channel[residual_key], residual_label, connect, "C3")
            _finish(ax, exits, entries, xlim, Y_ENERGY, note, label_events=index == 0)
        suffix = f", leads {ZOOM_LO}–{ZOOM_HI}" if zoom else ""
        fig.suptitle(f"{title_stem}, nonlinear residual and energy error{suffix}")
        fig.tight_layout()
        dest = plot_dir / f"energy_error_linearization_residual{'_zoom' if zoom else ''}.png"
        _save_figure(fig, dest)
        written.append(dest)

    def recovery(zoom: bool) -> None:
        panels: list[tuple[str, np.ndarray, np.ndarray, bool, str]] = []
        if actual is not None:
            lead = np.asarray(actual["lead"], dtype=np.int64)
            panels.append(("predicted high kinetic energy", lead, np.asarray(actual["E_high"], dtype=np.float64), True, "C0"))
            panels.append((EXPRESSIONS["delta_E_u"], lead, np.asarray(actual["delta_E_u"], dtype=np.float64), True, "C0"))
        if channel is not None and arrival is not None:
            panels.append((EXPRESSIONS["T_A"], arrival, np.asarray(channel["T_A"], dtype=np.float64), connect, "C0"))
            panels.append((EXPRESSIONS["T_B"], arrival, np.asarray(channel["T_B"], dtype=np.float64), connect, "C1"))
        if actual is not None:
            lead = np.asarray(actual["lead"], dtype=np.int64)
            panels.append((EXPRESSIONS["delta_E_z"], lead, np.asarray(actual["delta_E_z"], dtype=np.float64), True, "C1"))
        if channel is not None and arrival is not None:
            panels.append((EXPRESSIONS["T_K"], arrival, np.asarray(channel["T_K"], dtype=np.float64), connect, "C0"))
            panels.append((EXPRESSIONS["T_C"], arrival, np.asarray(channel["T_C"], dtype=np.float64), connect, "C1"))
        if not panels:
            return
        if zoom:
            xlim = (float(ZOOM_LO), float(ZOOM_HI))
        else:
            xs = np.concatenate([item[1] for item in panels])
            xlim = (float(np.min(xs)), float(np.max(xs)))
        fig, axes = plt.subplots(len(panels), 1, figsize=(11.2, 1.7 * len(panels)), sharex=True)
        if len(panels) == 1:
            axes = [axes]
        for index, (ax, (label, x, y, use_line, color)) in enumerate(zip(axes, panels)):
            shown = label if use_line else label + " (sampled)"
            _draw_series(ax, x, y, shown, use_line, color)
            if label == "predicted high kinetic energy":
                ax.axhline(mu, color="0.2", lw=0.7, label=r"$\mu_E$")
                ax.axhline(mu + 5.0 * sigma, color="0.45", ls=":", lw=0.7, label=r"$\mu_E\pm 5\sigma_E$")
                ax.axhline(mu - 5.0 * sigma, color="0.45", ls=":", lw=0.7)
            _finish(ax, exits, entries, xlim, Y_ENERGY, label, label_events=index == 0)
        suffix = f", leads {ZOOM_LO}–{ZOOM_HI}" if zoom else ""
        missing = "" if channel is not None else " (Jacobian channels have not been sampled)"
        fig.suptitle(f"{title_stem}, recovery summary{suffix}{missing}")
        fig.tight_layout()
        dest = plot_dir / f"energy_error_recovery_summary{'_zoom' if zoom else ''}.png"
        _save_figure(fig, dest)
        written.append(dest)

    for zoom in (False, True):
        four(zoom)
        budget(
            "energy_error_fine_budget",
            "delta_E_u",
            "linearized_budget_u",
            "complete_budget_u",
            ("T_A", "T_B", "T_eps_u", "T_residual_u"),
            "high-resolution energy budget",
            zoom,
        )
        budget(
            "energy_error_coarse_budget",
            "delta_E_z",
            "linearized_budget_z",
            "complete_budget_z",
            ("T_C", "T_K", "T_eps_z", "T_residual_z"),
            "coarse-resolution energy budget",
            zoom,
        )
        restoration("energy_error_fine_restoration", ("D_A", "T_B", "R_A", "R_B"), "high-resolution restoration", zoom)
        restoration("energy_error_coarse_restoration", ("D_K", "T_C", "R_K", "R_C"), "coarse-resolution restoration", zoom)
        residual(zoom)
        recovery(zoom)
    if not metadata_path(directory).is_file():
        empty_spec = spec_payload(
            0,
            MAX_INPUT,
            None,
            [],
            False,
            "not-run",
            str(CKPT),
            SIGN_TOL,
            NORM,
            np.zeros(0, dtype=np.int64),
        )
        meta = base_metadata(
            empty_spec,
            {"exit_lead": exits, "entry_lead": entries, "mu_E": mu, "sigma_E": sigma},
            False,
        )
        meta["jacobian_samples"] = "not computed; figures that do not need Jacobians use gt_energy.npz"
        meta["rolling_window"] = int(rolling_window)
        atomic_json(metadata_path(directory), meta)
    elif int(rolling_window) > 1:
        meta = json.loads(metadata_path(directory).read_text())
        meta["rolling_window"] = int(rolling_window)
        atomic_json(metadata_path(directory), meta)
    zip_path = write_zip(directory, rolling_window)
    written.append(zip_path)
    print(f"wrote {len(written)} plot artifacts under {plot_dir}", flush=True)
    return written


def write_zip(directory: Path, rolling_window: int) -> Path:
    destination = directory / "energy_error_channels.zip"
    if destination.is_file():
        destination.unlink()
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        plot_dir = directory / "plots"
        if plot_dir.is_dir():
            for path in sorted(plot_dir.glob("*.png")) + sorted(plot_dir.glob("*.pdf")):
                archive.write(path, f"plots/{path.name}")
        csv_path = directory / "energy_error_channels.csv"
        if csv_path.is_file():
            archive.write(csv_path, csv_path.name)
        meta = metadata_path(directory)
        if meta.is_file():
            archive.write(meta, meta.name)
        note = {
            "rolling_window": int(rolling_window),
            "zip_contains": "plots, csv, metadata",
            "positive_R": "opposes the current signed energy error; it is not a proof of contraction",
        }
        archive.writestr("plot_notes.json", json.dumps(note, indent=2) + "\n")
    return destination


class FrameStore:
    def __init__(self, root: Path, stem: int, stride: int):
        self.root = Path(root)
        self.stem = int(stem)
        self.stride = int(stride)
        self._cache: dict[int, np.ndarray] = {}

    def omega(self, lead: int) -> np.ndarray:
        index = int(lead)
        hit = self._cache.get(index)
        if hit is None:
            import scipy.io

            from eval.eval_long_horizon_cases import frame_path

            path = frame_path(self.root, self.stem + self.stride * index)
            hit = np.asarray(scipy.io.loadmat(path)["Omega"], dtype=np.float32)
            if hit.shape != (IMG, IMG):
                raise RuntimeError(f"{path} shape {hit.shape}")
            self._cache[index] = hit
            for key in list(self._cache):
                if key < index - 6:
                    del self._cache[key]
        return hit


def _step_fn(ema, point: L2Point):
    clock = point.t

    def step(u, z, _t=clock):
        return model_step(ema, u, z, _t)

    return step


def _load_diagnostic(checkpoint: str, device: torch.device, jacobian_dtype: str):
    if jacobian_dtype == "float64":
        from l2_fd_jvp import load_ema_float64

        model, ema = load_ema_float64(checkpoint, device)
        ema.eval()
        return model, ema, torch.float64
    if jacobian_dtype != "float32":
        raise ValueError(f"jacobian dtype must be float32 or float64, got {jacobian_dtype}")
    from eval.eval_long_horizon_cases import load_l2

    model, ema = load_l2(checkpoint, device)
    ema.eval()
    dtype = next(ema.parameters()).dtype
    if dtype != torch.float32:
        raise RuntimeError(f"float32 diagnostic load produced {dtype}")
    return model, ema, dtype


def _load_rollout(checkpoint: str, device: torch.device):
    from eval.eval_long_horizon_cases import load_l2

    model, ema = load_l2(checkpoint, device)
    ema.eval()
    dtype = next(ema.parameters()).dtype
    if dtype != torch.float32:
        raise RuntimeError(f"rollout model dtype is {dtype}, expected float32")
    return model, ema, dtype


def _assert_separate(roll_ema, diag_ema) -> None:
    if roll_ema is None:
        return
    if roll_ema is diag_ema:
        raise RuntimeError("the diagnostic model replaced the free-rollout model")
    roll_param = next(roll_ema.parameters())
    diag_param = next(diag_ema.parameters())
    if roll_param.data_ptr() == diag_param.data_ptr():
        raise RuntimeError("the diagnostic and rollout models share parameter storage")
    if roll_param.dtype != torch.float32:
        raise RuntimeError(f"free-rollout dtype drifted to {roll_param.dtype}")


def _to_model(array: np.ndarray, device, dtype) -> torch.Tensor:
    copied = np.array(array, dtype=np.float32, copy=True)
    tensor = torch.from_numpy(copied).to(device=device, dtype=dtype)
    return tensor.view(1, 1, int(copied.shape[-2]), int(copied.shape[-1]))


def _save_free(path: Path, free: dict | None) -> None:
    if free is None:
        if path.is_file():
            path.unlink()
        return
    tmp = path.with_suffix(".tmp.pt")
    torch.save(
        {
            "lead": int(free["lead"]),
            "high": free["high"].detach().cpu(),
            "coarse": free["coarse"].detach().cpu(),
        },
        tmp,
    )
    os.replace(tmp, path)


def _load_free(path: Path, device, dtype) -> dict | None:
    if not path.is_file():
        return None
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    return {
        "lead": int(blob["lead"]),
        "high": blob["high"].to(device=device, dtype=dtype),
        "coarse": blob["coarse"].to(device=device, dtype=dtype),
    }


def run_compute(args) -> None:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is not available. No Jacobian samples were invented.")
    device = torch.device(args.device)
    lock_precision()
    out = Path(args.output_dir)
    if args.smoke_test:
        out = out / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    if args.gt_energy and Path(args.gt_energy).is_file():
        write_actual_from_gt(Path(args.gt_energy), out)
        print(f"wrote {out / 'actual_energy_errors.npz'}", flush=True)
    band = load_band(Path(args.energy))
    explicit = [int(part) for part in str(args.leads).split(",") if part.strip()] if args.leads else []
    if args.smoke_test:
        explicit = list(SMOKE_LEADS)
        every = None
        include_events = False
    else:
        every = None if args.sample_every is None else int(args.sample_every)
        if explicit and every is None:
            include_events = bool(args.include_events)
        elif args.include_events is None:
            include_events = True
        else:
            include_events = bool(args.include_events)
        if not explicit and every is None:
            raise RuntimeError("pass --leads or --sample-every. A full interval-1 sweep is not the default.")
    events = np.concatenate([band["exit_lead"], band["entry_lead"]])
    resolved = select_input_leads(
        args.lead_start,
        args.lead_end,
        every,
        explicit,
        events,
        include_events,
        MAX_INPUT,
    )
    spec = spec_payload(
        args.lead_start,
        args.lead_end,
        every,
        explicit,
        include_events,
        args.jacobian_dtype,
        str(args.checkpoint),
        args.sign_tol,
        args.norm,
        resolved,
    )
    saved_spec, rows, completed = load_channel_state(out)
    if saved_spec is not None:
        if not args.resume and not args.smoke_test:
            raise RuntimeError(f"{channel_path(out)} exists. Pass --resume or choose another --output-dir.")
        assert_same_spec(saved_spec, spec)
        done = done_prefix(resolved, rows)
        if completed and done == int(resolved.size):
            print(f"already complete, {done} leads in {out}", flush=True)
            return
    else:
        done = 0
        rows = []
    print(
        f"samples {done}/{resolved.size} dtype={args.jacobian_dtype} "
        f"tf32_matmul={torch.backends.cuda.matmul.allow_tf32} device={device}",
        flush=True,
    )
    pending = [int(n) for n in resolved[done:]]
    need_rollout = any(n == 0 or n + 1 > N_SAVED for n in pending)
    diag_model, diag_ema, jac_dtype = _load_diagnostic(str(args.checkpoint), device, args.jacobian_dtype)
    roll_model = roll_ema = None
    roll_dtype = torch.float32
    if need_rollout:
        if float(args.norm) != float(NORM):
            raise RuntimeError(f"the saved rollout and its energy check use NORM={NORM}")
        roll_model, roll_ema, roll_dtype = _load_rollout(str(args.checkpoint), device)
    _assert_separate(roll_ema, diag_ema)
    frames = FrameStore(Path(args.data_root), args.stem, args.stride)
    pred_h = pred_c = None
    if any(n >= 1 for n in pending):
        pred_h = np.load(Path(args.saved_rollout) / "pred_high.npy", mmap_mode="r")
        pred_c = np.load(Path(args.saved_rollout) / "pred_coarse0.npy", mmap_mode="r")
        if tuple(pred_h.shape) != (N_SAVED, 1, IMG, IMG):
            raise RuntimeError(f"pred_high shape {pred_h.shape}")
        if tuple(pred_c.shape) != (N_SAVED, 1, COARSE, COARSE):
            raise RuntimeError(f"pred_coarse0 shape {pred_c.shape}")
    from eval.eval_long_horizon_cases import wave_cache

    high_waves = wave_cache(device)["get"](IMG)
    free = _load_free(out / "free_state.pt", device, roll_dtype) if roll_ema is not None else None
    ic_state = None
    gt_gap_u = gt_gap_z = None
    if Path(args.gt_energy).is_file():
        with np.load(args.gt_energy) as blob:
            gt_gap_u = np.asarray(blob["gap_high"], dtype=np.float64)
            gt_gap_z = np.asarray(blob["gap_coarse"], dtype=np.float64)
    compared_u: list[float] = []
    compared_z: list[float] = []
    seconds: list[float] = []
    max_bytes = 0

    def state_at(lead: int) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal free, ic_state
        n = int(lead)
        if n == 0:
            if roll_ema is None or roll_model is None:
                raise RuntimeError("lead 0 needs the float32 rollout model")
            if ic_state is None:
                from eval.eval_long_horizon_cases import frame_path, init_latents, load_norm_frame

                with torch.no_grad():
                    high0 = load_norm_frame(frame_path(Path(args.data_root), args.stem), args.norm, device)
                    initial = init_latents("l2", roll_ema, roll_model, high0)
                ic_state = (initial["high"].detach(), initial["coarses"][0].detach())
            return ic_state
        if n <= N_SAVED:
            if pred_h is None or pred_c is None:
                raise RuntimeError("saved fields were not mapped")
            high = _to_model(saved_model_field(pred_h, n), device, roll_dtype)
            coarse = _to_model(saved_model_field(pred_c, n), device, roll_dtype)
            return high, coarse
        if roll_ema is None:
            raise RuntimeError("the unsaved tail needs the float32 rollout model")
        from eval_stem96085_error_cosines import advance_free

        with torch.no_grad():
            free = advance_free(
                roll_ema,
                free,
                frames,
                n,
                device,
                roll_dtype,
                pred_h,
                pred_c,
                high_waves,
                band["high_E"],
            )
        return free["high"].detach(), free["coarse"].detach()

    started = time.time()
    for n in resolved[done:]:
        n = int(n)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        point = make_point(
            [frames.omega(n), frames.omega(n + 1), frames.omega(n + 2)],
            diag_model,
            device,
            jac_dtype,
            float(args.norm),
        )
        u_hat, z_hat = state_at(n)
        u_hat_next, z_hat_next = state_at(n + 1)
        e_n = u_hat.to(dtype=jac_dtype) - point.u.detach()
        eta_n = z_hat.to(dtype=jac_dtype) - point.z.detach()
        e_next = u_hat_next.to(dtype=jac_dtype) - point.u_next.detach()
        eta_next = z_hat_next.to(dtype=jac_dtype) - point.z_next.detach()
        metrics_h = _metric(IMG, device)
        metrics_l = _metric(COARSE, device)
        quantities = channel_quantities(
            _step_fn(diag_ema, point),
            point,
            e_n,
            eta_n,
            e_next,
            eta_next,
            metrics_h,
            metrics_l,
            float(args.norm),
            float(args.sign_tol),
        )
        row = {key: quantities[key] for key in FLOAT_KEYS}
        row["input_lead"] = n
        row["arrival_lead"] = n + 1
        row["input_stem"] = int(args.stem) + int(args.stride) * n
        row["arrival_stem"] = int(args.stem) + int(args.stride) * (n + 1)
        rows = append_row(rows, row)
        if gt_gap_u is not None and 1 <= n + 1 <= int(gt_gap_u.shape[0]):
            compared_u.append(abs(row["delta_E_u"] - float(gt_gap_u[n])))
            compared_z.append(abs(row["delta_E_z"] - float(gt_gap_z[n])))
        del point, u_hat, z_hat, u_hat_next, z_hat_next, e_n, eta_n, e_next, eta_next
        if device.type == "cuda":
            torch.cuda.synchronize()
            max_bytes = max(max_bytes, int(torch.cuda.max_memory_allocated()))
            torch.cuda.empty_cache()
        elapsed = time.perf_counter() - t0
        seconds.append(elapsed)
        print(
            f"input {n} arrival {n + 1} closure_u={row['closure_u']:.3e} "
            f"closure_z={row['closure_z']:.3e} residual_u={row['T_residual_u']:.3e} "
            f"seconds={elapsed:.2f}",
            flush=True,
        )
        fresh = len(rows) - done
        if fresh == 1 or fresh % int(args.checkpoint_every) == 0 or int(n) == int(resolved[-1]):
            extra = _timing_meta(seconds, max_bytes, compared_u, compared_z, roll_ema is not None)
            write_channel_bundle(out, spec, rows, band, False, extra)
            if roll_ema is not None:
                _save_free(out / "free_state.pt", free)
            print(f"checkpoint {len(rows)}/{resolved.size}", flush=True)
    extra = _timing_meta(seconds, max_bytes, compared_u, compared_z, roll_ema is not None)
    extra["wall_seconds"] = time.time() - started
    write_channel_bundle(out, spec, rows, band, True, extra)
    if roll_ema is not None:
        _save_free(out / "free_state.pt", free)
    print(
        f"completed {len(rows)} leads, mean {np.mean(seconds):.2f} s/sample, "
        f"max GPU bytes {max_bytes}",
        flush=True,
    )


_METRICS: dict[int, EnergyMetric] = {}


def _metric(resolution: int, device) -> EnergyMetric:
    del device
    key = int(resolution)
    metric = _METRICS.get(key)
    if metric is None:
        metric = EnergyMetric(key, key)
        _METRICS[key] = metric
    return metric


def _timing_meta(seconds, max_bytes, compared_u, compared_z, rollout_loaded: bool) -> dict:
    payload = {
        "timing": {
            "n_samples_this_process": len(seconds),
            "seconds_per_sample_mean": float(np.mean(seconds)) if seconds else None,
            "seconds_per_sample_max": float(np.max(seconds)) if seconds else None,
            "max_gpu_bytes": int(max_bytes),
        },
        "rollout_model_loaded": bool(rollout_loaded),
        "max_abs_delta_E_u_vs_gt": float(np.max(compared_u)) if compared_u else None,
        "max_abs_delta_E_z_vs_gt": float(np.max(compared_z)) if compared_z else None,
    }
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("compute", "plot", "all"), default="all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--lead-start", type=int, default=0)
    parser.add_argument("--lead-end", type=int, default=MAX_INPUT)
    parser.add_argument("--sample-every", type=int, default=None)
    parser.add_argument("--leads", default="", help="Comma-separated input leads. Omits the regular grid unless --sample-every is also set.")
    parser.add_argument("--include-events", dest="include_events", action="store_true")
    parser.add_argument("--no-include-events", dest="include_events", action="store_false")
    parser.set_defaults(include_events=None)
    parser.add_argument("--jacobian-dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--checkpoint", default=CKPT)
    parser.add_argument("--saved-rollout", type=Path, default=SAVED)
    parser.add_argument("--energy", type=Path, default=ENERGY)
    parser.add_argument("--gt-energy", type=Path, default=GT_ENERGY)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--stem", type=int, default=STEM)
    parser.add_argument("--stride", type=int, default=STRIDE)
    parser.add_argument("--norm", type=float, default=NORM)
    parser.add_argument("--sign-tol", type=float, default=SIGN_TOL)
    parser.add_argument("--rolling-window", type=int, default=0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.mode in ("compute", "all"):
        run_compute(args)
    if args.mode in ("plot", "all"):
        out = Path(args.output_dir)
        if args.smoke_test:
            out = out / "smoke"
        if args.gt_energy and Path(args.gt_energy).is_file() and not (out / "actual_energy_errors.npz").is_file():
            write_actual_from_gt(Path(args.gt_energy), out)
        plot_directory(out, rolling_window=int(args.rolling_window))


if __name__ == "__main__":
    main()
