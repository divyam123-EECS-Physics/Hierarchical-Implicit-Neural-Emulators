"""One-step spatial-pooling traces and the two round-trip feedback traces.

P is HINE's block-average projector D+ D. It is not a Fourier shell.
Traces stored here are raw quadratic forms. Callers divide by M, N, or N-M.
"""

from __future__ import annotations

import numpy as np
import torch

from coarse_lift_ops import (
    D_dagger_numpy,
    D_numpy,
    D_star_numpy,
    P_numpy,
    Q_numpy,
    _as_like,
    _flat_dot,
    _rel,
    mc_mean_se,
)
from l2_fd_jvp import jvp_both_u, jvp_both_z

# Fourier-shell tr(P_band A P_band) lives in task5_scale_trace.py and is not used.
FOURIER_EXCLUSION = (
    "eval/task5_scale_trace.py estimates tr(P_band A P_band) on radial wavenumber "
    "shells. Those shells are not HINE's spatial block-average projector P=D+D."
)

NINE_PANELS = (
    {"block": "PAP", "row": "block-average output", "col": "block-average input", "status": "measured", "operator": "tr(P A_n P)/M", "key": "pap", "denom": "M"},
    {"block": "PAQ", "row": "block-average output", "col": "within-block input", "status": "exact_zero", "operator": "tr(P A_n Q)", "key": "", "denom": "N"},
    {"block": "PB", "row": "block-average output", "col": "latent input", "status": "coordinate", "operator": "tr(D B_n)/M", "key": "db", "denom": "M"},
    {"block": "QAP", "row": "within-block output", "col": "block-average input", "status": "exact_zero", "operator": "tr(Q A_n P)", "key": "", "denom": "N"},
    {"block": "QAQ", "row": "within-block output", "col": "within-block input", "status": "measured", "operator": "tr(Q A_n Q)/(N-M)", "key": "qaq", "denom": "NM"},
    {"block": "QB", "row": "within-block output", "col": "latent input", "status": "undefined", "operator": "", "key": "", "denom": ""},
    {"block": "CP", "row": "latent output", "col": "block-average input", "status": "coordinate", "operator": "tr(C_n D+)/M", "key": "cd", "denom": "M"},
    {"block": "CQ", "row": "latent output", "col": "within-block input", "status": "undefined", "operator": "", "key": "", "denom": ""},
    {"block": "K", "row": "latent output", "col": "latent input", "status": "measured", "operator": "tr(K_n)/M", "key": "k", "denom": "M"},
)

BASE_PANELS = (
    {"block": "A", "status": "measured", "operator": "tr(A_n)/N", "key": "a", "denom": "N"},
    {"block": "B", "status": "coordinate", "operator": "tr(D B_n)/M", "key": "db", "denom": "M"},
    {"block": "C", "status": "coordinate", "operator": "tr(C_n D+)/M", "key": "cd", "denom": "M"},
    {"block": "K", "status": "measured", "operator": "tr(K_n)/M", "key": "k", "denom": "M"},
)

FEEDBACK_PANELS = (
    {"block": "PBC P", "status": "measured", "operator": "tr(P B_{n+1} C_n P)/M", "key": "fine_p", "denom": "M", "share": ""},
    {"block": "QBC Q", "status": "measured", "operator": "tr(Q B_{n+1} C_n Q)/(N-M)", "key": "fine_q", "denom": "NM", "share": ""},
    {"block": "CPB", "status": "measured", "operator": "tr(C_{n+1} P B_n)/M", "key": "lat_p", "denom": "M", "share": "latent"},
    {"block": "CQB", "status": "measured", "operator": "tr(C_{n+1} Q B_n)/M", "key": "lat_q", "denom": "M", "share": "latent"},
)

RAW_KEYS = ("pap", "qaq", "a", "k", "db", "cd", "fine_p", "fine_q", "bc", "lat_p", "lat_q", "cb")


def pooling_matrices(side: int, factor: int) -> dict[str, np.ndarray]:
    """Explicit D, D+, D*, P, and Q on raveled row-major fields."""
    side = int(side)
    factor = int(factor)
    if side % factor:
        raise ValueError(f"factor {factor} does not divide {side}")
    coarse = side // factor
    n = side * side
    m = coarse * coarse
    eye_n = np.eye(n, dtype=np.float64)
    eye_m = np.eye(m, dtype=np.float64)
    matrix_p = np.zeros((n, n), dtype=np.float64)
    matrix_d = np.zeros((m, n), dtype=np.float64)
    matrix_dp = np.zeros((n, m), dtype=np.float64)
    matrix_ds = np.zeros((n, m), dtype=np.float64)
    for index in range(n):
        field = eye_n[:, index].reshape(side, side)
        matrix_p[:, index] = P_numpy(field, factor).reshape(-1)
        matrix_d[:, index] = D_numpy(field, factor).reshape(-1)
    for index in range(m):
        coarse_field = eye_m[:, index].reshape(coarse, coarse)
        matrix_dp[:, index] = D_dagger_numpy(coarse_field, factor).reshape(-1)
        matrix_ds[:, index] = D_star_numpy(coarse_field, factor).reshape(-1)
    matrix_q = np.eye(n, dtype=np.float64) - matrix_p
    rank = int(np.linalg.matrix_rank(matrix_p, tol=1e-8))
    return {
        "P": matrix_p,
        "Q": matrix_q,
        "D": matrix_d,
        "D_plus": matrix_dp,
        "D_star": matrix_ds,
        "N": n,
        "M": m,
        "rank_P": rank,
    }


def raw_block_traces(A, B, C, K, B_next, C_next, pool: dict) -> dict[str, float]:
    """Exact raw traces. B_next and C_next are the Jacobians at the next base."""
    matrix_p = pool["P"]
    matrix_q = pool["Q"]
    matrix_a = np.asarray(A, dtype=np.float64)
    matrix_b = np.asarray(B, dtype=np.float64)
    matrix_c = np.asarray(C, dtype=np.float64)
    matrix_k = np.asarray(K, dtype=np.float64)
    matrix_b1 = np.asarray(B_next, dtype=np.float64)
    matrix_c1 = np.asarray(C_next, dtype=np.float64)
    values = {
        "pap": float(np.trace(matrix_p @ matrix_a @ matrix_p)),
        "paq": float(np.trace(matrix_p @ matrix_a @ matrix_q)),
        "qap": float(np.trace(matrix_q @ matrix_a @ matrix_p)),
        "qaq": float(np.trace(matrix_q @ matrix_a @ matrix_q)),
        "a": float(np.trace(matrix_a)),
        "k": float(np.trace(matrix_k)),
        "db": float(np.trace(pool["D"] @ matrix_b)),
        "cd": float(np.trace(matrix_c @ pool["D_plus"])),
        "cd_star": float(np.trace(matrix_c @ pool["D_star"])),
        "fine_p": float(np.trace(matrix_p @ matrix_b1 @ matrix_c @ matrix_p)),
        "fine_q": float(np.trace(matrix_q @ matrix_b1 @ matrix_c @ matrix_q)),
        "bc": float(np.trace(matrix_b1 @ matrix_c)),
        "lat_p": float(np.trace(matrix_c1 @ matrix_p @ matrix_b)),
        "lat_q": float(np.trace(matrix_c1 @ matrix_q @ matrix_b)),
        "cb": float(np.trace(matrix_c1 @ matrix_b)),
    }
    return values


def quadratic(matrix: np.ndarray, vector: np.ndarray) -> float:
    direction = np.asarray(vector, dtype=np.float64).reshape(-1)
    return float(direction @ np.asarray(matrix, dtype=np.float64) @ direction)


def denominator(name: str, n_fine: int, n_coarse: int) -> float:
    if name == "N":
        return float(n_fine)
    if name == "M":
        return float(n_coarse)
    if name == "NM":
        return float(n_fine - n_coarse)
    raise ValueError(f"unknown denominator {name}")


def _both_u(op, physical: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.enable_grad():
        fine, latent = jvp_both_u(op.step_fn, op.point, op._model(physical))
    return op._physical(fine).detach(), op._physical(latent).detach()


def _both_z(op, physical: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.enable_grad():
        fine, latent = jvp_both_z(op.step_fn, op.point, op._model(physical))
    return op._physical(fine).detach(), op._physical(latent).detach()


def spatial_probe(op_n, op_np1, fine_probe, latent_probe, check_actions: bool = False) -> dict:
    """Raw quadratic forms for one fine probe and one latent probe.

    Projected probes keep the amplitude P or Q produces. Nothing is rescaled.
    """
    fine = _as_like(fine_probe, op_n.point.u)
    latent = _as_like(latent_probe, op_n.point.z)
    projected = op_n.P(fine)
    within = op_n.Q(fine)
    fine_p, coarse_p = _both_u(op_n, projected)
    fine_q, coarse_q = _both_u(op_n, within)
    response, self_latent = _both_z(op_n, latent)
    lifted = op_n.D_dagger(latent)
    _unused, from_lift = _both_u(op_n, lifted)
    loop_p, _k_p = _both_z(op_np1, coarse_p)
    loop_q, _k_q = _both_z(op_np1, coarse_q)
    through_p = op_n.P(response)
    through_q = op_n.Q(response)
    back_p_fine, back_p = _both_u(op_np1, through_p)
    back_q_fine, back_q = _both_u(op_np1, through_q)
    _full_back_fine, full_back = _both_u(op_np1, response)
    del _unused, _k_p, _k_q, back_p_fine, back_q_fine, _full_back_fine
    pap = _flat_dot(projected, fine_p)
    qaq = _flat_dot(within, fine_q)
    trace_a = _flat_dot(fine, fine_p + fine_q)
    trace_k = _flat_dot(latent, self_latent)
    trace_db = _flat_dot(latent, op_n.D(response))
    trace_cd = _flat_dot(latent, from_lift)
    fine_loop_p = _flat_dot(projected, op_np1.P(loop_p))
    fine_loop_q = _flat_dot(within, op_np1.Q(loop_q))
    trace_bc = _flat_dot(fine, loop_p + loop_q)
    lat_p = _flat_dot(latent, back_p)
    lat_q = _flat_dot(latent, back_q)
    trace_cb = _flat_dot(latent, full_back)
    action_rel = _rel(full_back.detach().cpu().numpy(), (back_p + back_q).detach().cpu().numpy())
    if check_actions:
        full_fine, _full_latent = _both_u(op_n, fine)
        full_loop, _full_k = _both_z(op_np1, coarse_p + coarse_q)
        action_rel = max(
            action_rel,
            _rel(full_fine.detach().cpu().numpy(), (fine_p + fine_q).detach().cpu().numpy()),
            _rel(full_loop.detach().cpu().numpy(), (loop_p + loop_q).detach().cpu().numpy()),
        )
    return {
        "pap": pap,
        "qaq": qaq,
        "a": trace_a,
        "k": trace_k,
        "db": trace_db,
        "cd": trace_cd,
        "fine_p": fine_loop_p,
        "fine_q": fine_loop_q,
        "bc": trace_bc,
        "lat_p": lat_p,
        "lat_q": lat_q,
        "cb": trace_cb,
        "id_fine": pap + qaq - trace_a,
        "id_round_fine": fine_loop_p + fine_loop_q - trace_bc,
        "id_round_lat": lat_p + lat_q - trace_cb,
        "action_rel": float(action_rel),
    }


def aggregate_probes(samples: list[dict], n_fine: int, n_coarse: int) -> dict[str, float]:
    """Means, standard errors, normalized values, and paired identity summaries."""
    packed: dict[str, float] = {}
    denoms = {
        "pap": float(n_coarse),
        "qaq": float(n_fine - n_coarse),
        "a": float(n_fine),
        "k": float(n_coarse),
        "db": float(n_coarse),
        "cd": float(n_coarse),
        "fine_p": float(n_coarse),
        "fine_q": float(n_fine - n_coarse),
        "bc": float(n_fine),
        "lat_p": float(n_coarse),
        "lat_q": float(n_coarse),
        "cb": float(n_coarse),
    }
    for key in RAW_KEYS:
        mean, error = mc_mean_se([row[key] for row in samples])
        packed[f"{key}_raw"] = mean
        packed[f"{key}_se"] = error
        width = denoms[key]
        packed[f"{key}_norm"] = mean / width
        packed[f"{key}_norm_se"] = error / width if np.isfinite(error) else float("nan")
    for name in ("id_fine", "id_round_fine", "id_round_lat"):
        mean, error = mc_mean_se([row[name] for row in samples])
        packed[f"{name}_mean"] = mean
        packed[f"{name}_se"] = error
    packed["action_rel"] = float(max(row["action_rel"] for row in samples))
    return packed


def identity_ok(summary: dict, rel_floor: float = 1e-6, se_factor: float = 5.0) -> bool:
    """Paired cross-term means sit within sampling error. Latent split is algebraic."""
    for name, scale_key in (
        ("id_fine", "a_raw"),
        ("id_round_fine", "bc_raw"),
        ("id_round_lat", "cb_raw"),
    ):
        mean = float(summary[f"{name}_mean"])
        error = float(summary[f"{name}_se"])
        scale = abs(float(summary[scale_key])) + 1.0
        tolerance = rel_floor * scale
        if np.isfinite(error):
            tolerance = max(tolerance, se_factor * error)
        if not np.isfinite(mean) or abs(mean) > tolerance:
            return False
    return float(summary["action_rel"]) <= 1e-5
