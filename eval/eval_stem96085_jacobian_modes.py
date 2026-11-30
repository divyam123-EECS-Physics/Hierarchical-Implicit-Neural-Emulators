#!/usr/bin/env python3
"""Prediction-centered and consistency-centered Jacobians for stem 96085.

The DNS-centered run in eval_stem96085_gt_frames.py is not modified and its
files are not written. This script linearizes the same L=2 map at the saved
free-rollout inputs, and at those inputs after removing the coarse-fine
disagreement. Consecutive products use the same mode at the next rollout lead.
"""

from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

if "--worker" not in sys.argv:
    sys.argv.append("--worker")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

_REPO = Path(__file__).resolve().parents[1]
_EVAL = Path(__file__).resolve().parent
for _path in (_REPO, _EVAL):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import eval_jacobian_frame_sv as frame_sv
import eval_stem96085_gt_frames as gt
from coarse_lift_budget import step_fn_at
from coarse_lift_ops import D_dagger_numpy, D_numpy, LiftedBlocks, P_numpy, Q_numpy
from eval_jacobian_frame_spectrum import _t_full
from eval_long_horizon_cases import frame_path
from eval_trace_compare import SCALAR_KEYS, Operator, _record_stems, evaluate_index, load_setting_model
from feedback_trace import _evaluate_step, _rademacher
from l2_fd_jvp import L2Point, assert_l2
from spatial_trace_ops import (
    RAW_KEYS,
    _as_like,
    _both_u,
    _both_z,
    _flat_dot,
    aggregate_probes,
    identity_ok,
    spatial_probe,
)

CKPT = gt.CKPT
DATA = Path("/global/homes/d/divyam/TACSLAB/k5_data")
SAVED = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off/unstable/stem_96085")
BASE = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end")
ROOT = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_jacobian_modes")
DNS_DIR = gt.SAVE_DIR
DATA_ZIP = Path("/global/homes/d/divyam/stem96085_jacobian_modes_data.zip")
PLOT_ZIP = Path("/global/homes/d/divyam/stem96085_jacobian_modes_plots.zip")
IC_STEM = 96085
STRIDE = 5
NORM = 10.0
N_SAVED = 62336
N_TOTAL = 77336
FACTOR = 8
LEADS = (
    50000,
    56126,
    56127,
    57742,
    59356,
    60971,
    62586,
    64200,
    65814,
    65815,
    65816,
    67000,
    71000,
    75000,
    77336,
)
SLICES = (
    (50000, 56126, 56127, 57742),
    (59356, 60971, 62586, 64200),
    (65814, 65815, 65816, 67000),
    (71000, 75000, 77336),
)
MODES = ("prediction", "consistency")
COMPARE_LEADS = (50000, 56126, 56127, 65814, 65815, 65816, 67000, 71000, 75000)
COARSE_OPS = ("DAD", "CD", "DB_I", "DB_next_CD")
CHAIN = 4
SV_TAGS = gt.SV_TAGS


def stem_of(lead: int) -> int:
    return IC_STEM + STRIDE * int(lead)


def _done(path: Path) -> bool:
    if not path.is_file():
        return False
    with np.load(path) as stored:
        return "complete" in stored.files and int(np.asarray(stored["complete"]).reshape(-1)[0]) == 1


def _save(path: Path, **payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload["complete"] = np.int64(1)
    np.savez_compressed(path, **payload)


class Rollout:
    def __init__(self) -> None:
        self.high_s = np.load(SAVED / "pred_high.npy", mmap_mode="r")
        self.coarse_s = np.load(SAVED / "pred_coarse0.npy", mmap_mode="r")
        self.high_t = np.load(BASE / "pred_high_tail.npy", mmap_mode="r")
        self.coarse_t = np.load(BASE / "pred_coarse0_tail.npy", mmap_mode="r")
        with np.load(BASE / "error_cosines" / "series.npz") as stored:
            self.e_stored = np.asarray(stored["e_norm"], dtype=np.float64)
            self.eta_stored = np.asarray(stored["eta_norm"], dtype=np.float64)
        self._dns: dict[int, np.ndarray] = {}

    def _field(self, saved, tail, lead: int) -> np.ndarray:
        if lead < 1 or lead > N_TOTAL:
            raise ValueError(f"lead {lead} is outside 1..{N_TOTAL}")
        if lead <= N_SAVED:
            return np.asarray(saved[lead - 1, 0], dtype=np.float64)
        return np.asarray(tail[lead - N_SAVED - 1, 0], dtype=np.float64)

    def high(self, lead: int) -> np.ndarray:
        return self._field(self.high_s, self.high_t, lead)

    def coarse(self, lead: int) -> np.ndarray:
        """pred_coarse[lead-1] is z-hat at lead+1."""
        return self._field(self.coarse_s, self.coarse_t, lead)

    def dns(self, stem: int) -> np.ndarray:
        cached = self._dns.get(stem)
        if cached is None:
            path = frame_path(DATA, stem)
            cached = np.asarray(scipy.io.loadmat(path)["Omega"], dtype=np.float64)
            self._dns[stem] = cached
        return cached


def _tensor(array: np.ndarray, device, dtype) -> torch.Tensor:
    return (
        torch.from_numpy(np.ascontiguousarray(array, dtype=np.float64))
        .to(device=device, dtype=dtype)
        .unsqueeze(0)
        .unsqueeze(0)
    )


def _pool(field: np.ndarray) -> np.ndarray:
    return D_numpy(np.asarray(field, dtype=np.float64), FACTOR)


def snapshot(roll: Rollout, mode: str, lead: int, device, dtype) -> dict:
    """Inputs, probes, and the correction identity at one rollout lead."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode}")
    stem = stem_of(lead)
    u_hat = roll.high(lead)
    z_future = roll.coarse(lead)
    z_now = roll.coarse(lead - 1)
    disagreement = _pool(u_hat) - z_now
    corrected = u_hat - D_dagger_numpy(disagreement, FACTOR)
    pooled = _pool(corrected)
    correction_rel = float(np.linalg.norm(pooled - z_now) / max(np.linalg.norm(z_now), 1e-30))
    q_gap = Q_numpy(corrected, FACTOR) - Q_numpy(u_hat, FACTOR)
    q_scale = max(float(np.linalg.norm(Q_numpy(u_hat, FACTOR))), 1e-30)
    q_rel = float(np.linalg.norm(q_gap) / q_scale)
    if correction_rel > 1e-4 or q_rel > 1e-4:
        raise RuntimeError(
            f"lead {lead} correction failed: D rel {correction_rel:.3e}, Q rel {q_rel:.3e}"
        )
    truth = roll.dns(stem) / NORM
    truth_next = roll.dns(stem + STRIDE) / NORM
    error = u_hat - truth
    latent_error = z_future - _pool(truth_next)
    e_norm = float(np.linalg.norm(error) * NORM)
    eta_norm = float(np.linalg.norm(latent_error) * NORM)
    e_rel = abs(e_norm - float(roll.e_stored[lead])) / max(float(roll.e_stored[lead]), 1e-6)
    eta_rel = abs(eta_norm - float(roll.eta_stored[lead])) / max(float(roll.eta_stored[lead]), 1e-6)
    if e_rel > 1e-3 or eta_rel > 1e-3:
        raise RuntimeError(f"lead {lead} series mismatch: e rel {e_rel:.3e}, eta rel {eta_rel:.3e}")
    fine_input = corrected if mode == "consistency" else u_hat
    point = L2Point(
        u=_tensor(fine_input, device, dtype),
        z=_tensor(z_future, device, dtype),
        t=torch.ones(1, device=device, dtype=dtype),
        u_next=_tensor(truth_next, device, dtype),
        z_next=_tensor(_pool(roll.dns(stem + 2 * STRIDE) / NORM), device, dtype),
        stems=(stem, stem + STRIDE, stem + 2 * STRIDE),
    )
    return {
        "point": point,
        "stem": stem,
        "e_model": error.reshape(-1),
        "eta_model": latent_error.reshape(-1),
        "e_phys": (error * NORM).reshape(error.shape[-2:]),
        "d_model": disagreement.reshape(-1),
        "d_phys": (disagreement * NORM).reshape(disagreement.shape[-2:]),
        "e_norm": e_norm,
        "eta_norm": eta_norm,
        "d_norm": float(np.linalg.norm(disagreement) * NORM),
        "e_rel": e_rel,
        "eta_rel": eta_rel,
        "correction_rel": correction_rel,
        "q_rel": q_rel,
    }


def _levels_forward(ema, point: L2Point):
    dtype = next(ema.parameters()).dtype
    levels = {"U": point.u.detach().to(dtype), "Z1": point.z.detach().to(dtype)}
    t = _t_full(type("M", (), {"num_coarse": 1})(), levels["U"])

    def forward(merged):
        high, coarses = ema(merged["U"], [merged["Z1"]], t)
        return {"U": high, "Z1": coarses[0]}

    return levels, forward


def _block_ops(ema, point: L2Point):
    levels, forward = _levels_forward(ema, point)
    allowed = ("U", "Z1")
    out = {}
    for tag, inputs, outputs in (
        ("A", ("U",), ("U",)),
        ("B", ("Z1",), ("U",)),
        ("C", ("U",), ("Z1",)),
        ("K", ("Z1",), ("Z1",)),
    ):
        matvec, rmatvec, n_in, n_out = frame_sv.operators(
            ema, levels, allowed, inputs, outputs, forward
        )
        out[tag] = (matvec, rmatvec, n_in, n_out)
    return out


def _square_eigs(blocks, tag: str, lead: int) -> dict:
    matvec, _rmatvec, n_in, n_out = blocks[tag]
    if n_in != n_out:
        raise RuntimeError(f"{tag} is {n_in} -> {n_out}")
    spec = gt._spectrum_k(matvec, n_in, lead)
    values, residual = gt._pad(spec["eigenvalues"], spec["residual"], gt.K_SPEC)
    return {
        "eigenvalues": np.asarray(values, dtype=np.complex128),
        "residual": residual,
        "converged": np.asarray(spec["converged"]),
        "k_returned": np.asarray(spec["k_returned"], dtype=np.int64),
    }


def _sv_one(matvec, rmatvec, n_out: int, n_in: int, lead: int) -> tuple[np.ndarray, np.ndarray, bool]:
    spec = gt._sv_k(matvec, rmatvec, n_out, n_in, lead)
    values, residual = gt._pad(spec["singular_values"], spec["residual"], gt.K_SPEC)
    return np.asarray(values, dtype=np.float64), residual, bool(spec["converged"])


def _compose_coarse(now: dict, nxt: dict | None):
    """Model-space matvecs of DAD+, CD+, DB-I, and the consecutive product."""
    r2 = float(FACTOR * FACTOR)
    a_mv, a_rm, _, _ = now["A"]
    b_mv, b_rm, _, _ = now["B"]
    c_mv, c_rm, _, _ = now["C"]

    def dag(coarse: np.ndarray) -> np.ndarray:
        return np.repeat(np.repeat(coarse.reshape(32, 32), FACTOR, axis=0), FACTOR, axis=1).reshape(-1)

    def pool(fine: np.ndarray) -> np.ndarray:
        return D_numpy(fine.reshape(256, 256), FACTOR).reshape(-1)

    def as32(vector: np.ndarray) -> np.ndarray:
        return np.asarray(vector, dtype=np.float32).reshape(-1)

    def dad_mv(w):
        return pool(a_mv(as32(dag(w)))).astype(np.float32)

    def dad_rm(y):
        return (r2 * pool(a_rm(as32(dag(y) / r2)))).astype(np.float32)

    def cd_mv(w):
        return as32(c_mv(as32(dag(w))))

    def cd_rm(y):
        return (r2 * pool(c_rm(as32(y)))).astype(np.float32)

    def db_mv(w):
        return (pool(b_mv(as32(w))) - as32(w)).astype(np.float32)

    def db_rm(y):
        return (b_rm(as32(dag(y) / r2)) - as32(y)).astype(np.float32)

    ops = {
        "DAD": (dad_mv, dad_rm),
        "CD": (cd_mv, cd_rm),
        "DB_I": (db_mv, db_rm),
    }
    if nxt is None:
        ops["DB_next_CD"] = None
    else:
        b2_mv, b2_rm, _, _ = nxt["B"]

        def db2_mv(w):
            return (pool(b2_mv(as32(w))) - as32(w)).astype(np.float32)

        def db2_rm(y):
            return (b2_rm(as32(dag(y) / r2)) - as32(y)).astype(np.float32)

        def prod_mv(w):
            return db2_mv(cd_mv(w))

        def prod_rm(y):
            return cd_rm(db2_rm(y))

        ops["DB_next_CD"] = (prod_mv, prod_rm)
    return ops


def _nan_spec() -> dict:
    return {
        "eigenvalues": np.full(gt.K_SPEC, np.nan + 0j, dtype=np.complex128),
        "e_residual": np.full(gt.K_SPEC, np.nan),
        "e_converged": np.asarray(False),
        "singular_values": np.full(gt.K_SPEC, np.nan),
        "s_residual": np.full(gt.K_SPEC, np.nan),
        "s_converged": np.asarray(False),
        "image": np.full((32, 32), np.nan),
        "image_norm": np.float64(np.nan),
    }


def compute_lead(roll: Rollout, mode: str, lead: int, device) -> None:
    part = ROOT / mode / "parts"
    targets = {
        "checks": part / f"lead_{lead}_checks.npz",
        "eigs": part / f"lead_{lead}_eigs.npz",
        "eigs_zz": part / f"lead_{lead}_eigs_zz.npz",
        "sv": part / f"lead_{lead}_sv.npz",
        "sv_uu": part / f"lead_{lead}_sv_uu.npz",
        "traces": part / f"lead_{lead}_traces.npz",
        "consistency": part / f"lead_{lead}_consistency.npz",
    }
    if all(_done(path) for path in targets.values()):
        print(f"[{mode}] skip lead {lead}", flush=True)
        return
    state = snapshot(roll, mode, lead, device, torch.float64)
    print(
        f"[{mode}] lead {lead} e rel {state['e_rel']:.3e} eta rel {state['eta_rel']:.3e} "
        f"correction rel {state['correction_rel']:.3e}",
        flush=True,
    )
    if not _done(targets["checks"]):
        _save(
            targets["checks"],
            lead=np.int64(lead),
            stem=np.int64(state["stem"]),
            mode=np.asarray(mode),
            e_norm=np.float64(state["e_norm"]),
            eta_norm=np.float64(state["eta_norm"]),
            d_norm=np.float64(state["d_norm"]),
            e_rel=np.float64(state["e_rel"]),
            eta_rel=np.float64(state["eta_rel"]),
            correction_rel=np.float64(state["correction_rel"]),
            q_rel=np.float64(state["q_rel"]),
        )
    family = frame_sv.peek_family(CKPT)
    if family != "plus":
        raise RuntimeError(f"{CKPT} is {family}, expected FutureINNPlus")
    model32, ema32 = frame_sv.load_plus(CKPT, device)
    allowed = ("U",) + tuple(f"Z{i + 1}" for i in range(int(model32.num_coarse)))
    if allowed != ("U", "Z1"):
        raise RuntimeError(f"expected one coarse level, got {allowed}")
    point32 = snapshot(roll, mode, lead, device, next(ema32.parameters()).dtype)["point"]
    blocks = _block_ops(ema32, point32)
    successor = None
    if lead < N_TOTAL:
        nxt = snapshot(roll, mode, lead + 1, device, next(ema32.parameters()).dtype)
        successor = _block_ops(ema32, nxt["point"])
    if not _done(targets["eigs"]):
        spec = _square_eigs(blocks, "A", lead)
        _save(targets["eigs"], lead=np.int64(lead), stem=np.int64(state["stem"]), tag=np.asarray("U-U"), **spec)
    if not _done(targets["eigs_zz"]):
        spec = _square_eigs(blocks, "K", lead)
        _save(
            targets["eigs_zz"],
            lead=np.int64(lead),
            stem=np.int64(state["stem"]),
            tag=np.asarray("Z1-Z1"),
            **spec,
        )
    if not _done(targets["sv"]):
        payload = {"lead": np.int64(lead), "stem": np.int64(state["stem"])}
        for tag, _name, _label in SV_TAGS:
            key = {"Z1-U": "B", "U-Z1": "C", "Z1-Z1": "K"}[tag]
            matvec, rmatvec, n_in, n_out = blocks[key]
            values, residual, converged = _sv_one(matvec, rmatvec, n_out, n_in, lead)
            slug = tag.replace("-", "_")
            payload[f"{slug}_values"] = values
            payload[f"{slug}_residual"] = residual
            payload[f"{slug}_converged"] = np.asarray(converged)
        _save(targets["sv"], **payload)
    if not _done(targets["sv_uu"]):
        matvec, rmatvec, n_in, n_out = blocks["A"]
        values, residual, converged = _sv_one(matvec, rmatvec, n_out, n_in, lead)
        _save(
            targets["sv_uu"],
            lead=np.int64(lead),
            stem=np.int64(state["stem"]),
            values=values,
            residual=residual,
            converged=np.asarray(converged),
        )
    if not _done(targets["consistency"]):
        composed = _compose_coarse(blocks, successor)
        payload = {
            "lead": np.int64(lead),
            "stem": np.int64(state["stem"]),
            "mode": np.asarray(mode),
            "d_norm": np.float64(state["d_norm"]),
        }
        direction = np.asarray(state["d_model"], dtype=np.float32).reshape(-1)
        for name in COARSE_OPS:
            pair = composed[name]
            if pair is None:
                empty = _nan_spec()
                for key, value in empty.items():
                    payload[f"{name}_{key}"] = value
                continue
            matvec, rmatvec = pair
            eig = _square_eigs({"op": (matvec, rmatvec, 1024, 1024)}, "op", lead + 17)
            values, residual, converged = _sv_one(matvec, rmatvec, 1024, 1024, lead + 19)
            image = np.asarray(matvec(direction), dtype=np.float64).reshape(32, 32)
            payload[f"{name}_eigenvalues"] = eig["eigenvalues"]
            payload[f"{name}_e_residual"] = eig["residual"]
            payload[f"{name}_e_converged"] = eig["converged"]
            payload[f"{name}_singular_values"] = values
            payload[f"{name}_s_residual"] = residual
            payload[f"{name}_s_converged"] = np.asarray(converged)
            payload[f"{name}_image"] = image
            payload[f"{name}_image_norm"] = np.float64(np.linalg.norm(image) * NORM)
        _save(targets["consistency"], **payload)
    del model32, ema32, blocks, successor
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not _done(targets["traces"]):
        _write_traces(roll, mode, lead, device, state)
    print(f"[{mode}] lead {lead} complete", flush=True)


def _chain(roll: Rollout, mode: str, lead: int, device, dtype) -> tuple[list[L2Point], list[dict]]:
    points = []
    states = []
    for offset in range(CHAIN):
        nxt = lead + offset
        if nxt > N_TOTAL:
            break
        state = snapshot(roll, mode, nxt, device, dtype)
        points.append(state["point"])
        states.append(state)
    return points, states


def _operators_from_points(ema, model, points: list[L2Point]) -> list[Operator]:
    operators = []
    side = int(points[0].u.shape[-1])
    factor = int(model.ds_factors[0])
    for point in points:
        operator = Operator(ema, 2, point, point.u.device, point.u.dtype, NORM, point.u, side, factor)
        operators.append(operator)
    stems = [int(point.stems[0]) for point in points]
    stems.extend([stems[-1] + STRIDE, stems[-1] + 2 * STRIDE])
    _record_stems(operators, stems)
    return operators


def _single_spatial(op: LiftedBlocks, stem: int) -> dict:
    fine_rng = np.random.default_rng(gt.SEED + int(stem) + 10007)
    latent_rng = np.random.default_rng(gt.SEED + int(stem) + 20011)
    samples = []
    fine_shape = op.point.u.shape[-2:]
    coarse_shape = op.point.z.shape[-2:]
    for _index in range(gt.N_PROBES):
        fine = fine_rng.choice(np.asarray([-1.0, 1.0]), size=fine_shape).astype(np.float64)
        latent = latent_rng.choice(np.asarray([-1.0, 1.0]), size=coarse_shape).astype(np.float64)
        fine_t = _as_like(fine, op.point.u)
        latent_t = _as_like(latent, op.point.z)
        projected = op.P(fine_t)
        within = op.Q(fine_t)
        fine_p, _coarse_p = _both_u(op, projected)
        fine_q, _coarse_q = _both_u(op, within)
        response, self_latent = _both_z(op, latent_t)
        _unused, from_lift = _both_u(op, op.D_dagger(latent_t))
        row = {key: float("nan") for key in RAW_KEYS}
        row.update(
            {
                "pap": _flat_dot(projected, fine_p),
                "qaq": _flat_dot(within, fine_q),
                "a": _flat_dot(fine_t, fine_p + fine_q),
                "k": _flat_dot(latent_t, self_latent),
                "db": _flat_dot(latent_t, op.D(response)),
                "cd": _flat_dot(latent_t, from_lift),
                "id_fine": float("nan"),
                "id_round_fine": float("nan"),
                "id_round_lat": float("nan"),
                "action_rel": 0.0,
            }
        )
        samples.append(row)
    summary = aggregate_probes(samples, op.n_fine, op.n_coarse)
    summary["identity_ok"] = float("nan")
    summary["N"] = float(op.n_fine)
    summary["M"] = float(op.n_coarse)
    return summary


def _write_traces(roll: Rollout, mode: str, lead: int, device, state: dict) -> None:
    spec = {"level": 2, "checkpoint": CKPT, "eval_dir": gt.EVAL_DIR, "fkx": 5, "label": "L=2 · k_f=5"}
    model, ema = load_setting_model(spec, device, torch.float64)
    assert_l2(model)
    points, states = _chain(roll, mode, lead, device, torch.float64)
    operators = _operators_from_points(ema, model, points)
    e_next = states[1]["e_model"] if len(states) > 1 else None
    eta_next = states[1]["eta_model"] if len(states) > 1 else None
    category = evaluate_index(
        operators,
        0,
        gt.N_PROBES,
        gt.SEED + int(state["stem"]),
        list(gt.HORIZONS),
        state["e_model"],
        state["eta_model"],
        e_next,
        eta_next,
        NORM,
    )
    category["eps_u_norm"] = state["e_norm"]
    category["eps_z_norm"] = state["eta_norm"]
    category["e_norm"] = state["e_norm"]
    category["eta_norm"] = state["eta_norm"]
    category["I_norm"] = 0.0
    category["R_value"] = state["e_norm"]
    category["rho_norm"] = state["e_norm"]
    factor = int(model.ds_factors[0])
    lifted = [LiftedBlocks(step_fn_at(ema, point), point, factor, NORM) for point in points]
    if len(lifted) > 1:
        fine_rng = np.random.default_rng(gt.SEED + int(state["stem"]) + 10007)
        latent_rng = np.random.default_rng(gt.SEED + int(state["stem"]) + 20011)
        samples = []
        for probe_index in range(gt.N_PROBES):
            fine = fine_rng.choice(np.asarray([-1.0, 1.0]), size=lifted[0].point.u.shape[-2:]).astype(np.float64)
            latent = latent_rng.choice(np.asarray([-1.0, 1.0]), size=lifted[0].point.z.shape[-2:]).astype(np.float64)
            samples.append(spatial_probe(lifted[0], lifted[1], fine, latent, check_actions=probe_index == 0))
        spatial = aggregate_probes(samples, lifted[0].n_fine, lifted[0].n_coarse)
        spatial["identity_ok"] = float(identity_ok(spatial))
        spatial["N"] = float(lifted[0].n_fine)
        spatial["M"] = float(lifted[0].n_coarse)
        fine_rng = np.random.default_rng(gt.SEED + 30013)
        latent_rng = np.random.default_rng(gt.SEED + 40017)
        probes = [_rademacher(points[0].u.shape[-2:], fine_rng) for _ in range(gt.N_PROBES)]
        latent_probes = [_rademacher(points[0].z.shape[-2:], latent_rng) for _ in range(gt.N_PROBES)]
        feedback = _evaluate_step(
            lifted,
            [state["e_phys"], np.zeros_like(state["e_phys"])],
            0,
            probes,
            latent_probes,
            None,
            np.zeros_like(state["e_phys"]),
            NORM,
            device,
        )
        feedback = {key: value for key, value in feedback.items() if not key.endswith("_probes")}
    else:
        spatial = _single_spatial(lifted[0], state["stem"])
        feedback = {
            "tau_a": np.nan,
            "tau_b": np.nan,
            "tau_loop": np.nan,
            "delta_loop": np.nan,
            "rms_lift": np.nan,
            "rms_revise": np.nan,
            "rms_loop": np.nan,
            "cos_lift_revise": np.nan,
            "cos_lift_loop": np.nan,
        }
    payload = {
        "lead": np.int64(lead),
        "stem": np.int64(state["stem"]),
        "mode": np.asarray(mode),
        "spatial_identity_ok": np.float64(spatial["identity_ok"]),
        "cat_memory_frozen": np.asarray(category["memory_frozen"], dtype=np.float64),
        "cat_memory_varying": np.asarray(category["memory_varying"], dtype=np.float64),
    }
    for key in SCALAR_KEYS:
        value = category.get(key, np.nan)
        if np.ndim(value) == 0:
            payload[f"cat_{key}"] = np.float64(value)
    for key, value in spatial.items():
        if np.ndim(value) == 0:
            payload[f"sp_{key}"] = np.float64(value)
    for key, value in feedback.items():
        if np.ndim(value) == 0:
            payload[f"fb_{key}"] = np.float64(value)
    _save(ROOT / mode / "parts" / f"lead_{lead}_traces.npz", **payload)
    del model, ema
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _rows(mode: str, suffix: str) -> list[dict]:
    rows = []
    for lead in LEADS:
        path = ROOT / mode / "parts" / f"lead_{lead}_{suffix}.npz"
        if not _done(path):
            raise RuntimeError(f"missing {path}")
        with np.load(path) as stored:
            rows.append({key: stored[key] for key in stored.files})
    return rows


def stack_mode(mode: str) -> None:
    out = ROOT / mode
    out.mkdir(parents=True, exist_ok=True)
    leads = np.asarray(LEADS, dtype=np.int64)
    stems = np.asarray([stem_of(lead) for lead in LEADS], dtype=np.int64)
    eigs = _rows(mode, "eigs")
    np.savez_compressed(
        out / "eigs.npz",
        leads=leads,
        stems=stems,
        mode=np.asarray(mode),
        tag=np.asarray("U-U"),
        eigenvalues=np.stack([row["eigenvalues"] for row in eigs]),
        residual=np.stack([row["residual"] for row in eigs]),
        converged=np.asarray([bool(np.asarray(row["converged"]).reshape(-1)[0]) for row in eigs]),
    )
    eigs_zz = _rows(mode, "eigs_zz")
    np.savez_compressed(
        out / "eigs_zz.npz",
        leads=leads,
        stems=stems,
        mode=np.asarray(mode),
        tag=np.asarray("Z1-Z1"),
        eigenvalues=np.stack([row["eigenvalues"] for row in eigs_zz]),
        residual=np.stack([row["residual"] for row in eigs_zz]),
        converged=np.asarray([bool(np.asarray(row["converged"]).reshape(-1)[0]) for row in eigs_zz]),
    )
    sv = _rows(mode, "sv")
    for tag, name, _label in SV_TAGS:
        slug = tag.replace("-", "_")
        np.savez_compressed(
            out / name,
            leads=leads,
            stems=stems,
            mode=np.asarray(mode),
            tag=np.asarray(tag),
            singular_values=np.stack([row[f"{slug}_values"] for row in sv]),
            residual=np.stack([row[f"{slug}_residual"] for row in sv]),
            converged=np.asarray([bool(np.asarray(row[f"{slug}_converged"]).reshape(-1)[0]) for row in sv]),
        )
    sv_uu = _rows(mode, "sv_uu")
    np.savez_compressed(
        out / "sv_uu.npz",
        leads=leads,
        stems=stems,
        mode=np.asarray(mode),
        singular_values=np.stack([row["values"] for row in sv_uu]),
        residual=np.stack([row["residual"] for row in sv_uu]),
        converged=np.asarray([bool(np.asarray(row["converged"]).reshape(-1)[0]) for row in sv_uu]),
    )
    traces = _rows(mode, "traces")
    payload = {"leads": leads, "stems": stems, "mode": np.asarray(mode)}
    keys = sorted({key for row in traces for key in row if key not in {"complete", "lead", "stem", "mode"}})
    for key in keys:
        samples = []
        for row in traces:
            if key in row:
                samples.append(np.asarray(row[key]))
            else:
                ref = next(np.asarray(item[key]) for item in traces if key in item)
                samples.append(np.full_like(ref, np.nan, dtype=np.float64))
        payload[key] = np.stack(samples)
    np.savez_compressed(out / "traces.npz", **payload)
    consist = _rows(mode, "consistency")
    body = {"leads": leads, "stems": stems, "mode": np.asarray(mode)}
    keys = sorted({key for row in consist for key in row if key not in {"complete", "lead", "stem", "mode"}})
    for key in keys:
        samples = []
        for row in consist:
            if key in row:
                samples.append(np.asarray(row[key]))
            else:
                ref = next(np.asarray(item[key]) for item in consist if key in item)
                samples.append(np.full_like(ref, np.nan, dtype=np.result_type(ref, np.float64)))
        body[key] = np.stack(samples)
    np.savez_compressed(out / "consistency_ops.npz", **body)
    checks = _rows(mode, "checks")
    np.savez_compressed(
        out / "checks.npz",
        leads=leads,
        stems=stems,
        mode=np.asarray(mode),
        e_norm=np.asarray([float(row["e_norm"]) for row in checks]),
        eta_norm=np.asarray([float(row["eta_norm"]) for row in checks]),
        d_norm=np.asarray([float(row["d_norm"]) for row in checks]),
        e_rel=np.asarray([float(row["e_rel"]) for row in checks]),
        eta_rel=np.asarray([float(row["eta_rel"]) for row in checks]),
        correction_rel=np.asarray([float(row["correction_rel"]) for row in checks]),
        q_rel=np.asarray([float(row["q_rel"]) for row in checks]),
    )
    print(f"[stack] {mode}", flush=True)


def _lead_axis(ax, leads) -> np.ndarray:
    leads = np.asarray(leads, dtype=np.int64)
    x = np.arange(len(leads), dtype=float)
    inside = (leads >= 56127) & (leads <= 65815)
    if np.any(inside):
        ax.axvspan(float(x[inside][0]) - 0.45, float(x[inside][-1]) + 0.45, color="0.75", alpha=0.35, zorder=0)
    for mark, color in ((56127, "C3"), (65815, "C2")):
        hits = np.flatnonzero(leads == mark)
        if hits.size:
            ax.axvline(float(x[hits[0]]), color=color, lw=1.2, zorder=1)
    ax.set_xlim(-0.65, len(leads) - 0.35)
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(lead)) for lead in leads], rotation=40, ha="right")
    ax.set_xlabel("rollout lead")
    return x


def _spectrum_panel(path: Path, leads, values, title: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    x = _lead_axis(ax, leads)
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    colors = plt.get_cmap("plasma_r")(np.linspace(0.15, 0.85, values.shape[1]))
    for rank in range(values.shape[1]):
        ax.plot(x, values[:, rank], marker="o", ms=4, lw=1.0, color=colors[rank], label=f"rank {rank + 1}")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _scalar_panel(path: Path, leads, values, title: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    x = _lead_axis(ax, leads)
    ax.plot(x, np.asarray(values, dtype=np.float64), marker="o", ms=4, lw=1.1, color="C0")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_mode(mode: str) -> None:
    out = ROOT / mode / "plots"
    out.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / mode / "eigs.npz") as stored:
        leads = stored["leads"]
        _spectrum_panel(out / "eigs_A.png", leads, np.abs(stored["eigenvalues"]), f"{mode}: A eigenvalues", r"$|\lambda|$")
    with np.load(ROOT / mode / "eigs_zz.npz") as stored:
        _spectrum_panel(out / "eigs_K.png", leads, np.abs(stored["eigenvalues"]), f"{mode}: K eigenvalues", r"$|\lambda|$")
    for name, label in (
        ("sv_uu.npz", r"$A$"),
        ("sv_zu.npz", r"$B$"),
        ("sv_uz.npz", r"$C$"),
        ("sv_zz.npz", r"$K$"),
    ):
        with np.load(ROOT / mode / name) as stored:
            _spectrum_panel(
                out / name.replace(".npz", ".png"),
                stored["leads"],
                stored["singular_values"],
                f"{mode}: {label} singular values",
                "singular value",
            )
    with np.load(ROOT / mode / "traces.npz") as stored:
        leads = stored["leads"]
        for key, _short, expression in list(gt.CAT_PLOTS) + list(gt.SP_PLOTS) + list(gt.FB_PLOTS):
            prefix = "cat_" if key in {item[0] for item in gt.CAT_PLOTS} else "sp_" if key in {item[0] for item in gt.SP_PLOTS} else "fb_"
            # CAT/SP/FB keys are stored with their prefix already when the source key has no prefix.
            candidates = (f"cat_{key}", f"sp_{key}", f"fb_{key}", key)
            found = next((name for name in candidates if name in stored.files), None)
            if found is None:
                continue
            values = np.asarray(stored[found], dtype=np.float64)
            if values.ndim > 1:
                continue
            _scalar_panel(out / f"{found}.png", leads, values, f"{mode}: {expression}", expression)
    with np.load(ROOT / mode / "consistency_ops.npz") as stored:
        leads = stored["leads"]
        labels = {
            "DAD": r"$DAD^{+}$",
            "CD": r"$CD^{+}$",
            "DB_I": r"$DB-I_M$",
            "DB_next_CD": r"$(DB_{n+1}-I_M)C_n D^{+}$",
        }
        for name in COARSE_OPS:
            label = labels[name]
            _spectrum_panel(
                out / f"{name}_eigs.png",
                leads,
                np.abs(stored[f"{name}_eigenvalues"]),
                f"{mode}: {label} eigenvalues",
                r"$|\lambda|$",
            )
            _spectrum_panel(
                out / f"{name}_sv.png",
                leads,
                stored[f"{name}_singular_values"],
                f"{mode}: {label} singular values",
                "singular value",
            )
            _scalar_panel(
                out / f"{name}_image_norm.png",
                leads,
                stored[f"{name}_image_norm"],
                f"{mode}: {label} applied to $d_n$",
                r"$\|op\, d_n\|$",
            )
    print(f"[plot] {mode} {out}", flush=True)


def _match(stored_leads, values, wanted) -> np.ndarray:
    leads = np.asarray(stored_leads, dtype=np.int64)
    values = np.asarray(values)
    rows = []
    for lead in wanted:
        hits = np.flatnonzero(leads == lead)
        if hits.size != 1:
            raise RuntimeError(f"lead {lead} missing from comparison source")
        rows.append(values[int(hits[0])])
    return np.stack(rows)


def plot_compare() -> None:
    out = ROOT / "compare"
    out.mkdir(parents=True, exist_ok=True)
    wanted = np.asarray(COMPARE_LEADS, dtype=np.int64)
    jobs = (
        ("eigs_uu.npz", "eigs.npz", "eigenvalues", "abs", "A eigenvalues"),
        ("eigs_zz.npz", "eigs_zz.npz", "eigenvalues", "abs", "K eigenvalues"),
        ("sv_uu.npz", "sv_uu.npz", "singular_values", "plain", "A singular values"),
        ("sv_zu.npz", "sv_zu.npz", "singular_values", "plain", "B singular values"),
        ("sv_uz.npz", "sv_uz.npz", "singular_values", "plain", "C singular values"),
        ("sv_zz.npz", "sv_zz.npz", "singular_values", "plain", "K singular values"),
    )
    for dns_name, mode_name, key, kind, title in jobs:
        with np.load(DNS_DIR / dns_name) as dns, np.load(ROOT / "prediction" / mode_name) as pred, np.load(
            ROOT / "consistency" / mode_name
        ) as cons:
            series = []
            for stored in (dns, pred, cons):
                values = stored[key]
                if kind == "abs":
                    values = np.abs(values)
                series.append(_match(stored["leads"], values, wanted))
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), sharey=True)
        for ax, values, label in zip(axes, series, ("DNS", "prediction", "consistency")):
            _lead_axis(ax, wanted)
            x = np.arange(len(wanted), dtype=float)
            values = np.asarray(values, dtype=np.float64)
            if values.ndim == 1:
                values = values[:, None]
            for rank in range(values.shape[1]):
                ax.plot(x, values[:, rank], marker="o", ms=3, lw=0.9)
            ax.set_title(label)
        axes[0].set_ylabel(title)
        fig.suptitle(f"stem 96085 matched leads: {title}")
        fig.savefig(out / f"compare_{dns_name.replace('.npz', '')}.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
    with np.load(DNS_DIR / "traces.npz") as dns, np.load(ROOT / "prediction" / "traces.npz") as pred, np.load(
        ROOT / "consistency" / "traces.npz"
    ) as cons:
        names = [
            name
            for name in dns.files
            if name in pred.files and name in cons.files and np.asarray(dns[name]).ndim == 1
        ]
        expressions = {f"{prefix}_{key}": expression for prefix, rows in (("cat", gt.CAT_PLOTS), ("sp", gt.SP_PLOTS), ("fb", gt.FB_PLOTS)) for key, _short, expression in rows}
        for name in names:
            series = [
                _match(dns["leads"], dns[name], wanted),
                _match(pred["leads"], pred[name], wanted),
                _match(cons["leads"], cons[name], wanted),
            ]
            fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), sharey=True)
            for ax, values, label in zip(axes, series, ("DNS", "prediction", "consistency")):
                _lead_axis(ax, wanted)
                ax.plot(np.arange(len(wanted), dtype=float), np.asarray(values, dtype=np.float64), marker="o", ms=3, lw=0.9)
            title = expressions.get(name, name)
            axes[0].set_ylabel(title)
            fig.suptitle(f"stem 96085 matched leads: {title}")
            fig.savefig(out / f"compare_{name}.png", dpi=140, bbox_inches="tight")
            plt.close(fig)
    print(f"[plot] compare {out}", flush=True)


def write_zips() -> None:
    with zipfile.ZipFile(DATA_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for mode in MODES:
            folder = ROOT / mode
            for path in sorted(folder.glob("*.npz")):
                archive.write(path, f"{mode}/{path.name}")
            for path in sorted((folder / "parts").glob("*.npz")):
                archive.write(path, f"{mode}/parts/{path.name}")
    with zipfile.ZipFile(PLOT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.glob("*/*.png")) + sorted(ROOT.glob("*/*/*.png")):
            archive.write(path, str(path.relative_to(ROOT)))
    print(f"[zip] {DATA_ZIP} {PLOT_ZIP}", flush=True)


def selected_leads(args) -> tuple[int, ...]:
    if args.leads:
        chosen = tuple(int(piece) for piece in args.leads.split(",") if piece.strip())
    elif args.slot is not None:
        chosen = SLICES[args.slot]
    else:
        chosen = LEADS
    if not chosen or any(lead not in LEADS for lead in chosen):
        raise ValueError(f"leads must be a subset of {LEADS}")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--slot", type=int, choices=(0, 1, 2, 3))
    parser.add_argument("--leads", default="")
    parser.add_argument("--part", choices=("check", "compute", "stack", "plot", "finish"), default="compute")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.part in {"check", "compute"}:
        if args.mode is None:
            raise ValueError("--mode is required")
        roll = Rollout()
        leads = selected_leads(args)
        if args.part == "check":
            for lead in leads:
                state = snapshot(roll, args.mode, lead, torch.device("cpu"), torch.float64)
                print(
                    f"[check] {args.mode} lead {lead} e rel {state['e_rel']:.3e} "
                    f"eta rel {state['eta_rel']:.3e} correction rel {state['correction_rel']:.3e}",
                    flush=True,
                )
            return
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("cuda requested but unavailable")
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        print(f"[start] mode={args.mode} leads={list(leads)} device={device}", flush=True)
        for lead in leads:
            started = time.time()
            compute_lead(roll, args.mode, lead, device)
            print(f"[done] mode={args.mode} lead={lead} seconds={time.time() - started:.1f}", flush=True)
        return
    if args.part in {"stack", "finish"}:
        for mode in MODES:
            stack_mode(mode)
    if args.part in {"plot", "finish"}:
        for mode in MODES:
            plot_mode(mode)
        plot_compare()
    if args.part == "finish":
        write_zips()
    print("STEM96085_JACOBIAN_MODES_DONE", flush=True)


if __name__ == "__main__":
    main()
