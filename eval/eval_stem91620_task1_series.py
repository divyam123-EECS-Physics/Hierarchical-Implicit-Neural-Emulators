#!/usr/bin/env python3
"""Proxy Task 1 error and cosine series for the saved stem-91620 rollout.

No Hutchinson traces and no physical tangent. D Phi' is D. Free-rollout
errors come from the saved 62,336-step memmap. Teacher-forced residuals and
the Jacobian actions that the cosine panels need are streamed, one step at
a time, in the same order as eval/l2_retention.py.

--mode check compares five steps against rollout_diagnostics.
--mode stream writes resumable scalars.
--mode plot draws the panels.
--mode all runs those three in order and skips the check on resume.

--start-lead 27195 --n-steps 4000 writes a separate window,
task1_series_transition/, with real free-rollout errors and running sums
that restart at that lead. The lead-0 checkpoint is not read.
--mark-leads draws those rollout leads as vertical lines and checks their MSE.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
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
import scipy.io
import torch
from torch.nn import functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.set_float32_matmul_precision("highest")
if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
    torch.backends.cuda.matmul.fp32_precision = "ieee"
if hasattr(getattr(torch.backends.cudnn, "conv", None), "fp32_precision"):
    torch.backends.cudnn.conv.fp32_precision = "ieee"

from eval_jacobian_manual_mse_plus import load_model
from l2_fd_jvp import (
    FD_OUTPUT_FLOOR,
    apply_D,
    assert_l2,
    jvp_both_u,
    jvp_both_uz,
    jvp_both_z,
    make_point,
    model_step,
)
from l2_physical_jvp import ProxyTangent
from l2_retention import (
    LATENT_CHANNEL_KEYS,
    _cos,
    _dot,
    _norm,
    _rms,
    relative_residual,
    rollout_diagnostics,
)

STEM = 91620
STRIDE = 5
NORM = 10.0
DS = 8
N_STEPS = 62336
EXIT_LEAD = 27995
CHECK_STEPS = 5
IMG = 256
TRANSITION_START = 27195
TRANSITION_STEPS = 4000

RUN = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off")
OUT = RUN / "unstable" / f"stem_{STEM}" / "task1_series"
START_LEAD = 0
MARK_LEADS = (EXIT_LEAD,)
PRED_HIGH = RUN / "unstable" / f"stem_{STEM}" / "pred_high.npy"
PRED_COARSE = RUN / "unstable" / f"stem_{STEM}" / "pred_coarse0.npy"
ERRORS = RUN / "unstable" / f"stem_{STEM}" / "errors.npz"
POOLED = RUN / "unstable" / f"stem_{STEM}" / "pooled_forecast.npz"
SURVIVAL = RUN / "kinetic_energy_survival.npz"
DATA = Path("/global/homes/d/divyam/TACSLAB/k5_data")
CHECKPOINT = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/checkpoint-last.pth")

ARRIVAL_KEYS = (
    "I",
    "R",
    "e_norm",
    "eta_norm",
    "rho_norm",
    "rH_norm",
    "rZ_norm",
    "recon_norm",
    "recon_lin_norm",
    "e_lin_norm",
    "eta_lin_norm",
    "e_lin_err",
    "eta_lin_err",
    "e_lin_rel",
    "eta_lin_rel",
    "cos_rH_rZ",
    "cos_e_rho",
    "cos_e_rH",
    "cos_e_rZ",
    "cos_rho_rH",
    "cos_rho_rZ",
    "cos_e_inj",
    "cos_rho_inj",
    "cos_rH_inj",
    "cos_rZ_inj",
    "cos_eta_inj",
    "cos_eta_eta_lin",
    "cos_e_e_lin",
    "cos_eta_eps_z",
    "cos_nu_xi",
    "eps_z_sum_norm",
    "xi_sum_norm",
    "nu_norm",
    "I_z_norm",
    "r_u_to_z_norm",
    "r_z_to_z_norm",
    "rho_eta_norm",
    "eta_recon_norm",
    "r_u_to_z_first_norm",
    "r_z_to_z_first_norm",
    "cos_ru_Iz",
    "cos_rz_Iz",
    "cos_ru_rz",
    "cos_ru_eta",
    "cos_ru_rho",
    "cos_eta_rho",
    "cos_rz_eta",
    "cos_rho_rz",
    "cos_rho_Iz",
    "channel_remainder_norm",
    "cos_Qe_eta",
    "eta_sq",
    "Iz_sq",
    "eta_sq_gap",
    "cross_Iz_rho",
    "rho_eta_sq",
    "cross_Iz_ru",
    "cross_Iz_rz",
    "cross_Iz_rem",
    "budget_resid",
)
STEP_KEYS = (
    "eps_u_norm",
    "eps_z_norm",
    "xi_norm",
    "p_norm",
    "q_norm",
    "b_norm",
    "remainder_norm",
    "p_rms",
    "q_rms",
    "b_rms",
    "remainder_rms",
    "cross_bp",
    "p_sq",
    "delta_fine",
    "cos_p_eta",
    "cos_p_eta_next",
    "cos_p_Keta",
    "cos_p_eps_z",
    "cos_p_b",
    "cos_p_nu",
)
SERIES_KEYS = ARRIVAL_KEYS + STEP_KEYS
STATE_NAMES = (
    "S",
    "Z",
    "rH",
    "rZ",
    "I_z",
    "r_u",
    "r_z",
    "rem_sum",
    "sum_u",
    "sum_z",
    "r_u_first",
    "r_z_first",
    "e_lin",
    "eta_lin",
)


def stem_path(stem: int) -> Path:
    if stem <= 91015:
        split = "train"
    elif stem <= 91620:
        split = "validation"
    else:
        split = "eval"
    return DATA / split / f"{int(stem)}.mat"


def load_omega(stem: int) -> np.ndarray:
    path = stem_path(stem)
    if not path.is_file():
        raise FileNotFoundError(path)
    omega = np.asarray(scipy.io.loadmat(path)["Omega"], dtype=np.float32)
    if omega.shape != (IMG, IMG):
        raise RuntimeError(f"{path} shape {omega.shape}")
    return omega


class FrameCache:
    """Physical Omega arrays for stem 91620 + 5 * index. Keeps a few behind."""

    def __init__(self) -> None:
        self._cache: dict[int, np.ndarray] = {}

    def omega(self, index: int) -> np.ndarray:
        if index < 0:
            raise IndexError(index)
        hit = self._cache.get(index)
        if hit is None:
            hit = load_omega(STEM + STRIDE * index)
            self._cache[index] = hit
            for key in list(self._cache):
                if key < index - 3:
                    del self._cache[key]
        return hit


def _field(arr: np.ndarray, device, dtype) -> torch.Tensor:
    return (
        torch.from_numpy(np.ascontiguousarray(arr))
        .to(device=device, dtype=dtype)
        .view(1, 1, IMG, IMG)
        / float(NORM)
    )


def pnorm(x: torch.Tensor) -> float:
    return _norm(x * NORM)


def pdot(a: torch.Tensor, b: torch.Tensor) -> float:
    return _dot(a * NORM, b * NORM)


def prms(x: torch.Tensor) -> float:
    return _rms(x * NORM)


def _rel(numer: float, denom: float) -> float:
    return float(relative_residual(np.asarray([numer]), np.asarray([denom]), FD_OUTPUT_FLOOR)[0])


def lead_of(index: int) -> int:
    """Series index to rollout lead. A prefix run uses lead == index, with 0 before step 1."""
    return int(START_LEAD) + int(index)


def verify_memmap_alignment(leads: tuple[int, ...] | None = None) -> None:
    """Saved high and coarse MSE must match the memmap against the same stems."""
    pred_h = np.load(PRED_HIGH, mmap_mode="r")
    pred_c = np.load(PRED_COARSE, mmap_mode="r")
    with np.load(ERRORS) as z:
        mse_h = np.asarray(z["mse_high"], dtype=np.float64)
        mse_c = np.asarray(z["mse_coarse"][0], dtype=np.float64)
        done = int(np.asarray(z["done"]))
    if pred_h.shape != (N_STEPS, 1, IMG, IMG) or pred_c.shape[0] != N_STEPS:
        raise RuntimeError(f"memmap shapes {pred_h.shape} {pred_c.shape}")
    if done != N_STEPS or mse_h.shape != (N_STEPS,) or mse_c.shape != (N_STEPS,):
        raise RuntimeError(f"errors length done={done} high={mse_h.shape} coarse={mse_c.shape}")
    # mse_*[j] is the error at lead j+1. The default spots guard the prefix indexing.
    spots = tuple(lead - 1 for lead in leads) if leads is not None else (0, 1, 10, 100, 1000, N_STEPS - 1)
    for j in spots:
        truth = load_omega(STEM + STRIDE * (j + 1)).astype(np.float64) / NORM
        err = pred_h[j, 0].astype(np.float64) - truth
        got = float(np.mean(err * err))
        if abs(got - mse_h[j]) > 1e-5:
            raise RuntimeError(f"high MSE step {j}: memmap {got:.8e} saved {mse_h[j]:.8e}")
        truth2 = load_omega(STEM + STRIDE * (j + 2)).astype(np.float64) / NORM
        pooled = (
            torch.from_numpy(truth2.astype(np.float32))
            .view(1, 1, IMG, IMG)
        )
        pooled = F.avg_pool2d(pooled, DS, DS).numpy()[0, 0].astype(np.float64)
        cerr = pred_c[j, 0].astype(np.float64) - pooled
        cgot = float(np.mean(cerr * cerr))
        if abs(cgot - mse_c[j]) > 1e-5:
            raise RuntimeError(f"coarse MSE step {j}: memmap {cgot:.8e} saved {mse_c[j]:.8e}")
    print("memmap alignment matches errors.npz", flush=True)


class ProxySeries:
    """One-step state for the proxy retention and latent-channel scalars."""

    def __init__(self, ema, model, device, dtype, n_steps: int, length: int | None = None) -> None:
        assert_l2(model)
        if int(model.ds_factors[0]) != DS:
            raise RuntimeError(f"ds {model.ds_factors[0]} != {DS}")
        self.ema = ema
        self.model = model
        self.device = device
        self.dtype = dtype
        self.n_steps = int(n_steps)
        # The prefix run keeps one extra slot for the zero initial error.
        # A transition window stores one entry per plotted lead.
        self.length = int(n_steps) + 1 if length is None else int(length)
        self.steps_done = 0
        self.series = {key: np.full(self.length, np.nan, dtype=np.float64) for key in SERIES_KEYS}
        fine = (1, 1, IMG, IMG)
        coarse = (1, 1, IMG // DS, IMG // DS)
        z = lambda shape: torch.zeros(shape, device=device, dtype=dtype)
        self.S = z(fine)
        self.rH = z(fine)
        self.rZ = z(fine)
        self.sum_u = z(fine)
        self.e_lin = z(fine)
        self.Z = z(coarse)
        self.I_z = z(coarse)
        self.r_u = z(coarse)
        self.r_z = z(coarse)
        self.rem_sum = z(coarse)
        self.sum_z = z(coarse)
        self.r_u_first = z(coarse)
        self.r_z_first = z(coarse)
        self.eta_lin = z(coarse)

    def record_arrival(self, n: int, e: torch.Tensor, eta: torch.Tensor) -> None:
        rho = e - self.S
        e_norm = pnorm(e)
        i_norm = pnorm(self.S)
        self.series["e_norm"][n] = e_norm
        self.series["eta_norm"][n] = pnorm(eta)
        self.series["I"][n] = i_norm
        self.series["R"][n] = e_norm - i_norm
        self.series["rho_norm"][n] = pnorm(rho)
        self.series["rH_norm"][n] = pnorm(self.rH)
        self.series["rZ_norm"][n] = pnorm(self.rZ)
        self.series["recon_norm"][n] = pnorm(rho - self.rH - self.rZ)
        self.series["recon_lin_norm"][n] = pnorm(self.e_lin - self.S - self.rH - self.rZ)
        self.series["e_lin_norm"][n] = pnorm(self.e_lin)
        self.series["eta_lin_norm"][n] = pnorm(self.eta_lin)
        self.series["e_lin_err"][n] = pnorm(e - self.e_lin)
        self.series["eta_lin_err"][n] = pnorm(eta - self.eta_lin)
        self.series["e_lin_rel"][n] = _rel(self.series["e_lin_err"][n], e_norm)
        self.series["eta_lin_rel"][n] = _rel(self.series["eta_lin_err"][n], self.series["eta_norm"][n])
        self.series["cos_rH_rZ"][n] = _cos(self.rH, self.rZ)
        self.series["cos_e_rho"][n] = _cos(e, rho)
        self.series["cos_e_rH"][n] = _cos(e, self.rH)
        self.series["cos_e_rZ"][n] = _cos(e, self.rZ)
        self.series["cos_rho_rH"][n] = _cos(rho, self.rH)
        self.series["cos_rho_rZ"][n] = _cos(rho, self.rZ)
        self.series["cos_e_inj"][n] = _cos(e, self.S)
        self.series["cos_rho_inj"][n] = _cos(rho, self.S)
        self.series["cos_rH_inj"][n] = _cos(self.rH, self.S)
        self.series["cos_rZ_inj"][n] = _cos(self.rZ, self.S)
        self.series["cos_eta_inj"][n] = _cos(eta, self.Z)
        self.series["cos_eta_eta_lin"][n] = _cos(eta, self.eta_lin)
        self.series["cos_e_e_lin"][n] = _cos(e, self.e_lin)
        self.series["cos_eta_eps_z"][n] = _cos(eta, self.I_z)
        nu = eta - apply_D(e, DS)
        self.series["cos_nu_xi"][n] = _cos(nu, self.Z)
        self.series["nu_norm"][n] = pnorm(nu)
        self.series["eps_z_sum_norm"][n] = pnorm(self.I_z)
        self.series["xi_sum_norm"][n] = pnorm(self.Z)
        rho_eta = eta - self.I_z
        self.series["I_z_norm"][n] = pnorm(self.I_z)
        self.series["r_u_to_z_norm"][n] = pnorm(self.r_u)
        self.series["r_z_to_z_norm"][n] = pnorm(self.r_z)
        self.series["rho_eta_norm"][n] = pnorm(rho_eta)
        self.series["eta_recon_norm"][n] = pnorm(rho_eta - self.r_u - self.r_z - self.rem_sum)
        self.series["r_u_to_z_first_norm"][n] = pnorm(self.r_u_first)
        self.series["r_z_to_z_first_norm"][n] = pnorm(self.r_z_first)
        self.series["cos_ru_Iz"][n] = _cos(self.r_u, self.I_z)
        self.series["cos_rz_Iz"][n] = _cos(self.r_z, self.I_z)
        self.series["cos_ru_rz"][n] = _cos(self.r_u, self.r_z)
        self.series["cos_ru_eta"][n] = _cos(self.r_u, eta)
        self.series["cos_ru_rho"][n] = _cos(self.r_u, rho_eta)
        self.series["cos_eta_rho"][n] = _cos(eta, rho_eta)
        self.series["cos_rz_eta"][n] = _cos(self.r_z, eta)
        self.series["cos_rho_rz"][n] = _cos(rho_eta, self.r_z)
        self.series["cos_rho_Iz"][n] = _cos(rho_eta, self.I_z)
        self.series["channel_remainder_norm"][n] = pnorm(rho_eta - self.r_u - self.r_z)
        self.series["cos_Qe_eta"][n] = _cos(apply_D(e, DS), eta)
        eta_sq = pdot(eta, eta)
        iz_sq = pdot(self.I_z, self.I_z)
        rho_sq = pdot(rho_eta, rho_eta)
        cross_rho = 2.0 * pdot(self.I_z, rho_eta)
        self.series["eta_sq"][n] = eta_sq
        self.series["Iz_sq"][n] = iz_sq
        self.series["eta_sq_gap"][n] = eta_sq - iz_sq
        self.series["cross_Iz_rho"][n] = cross_rho
        self.series["rho_eta_sq"][n] = rho_sq
        self.series["cross_Iz_ru"][n] = 2.0 * pdot(self.I_z, self.r_u)
        self.series["cross_Iz_rz"][n] = 2.0 * pdot(self.I_z, self.r_z)
        self.series["cross_Iz_rem"][n] = 2.0 * pdot(self.I_z, self.rem_sum)
        self.series["budget_resid"][n] = (eta_sq - iz_sq) - (cross_rho + rho_sq)

    def _act(self, op, vec: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        if (not torch.isfinite(vec).all()) or _norm(vec) == 0.0:
            return torch.zeros_like(like)
        return op(vec).detach()

    def step(self, n: int, point, e: torch.Tensor, eta: torch.Tensor, e_next, eta_next) -> None:
        step_fn = lambda u, z, _t=point.t: model_step(self.ema, u, z, _t)
        g, h = model_step(self.ema, point.u, point.z, point.t)
        eu = (g - point.u_next).detach()
        ez = (h - point.z_next).detach()
        xi = (ez - apply_D(eu, DS)).detach()
        nu = (eta - apply_D(e, DS)).detach()

        def apply_c(vec: torch.Tensor) -> torch.Tensor:
            _fine, latent = jvp_both_u(step_fn, point, vec, 0.0)
            return latent

        def apply_k(vec: torch.Tensor) -> torch.Tensor:
            _fine, latent = jvp_both_z(step_fn, point, vec, 0.0)
            return latent

        p = self._act(apply_c, e, eta)
        k_eta = self._act(apply_k, eta, eta)
        q = (k_eta - eta).detach()
        b = (k_eta + ez).detach()
        remainder = (eta_next - (p + b)).detach()
        self.series["p_norm"][n] = pnorm(p)
        self.series["q_norm"][n] = pnorm(q)
        self.series["b_norm"][n] = pnorm(b)
        self.series["remainder_norm"][n] = pnorm(remainder)
        self.series["p_rms"][n] = prms(p)
        self.series["q_rms"][n] = prms(q)
        self.series["b_rms"][n] = prms(b)
        self.series["remainder_rms"][n] = prms(remainder)
        cross = 2.0 * pdot(b, p)
        p_sq = pdot(p, p)
        self.series["cross_bp"][n] = cross
        self.series["p_sq"][n] = p_sq
        self.series["delta_fine"][n] = cross + p_sq
        self.series["cos_p_eta"][n] = _cos(p, eta)
        self.series["cos_p_eta_next"][n] = _cos(p, eta_next)
        self.series["cos_p_Keta"][n] = _cos(p, k_eta)
        self.series["cos_p_eps_z"][n] = _cos(p, ez)
        self.series["cos_p_b"][n] = _cos(p, b)
        self.series["cos_p_nu"][n] = _cos(p, nu)
        self.series["eps_u_norm"][n] = pnorm(eu)
        self.series["eps_z_norm"][n] = pnorm(ez)
        self.series["xi_norm"][n] = pnorm(xi)

        p_first = self._act(apply_c, self.sum_u, eta)
        k_sum = self._act(apply_k, self.sum_z, eta)
        self.r_u_first = (self.r_u_first + p_first).detach()
        self.r_z_first = (self.r_z_first + (k_sum - self.sum_z)).detach()
        self.r_u = (self.r_u + p).detach()
        self.r_z = (self.r_z + q).detach()
        self.rem_sum = (self.rem_sum + remainder).detach()
        self.I_z = (self.I_z + ez).detach()
        self.sum_u = (self.sum_u + eu).detach()
        self.sum_z = (self.sum_z + ez).detach()

        def apply_j(vec: torch.Tensor) -> torch.Tensor:
            jv, _latent = jvp_both_uz(step_fn, point, vec, apply_D(vec, DS), 0.0)
            return jv - vec

        def apply_b(vec: torch.Tensor) -> torch.Tensor:
            bw, _latent = jvp_both_z(step_fn, point, vec, 0.0)
            return bw

        self.rH = (self.rH + self._act(apply_j, self.S, e)).detach()
        if n >= 1:
            self.rZ = (self.rZ + self._act(apply_b, self.Z, e)).detach()
        self.S = (self.S + eu).detach()
        self.Z = (self.Z + xi).detach()

        if _norm(self.e_lin) == 0.0 and _norm(self.eta_lin) == 0.0:
            dg = torch.zeros_like(e)
            dh = torch.zeros_like(eta)
        else:
            dg, dh = jvp_both_uz(step_fn, point, self.e_lin, self.eta_lin, 0.0)
            dg = dg.detach()
            dh = dh.detach()
        self.e_lin = (dg + eu).detach()
        self.eta_lin = (dh + ez).detach()

    def run(self, error_at, point_at, flush=None, flush_every: int = 100) -> None:
        if self.steps_done == 0 and not np.isfinite(self.series["e_norm"][0]):
            e0, eta0 = error_at(0)
            self.record_arrival(0, e0, eta0)
            if flush is not None:
                flush(self)
        t0 = time.time()
        started = self.steps_done
        for n in range(self.steps_done, self.n_steps):
            e, eta = error_at(n)
            e_next, eta_next = error_at(n + 1)
            self.step(n, point_at(n), e, eta, e_next, eta_next)
            if n + 1 < self.length:
                self.record_arrival(n + 1, e_next, eta_next)
            self.steps_done = n + 1
            if flush is not None and (self.steps_done % flush_every == 0 or self.steps_done == self.n_steps):
                flush(self)
            if self.steps_done == started + 1 or self.steps_done % 50 == 0:
                done_now = self.steps_done - started
                rate = done_now / max(time.time() - t0, 1e-6)
                mem = ""
                if self.device.type == "cuda":
                    mem = f" mem={torch.cuda.memory_allocated() / 1e9:.2f}GB"
                shown = min(self.steps_done, self.length - 1)
                print(
                    f"step {self.steps_done}/{self.n_steps} lead {lead_of(shown)} "
                    f"{rate:.2f} step/s e={self.series['e_norm'][shown]:.4e}{mem}",
                    flush=True,
                )


def _zero_error(device, dtype):
    fine = torch.zeros(1, 1, IMG, IMG, device=device, dtype=dtype)
    coarse = torch.zeros(1, 1, IMG // DS, IMG // DS, device=device, dtype=dtype)
    return fine, coarse


def compare_to_rollout(got: dict[str, np.ndarray], ref: dict, n_steps: int) -> None:
    required = (
        "e_norm",
        "eta_norm",
        "I",
        "R",
        "rho_norm",
        "rH_norm",
        "rZ_norm",
        "recon_norm",
        "cos_e_inj",
        "cos_eta_inj",
        "cos_p_eta",
        "cos_Qe_eta",
        "cos_nu_xi",
        "r_u_to_z_norm",
        "e_lin_norm",
        "eta_lin_norm",
        "channel_remainder_norm",
        "delta_fine",
        "nu_norm",
        "eps_u_norm",
    )
    missing = [key for key in required if key not in ref]
    if missing:
        raise RuntimeError(f"rollout_diagnostics missing {missing}")
    worst_name = ""
    worst = 0.0
    for key, values in got.items():
        if key not in ref:
            continue
        other = np.asarray(ref[key], dtype=np.float64).reshape(-1)
        mine = np.asarray(values, dtype=np.float64).reshape(-1)
        if other.shape != mine.shape:
            if other.shape[0] + 1 == mine.shape[0] and np.isnan(mine[-1]):
                mine = mine[:-1]
            else:
                raise RuntimeError(f"{key} shape {mine.shape} != {other.shape}")
        both_nan = np.isnan(mine) & np.isnan(other)
        close = np.isclose(mine, other, rtol=1e-4, atol=1e-4, equal_nan=False)
        ok = both_nan | close
        if not np.all(ok):
            idx = np.flatnonzero(~ok)[:6]
            raise RuntimeError(
                f"{key} disagrees at {idx.tolist()} "
                f"got {mine[idx]} ref {other[idx]}"
            )
        diff = np.nanmax(np.abs(mine - other)) if mine.size else 0.0
        if np.isfinite(diff) and diff >= worst:
            worst = float(diff)
            worst_name = key
    print(f"check ok steps={n_steps} worst {worst_name} abs={worst:.3e}", flush=True)


def load_bundle(device):
    model, ema = load_model(str(CHECKPOINT), device)
    assert_l2(model)
    dtype = next(ema.parameters()).dtype
    if dtype != torch.float32:
        raise RuntimeError(f"expected float32 checkpoint weights, got {dtype}")
    return model, ema, dtype


def run_check(device) -> None:
    verify_memmap_alignment()
    model, ema, dtype = load_bundle(device)
    n_steps = CHECK_STEPS
    frames = [load_omega(STEM + STRIDE * k) for k in range(n_steps + 2)]
    tangent = ProxyTangent()
    ref = rollout_diagnostics(
        ema,
        frames,
        model,
        device,
        dtype,
        NORM,
        0.0,
        tangent,
        n_steps,
        direction_sink=None,
        stems=None,
        retention=True,
    )
    points = [make_point(frames[k : k + 3], model, device, dtype, NORM) for k in range(n_steps)]
    high = points[0].u.clone()
    z = points[0].z.clone()
    e = [torch.zeros_like(high)]
    eta = [torch.zeros_like(z)]
    for k in range(n_steps):
        high, z = model_step(ema, high, z, points[k].t)
        high = high.detach()
        z = z.detach()
        e.append(high - points[k].u_next)
        eta.append(z - points[k].z_next)
    stepper = ProxySeries(ema, model, device, dtype, n_steps)

    def error_at(n: int):
        return e[n], eta[n]

    def point_at(n: int):
        return points[n]

    stepper.run(error_at, point_at, flush=None)
    compare_to_rollout(stepper.series, ref, n_steps)
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"steps": n_steps, "approximation": "proxy", "stem": STEM}
    (OUT / "check_ok.json").write_text(json.dumps(payload))
    print(f"wrote {OUT / 'check_ok.json'}", flush=True)


def _state_path() -> Path:
    return OUT / "state.pt"


def _series_path() -> Path:
    return OUT / "series.npz"


def save_checkpoint(stepper: ProxySeries) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    blob = {
        "steps_done": int(stepper.steps_done),
        "n_steps": int(stepper.n_steps),
        "length": int(stepper.length),
        "start_lead": int(START_LEAD),
        "series": {key: np.asarray(val) for key, val in stepper.series.items()},
    }
    for name in STATE_NAMES:
        blob[name] = getattr(stepper, name).detach().cpu()
    tmp = OUT / "state.tmp.pt"
    torch.save(blob, tmp)
    os.replace(tmp, _state_path())
    arrays = {key: np.asarray(val) for key, val in stepper.series.items()}
    arrays["steps_done"] = np.asarray(stepper.steps_done, dtype=np.int64)
    arrays["n_steps"] = np.asarray(stepper.n_steps, dtype=np.int64)
    arrays["length"] = np.asarray(stepper.length, dtype=np.int64)
    arrays["start_lead"] = np.asarray(START_LEAD, dtype=np.int64)
    arrays["lead"] = np.asarray([lead_of(k) for k in range(stepper.length)], dtype=np.int64)
    arrays["stem"] = np.asarray(STEM, dtype=np.int64)
    arrays["exit_lead"] = np.asarray(EXIT_LEAD, dtype=np.int64)
    arrays["mark_leads"] = np.asarray(MARK_LEADS, dtype=np.int64)
    arrays["norm"] = np.asarray(NORM, dtype=np.float64)
    arrays["approximation"] = np.asarray("proxy")
    tmp_np = OUT / "series.tmp.npz"
    np.savez_compressed(tmp_np, **arrays)
    os.replace(tmp_np, _series_path())


def load_checkpoint(stepper: ProxySeries) -> bool:
    path = _state_path()
    if not path.is_file():
        return False
    try:
        blob = torch.load(path, map_location=stepper.device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=stepper.device)
    if int(blob["n_steps"]) != stepper.n_steps or int(blob.get("start_lead", 0)) != int(START_LEAD):
        raise RuntimeError(
            f"checkpoint n_steps {blob['n_steps']} start {blob.get('start_lead', 0)} "
            f"!= {stepper.n_steps} start {START_LEAD}"
        )
    stepper.steps_done = int(blob["steps_done"])
    for key, val in blob["series"].items():
        stepper.series[key] = np.asarray(val, dtype=np.float64)
    for name in STATE_NAMES:
        setattr(stepper, name, blob[name].to(device=stepper.device, dtype=stepper.dtype))
    print(f"resume at step {stepper.steps_done}", flush=True)
    return True


def _error_at_lead(lead: int, frames: FrameCache, pred_h, pred_c, device, dtype):
    """Free-rollout error at this lead. pred_*[lead-1] is scored against that lead."""
    if lead < 1 or lead > N_STEPS:
        raise IndexError(f"lead {lead} outside 1..{N_STEPS}")
    fine = torch.from_numpy(np.array(pred_h[lead - 1, 0], dtype=np.float32, copy=True)).to(
        device=device, dtype=dtype
    ).view(1, 1, IMG, IMG)
    coarse = torch.from_numpy(np.array(pred_c[lead - 1, 0], dtype=np.float32, copy=True)).to(
        device=device, dtype=dtype
    ).view(1, 1, IMG // DS, IMG // DS)
    e = fine - _field(frames.omega(lead), device, dtype)
    eta = coarse - apply_D(_field(frames.omega(lead + 1), device, dtype), DS)
    return e.detach(), eta.detach()


def run_stream(device) -> None:
    window = int(START_LEAD) > 0
    if window:
        verify_memmap_alignment(_window_check_leads())
    else:
        if not (OUT / "check_ok.json").is_file():
            raise RuntimeError(f"missing {OUT / 'check_ok.json'}; run --mode check first")
        verify_memmap_alignment()
    model, ema, dtype = load_bundle(device)
    if window:
        # One Jacobian step per plotted lead. The successor of the last lead is
        # only the eta_{n+1} target and is not given its own series row.
        stepper = ProxySeries(ema, model, device, dtype, TRANSITION_STEPS, length=TRANSITION_STEPS)
    else:
        stepper = ProxySeries(ema, model, device, dtype, N_STEPS)
    load_checkpoint(stepper)
    if stepper.steps_done >= stepper.n_steps:
        print("stream already complete", flush=True)
        save_checkpoint(stepper)
        return
    frames = FrameCache()
    pred_h = np.load(PRED_HIGH, mmap_mode="r")
    pred_c = np.load(PRED_COARSE, mmap_mode="r")
    zero_e, zero_eta = _zero_error(device, dtype)

    def error_at(n: int):
        if window:
            return _error_at_lead(lead_of(n), frames, pred_h, pred_c, device, dtype)
        if n == 0:
            return zero_e, zero_eta
        return _error_at_lead(n, frames, pred_h, pred_c, device, dtype)

    def point_at(n: int):
        lead = lead_of(n)
        return make_point(
            [frames.omega(lead), frames.omega(lead + 1), frames.omega(lead + 2)],
            model,
            device,
            dtype,
            NORM,
        )

    stepper.run(error_at, point_at, flush=save_checkpoint, flush_every=100)
    print(f"wrote {_series_path()}", flush=True)


def _window_check_leads() -> tuple[int, ...]:
    """Memmap spots for this window: its first lead and each mark inside it."""
    last = int(START_LEAD) + int(TRANSITION_STEPS) - 1
    leads = [int(START_LEAD)]
    for mark in MARK_LEADS:
        mark = int(mark)
        if int(START_LEAD) <= mark <= last:
            leads.append(mark)
    return tuple(dict.fromkeys(leads))


def _mark(ax) -> None:
    for lead in MARK_LEADS:
        ax.axvline(int(lead), color="C3", ls=":", lw=1.0)


def _boundary_note() -> str:
    leads = ", ".join(str(int(lead)) for lead in MARK_LEADS)
    if len(MARK_LEADS) == 1:
        return f"Red line: kinetic-energy boundary at lead {leads}."
    return f"Red lines: kinetic-energy boundaries at leads {leads}."


def _panel(path: Path, title: str, rows, series, *, cosine: bool = False, note: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    x = np.asarray(series["lead"]) if "lead" in series else np.arange(series["e_norm"].shape[0])
    drawn = False
    for key, label in rows:
        if key not in series:
            continue
        ax.plot(x, np.asarray(series[key], dtype=np.float64), lw=1.0, label=label)
        drawn = True
    if not drawn:
        plt.close(fig)
        return
    _mark(ax)
    if cosine:
        ax.set_ylim(-1.0, 1.0)
    ax.set_xlabel("lead")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title(title + r", proxy $D\Phi'=D$")
    ax.grid(True, alpha=0.25)
    if note:
        fig.text(0.01, 0.005, note, fontsize=8, va="bottom")
        fig.tight_layout(rect=(0, 0.12, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run_plot() -> None:
    global MARK_LEADS
    path = _series_path()
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as z:
        done = int(np.asarray(z["steps_done"]))
        n_steps = int(np.asarray(z["n_steps"]))
        series = {key: np.asarray(z[key], dtype=np.float64) for key in SERIES_KEYS}
        if "lead" in z.files:
            series["lead"] = np.asarray(z["lead"], dtype=np.int64)
        saved_marks = np.asarray(z["mark_leads"]).ravel() if "mark_leads" in z.files else None
    if saved_marks is not None:
        MARK_LEADS = tuple(int(x) for x in saved_marks)
    if done < n_steps:
        raise RuntimeError(f"series stopped at {done}/{n_steps}")
    series["R_eta"] = series["eta_norm"] - series["I_z_norm"]
    x_lead = np.asarray(series["lead"]) if "lead" in series else np.arange(series["e_norm"].shape[0])
    plot_dir = OUT / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    with np.load(SURVIVAL) as screen:
        stems = np.asarray(screen["ic_stem"], dtype=np.int64)
        row = int(np.where(stems == STEM)[0][0])
        high_e = np.asarray(screen["ar_E"][row], dtype=np.float64)
        mu = float(np.asarray(screen["mu_E"]))
        sigma = float(np.asarray(screen["sigma_E"]))
        lead = np.asarray(screen["lead"], dtype=np.int64)
    with np.load(ERRORS) as err:
        coarse_e = np.asarray(err["ke_coarse"][0], dtype=np.float64)
        mse_high = np.asarray(err["mse_high"], dtype=np.float64)
        mse_coarse = np.asarray(err["mse_coarse"][0], dtype=np.float64)
        consist = np.asarray(err["consist"][0], dtype=np.float64)
        err_lead = np.asarray(err["lead"], dtype=np.int64)
    if high_e.shape != coarse_e.shape or high_e.shape != lead.shape:
        raise RuntimeError("energy length mismatch")
    if "lead" in series:
        lo = int(x_lead[0])
        hi = int(x_lead[-1])
        keep = (lead >= lo) & (lead <= hi)
        lead = lead[keep]
        high_e = high_e[keep]
        coarse_e = coarse_e[keep]
        err_keep = (err_lead >= lo) & (err_lead <= hi)
        err_lead = err_lead[err_keep]
        mse_high = mse_high[err_keep]
        mse_coarse = mse_coarse[err_keep]
        consist = consist[err_keep]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(lead, high_e, lw=1.0, label="high-field kinetic energy")
    ax.plot(lead, coarse_e, lw=1.0, label="coarse kinetic energy")
    ax.axhline(mu, color="0.3", lw=0.8, label=rf"$\mu$")
    ax.axhline(mu + 5 * sigma, color="0.5", ls="--", lw=0.8, label=r"$\mu\pm 5\sigma$")
    ax.axhline(mu - 5 * sigma, color="0.5", ls="--", lw=0.8)
    _mark(ax)
    ax.set_xlabel("lead")
    ax.set_ylabel("kinetic energy")
    ax.set_title(rf"stem {STEM}, $k_f=5$, L=2")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "energy_band.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.2), sharex=True)
    axes[0].semilogy(err_lead, np.clip(mse_high, 1e-16, None), lw=1.0)
    axes[0].set_ylabel("high MSE")
    axes[1].semilogy(err_lead, np.clip(mse_coarse, 1e-16, None), lw=1.0)
    axes[1].set_ylabel("coarse MSE")
    axes[2].semilogy(err_lead, np.clip(consist, 1e-16, None), lw=1.0)
    axes[2].set_ylabel("consistency")
    axes[2].set_xlabel("lead")
    for ax in axes:
        _mark(ax)
        ax.grid(True, alpha=0.25)
    axes[0].set_title(rf"stem {STEM} field errors")
    fig.tight_layout()
    fig.savefig(plot_dir / "field_errors.png", dpi=140)
    plt.close(fig)

    with np.load(POOLED) as pooled:
        target = np.asarray(pooled["target_lead"])
        latent = np.asarray(pooled["latent_mse"], dtype=np.float64)
        fine = np.asarray(pooled["pooled_fine_mse"], dtype=np.float64)
        fraction = np.asarray(pooled["removed_fraction"], dtype=np.float64)
    if "lead" in series:
        keep = (target >= int(x_lead[0])) & (target <= int(x_lead[-1]))
        target = target[keep]
        latent = latent[keep]
        fine = fine[keep]
        fraction = fraction[keep]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.2), sharex=True)
    axes[0].plot(target, latent, lw=1.1, label=r"$\|\eta_n\|^2/M$")
    axes[0].plot(target, fine, color="0.2", lw=1.1, label=r"$\|De_{n+1}\|^2/M$")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("spatial MSE")
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].plot(target, fraction, lw=1.0)
    axes[1].axhline(0.0, color="0.6", lw=0.6)
    axes[1].set_yscale("symlog", linthresh=1e-3)
    axes[1].set_ylabel(r"$1-\|De\|^2/\|\eta\|^2$")
    axes[1].set_xlabel("target lead")
    for ax in axes:
        _mark(ax)
        ax.grid(True, alpha=0.25)
    axes[0].set_title(rf"stem {STEM} pooled forecast")
    fig.tight_layout()
    fig.savefig(plot_dir / "pooled_forecast.png", dpi=140)
    plt.close(fig)

    note = (
        r"$e_n=\hat u_n-u_n$, $\eta_n=\hat z_{n+1}-Du_{n+1}$, "
        r"$\nu_n=\eta_n-De_n$, $\rho_n=e_n-\sum_{j<n}\epsilon^u_j$."
        "\n"
        r"Proxy: $\xi=\epsilon^z-D\epsilon^u$. "
        f"{_boundary_note()}"
        + (
            f" Running sums restart at lead {int(x_lead[0])}."
            if "lead" in series and int(x_lead[0]) > 1
            else ""
        )
    )
    panels = (
        ("error_norms.png", "Error norms", (
            ("e_norm", r"$\|e\|$"),
            ("rho_norm", r"$\|\rho\|$"),
            ("eta_norm", r"$\|\eta\|$"),
            ("R", r"$R_n=\|e_n\|-I_n$"),
        ), False),
        ("injection_retention.png", "Injection and scalar retention", (
            ("I", r"$I_n$"),
            ("R", r"$R_n=\|e_n\|-I_n$"),
        ), False),
        ("channel_norms.png", "Channel norms", (
            ("rH_norm", r"$\|r_H\|$"),
            ("rZ_norm", r"$\|r_z\|$"),
            ("rho_norm", r"$\|\rho\|$"),
        ), False),
        ("fine_injection_rho.png", r"Fine error, injection, and $\rho$", (
            ("e_norm", r"$\|e_n\|$"),
            ("I", r"$I_n$"),
            ("rho_norm", r"$\|\rho_n\|$"),
        ), False),
        ("retention_alignment.png", "Cosine alignment", (
            ("cos_e_rho", r"$\cos(e_n,\rho_n)$"),
            ("cos_e_rH", r"$\cos(e_n,r_H)$"),
            ("cos_e_rZ", r"$\cos(e_n,r_z)$"),
            ("cos_rho_rH", r"$\cos(\rho_n,r_H)$"),
            ("cos_rho_rZ", r"$\cos(\rho_n,r_z)$"),
        ), True),
        ("retention_channels.png", "Truncated first-factor channels", (
            ("rH_norm", r"$\|r_H\|$"),
            ("rZ_norm", r"$\|r_z\|$"),
            ("rho_norm", r"$\|\rho\|$"),
        ), False),
        ("reconstruction_residual.png", "Reconstruction residual", (
            ("recon_norm", r"$\|\rho-r_H-r_z\|$"),
            ("recon_lin_norm", r"$\|\rho_{lin}-r_H-r_z\|$"),
        ), False),
        ("linearized_error.png", "Actual and linearized errors", (
            ("e_norm", r"$\|e\|$"),
            ("e_lin_norm", r"$\|e_{lin}\|$"),
            ("eta_norm", r"$\|\eta\|$"),
            ("eta_lin_norm", r"$\|\eta_{lin}\|$"),
            ("e_lin_err", r"$\|e-e_{lin}\|$"),
            ("eta_lin_err", r"$\|\eta-\eta_{lin}\|$"),
        ), False),
        ("cosine_retention.png", "Retention and channel alignment", (
            ("cos_rH_rZ", r"$\cos(r_H,r_z)$"),
            ("cos_e_rho", r"$\cos(e_n,\rho_n)$"),
            ("cos_e_rH", r"$\cos(e_n,r_H)$"),
            ("cos_e_rZ", r"$\cos(e_n,r_z)$"),
            ("cos_rho_rH", r"$\cos(\rho_n,r_H)$"),
            ("cos_rho_rZ", r"$\cos(\rho_n,r_z)$"),
        ), True),
        ("cosine_fine_injection.png", "Fine injection", (
            ("cos_e_inj", r"$\cos(e_n,\sum\epsilon^u)$"),
            ("cos_rho_inj", r"$\cos(\rho_n,\sum\epsilon^u)$"),
            ("cos_rH_inj", r"$\cos(r_H,\sum\epsilon^u)$"),
            ("cos_rZ_inj", r"$\cos(r_z,\sum\epsilon^u)$"),
        ), True),
        ("cosine_latent_injection.png", "Off-graph injection", (
            ("cos_eta_inj", r"$\cos(\eta_n,\sum\xi)$"),
            ("cos_nu_xi", r"$\cos(\nu_n,\sum\xi)$"),
        ), True),
        ("cosine_linearized.png", "Actual versus linearized", (
            ("cos_e_e_lin", r"$\cos(e,e^{lin})$"),
            ("cos_eta_eta_lin", r"$\cos(\eta,\eta^{lin})$"),
        ), True),
        ("cosine_fine_to_latent.png", "Fine-to-latent cosines", (
            ("cos_p_eta", r"$\cos(p_n,\eta_n)$"),
            ("cos_p_eta_next", r"$\cos(p_n,\eta_{n+1})$"),
            ("cos_p_Keta", r"$\cos(p_n,K_n\eta_n)$"),
            ("cos_p_eps_z", r"$\cos(p_n,\epsilon^z_n)$"),
            ("cos_p_b", r"$\cos(p_n,b_n)$"),
            ("cos_Qe_eta", r"$\cos(De_n,\eta_n)$"),
        ), True),
        ("cosine_latent_retention.png", "Latent retention and channel alignment", (
            ("cos_ru_rz", r"$\cos(r_H^{\eta},r_z^{\eta})$"),
            ("cos_eta_rho", r"$\cos(\eta,\rho^{\eta})$"),
            ("cos_ru_eta", r"$\cos(\eta,r_H^{\eta})$"),
            ("cos_rz_eta", r"$\cos(\eta,r_z^{\eta})$"),
            ("cos_ru_rho", r"$\cos(\rho^{\eta},r_H^{\eta})$"),
            ("cos_rho_rz", r"$\cos(\rho^{\eta},r_z^{\eta})$"),
        ), True),
        ("cosine_latent_eps_z.png", r"Latent injection $\sum\epsilon^z$", (
            ("cos_eta_eps_z", r"$\cos(\eta,\sum\epsilon^z)$"),
            ("cos_rho_Iz", r"$\cos(\rho^{\eta},\sum\epsilon^z)$"),
            ("cos_ru_Iz", r"$\cos(r_H^{\eta},\sum\epsilon^z)$"),
            ("cos_rz_Iz", r"$\cos(r_z^{\eta},\sum\epsilon^z)$"),
        ), True),
        ("latent_injection_rho.png", r"Latent error, $\epsilon^z$, and $\rho^{\eta}$", (
            ("eta_norm", r"$\|\eta\|$"),
            ("I_z_norm", r"$\|\sum\epsilon^z\|$"),
            ("rho_eta_norm", r"$\|\rho^{\eta}\|$"),
        ), False),
        ("latent_injection_retention.png", "Latent injection and scalar retention", (
            ("I_z_norm", r"$\|\sum\epsilon^z\|$"),
            ("R_eta", r"$R_n^{\eta}$"),
        ), False),
        ("latent_channel_norms.png", "Telescoping latent channel norms", (
            ("r_u_to_z_norm", r"$\|r_H^{\eta}\|$"),
            ("r_z_to_z_norm", r"$\|r_z^{\eta}\|$"),
            ("rho_eta_norm", r"$\|\rho^{\eta}\|$"),
        ), False),
        ("latent_retention_channels.png", "Telescoping latent channels", (
            ("r_u_to_z_norm", r"$\|r_H^{\eta}\|$"),
            ("r_z_to_z_norm", r"$\|r_z^{\eta}\|$"),
            ("rho_eta_norm", r"$\|\rho^{\eta}\|$"),
        ), False),
        ("latent_first_factor_channels.png", "First-factor latent channels", (
            ("r_u_to_z_first_norm", r"$\|(r_H^{\eta})^{[1]}\|$"),
            ("r_z_to_z_first_norm", r"$\|(r_z^{\eta})^{[1]}\|$"),
        ), False),
        ("latent_retention_reconstruction.png", "Latent reconstruction residual", (
            ("channel_remainder_norm", r"$\|\rho^{\eta}-r_H^{\eta}-r_z^{\eta}\|$"),
            ("eta_recon_norm", r"closure"),
        ), False),
        ("latent_fine_error_budget.png", "Local squared-error budget", (
            ("cross_bp", r"$2\langle b,p\rangle$"),
            ("p_sq", r"$\|p\|^2$"),
            ("delta_fine", r"$\Delta_{fine}$"),
            ("eta_sq_gap", r"$\|\eta\|^2-\|\sum\epsilon^z\|^2$"),
            ("cross_Iz_rho", r"$2\langle\sum\epsilon^z,\rho^{\eta}\rangle$"),
            ("rho_eta_sq", r"$\|\rho^{\eta}\|^2$"),
            ("cross_Iz_ru", r"$2\langle\sum\epsilon^z,r_H^{\eta}\rangle$"),
            ("cross_Iz_rz", r"$2\langle\sum\epsilon^z,r_z^{\eta}\rangle$"),
            ("cross_Iz_rem", r"$2\langle\sum\epsilon^z,\sum rem\rangle$"),
        ), False),
    )
    for filename, title, rows, cosine in panels:
        _panel(plot_dir / filename, title, rows, series, cosine=cosine, note=note if cosine else None)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    groups = (
        ("Retention", (
            ("cos_rH_rZ", r"$\cos(r_H,r_z)$"),
            ("cos_e_rho", r"$\cos(e,\rho)$"),
            ("cos_e_rH", r"$\cos(e,r_H)$"),
            ("cos_rho_rZ", r"$\cos(\rho,r_z)$"),
        )),
        ("Fine injection", (
            ("cos_e_inj", r"$\cos(e,\sum\epsilon^u)$"),
            ("cos_rho_inj", r"$\cos(\rho,\sum\epsilon^u)$"),
            ("cos_rH_inj", r"$\cos(r_H,\sum\epsilon^u)$"),
            ("cos_rZ_inj", r"$\cos(r_z,\sum\epsilon^u)$"),
        )),
        ("Off-graph", (
            ("cos_eta_inj", r"$\cos(\eta,\sum\xi)$"),
            ("cos_nu_xi", r"$\cos(\nu,\sum\xi)$"),
        )),
        ("Linearized", (
            ("cos_e_e_lin", r"$\cos(e,e^{lin})$"),
            ("cos_eta_eta_lin", r"$\cos(\eta,\eta^{lin})$"),
        )),
    )
    x = x_lead
    for ax, (title, rows) in zip(axes.ravel(), groups):
        for key, label in rows:
            ax.plot(x, series[key], lw=1.0, label=label)
        _mark(ax)
        ax.set_ylim(-1.0, 1.0)
        ax.set_title(title)
        ax.legend(fontsize=7, frameon=False)
        ax.set_xlabel("lead")
        ax.grid(True, alpha=0.25)
    fig.suptitle(r"Cosines, proxy $D\Phi'=D$")
    fig.tight_layout()
    fig.savefig(plot_dir / "cosine_all.png", dpi=140)
    plt.close(fig)
    rel = relative_residual(series["recon_norm"], series["rho_norm"], FD_OUTPUT_FLOOR)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(x, rel, lw=1.0, label=r"$\|\rho-r_H-r_z\|/\max(\|\rho\|,floor)$")
    _mark(ax)
    ax.set_xlabel("lead")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title(r"Relative reconstruction residual, proxy $D\Phi'=D$")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "relative_reconstruction.png", dpi=140)
    plt.close(fig)
    print(f"wrote {plot_dir}", flush=True)


def plot_exit_window() -> None:
    """Fine MSE and proxy off-graph norms on the saved exit window. No cosine battery."""
    path = _series_path()
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as z:
        done = int(np.asarray(z["steps_done"]))
        n_steps = int(np.asarray(z["n_steps"]))
        lead = np.asarray(z["lead"], dtype=np.int64)
        nu = np.asarray(z["nu_norm"], dtype=np.float64)
        xi = np.asarray(z["xi_norm"], dtype=np.float64)
        eta = np.asarray(z["eta_norm"], dtype=np.float64)
    if done < n_steps:
        raise RuntimeError(f"series stopped at {done}/{n_steps}")
    if lead[0] != EXIT_LEAD - 60 or lead[-1] != EXIT_LEAD + 60:
        raise RuntimeError(f"exit window lead {int(lead[0])}..{int(lead[-1])} is not centered on {EXIT_LEAD}")
    with np.load(ERRORS) as err:
        err_lead = np.asarray(err["lead"], dtype=np.int64)
        mse_high = np.asarray(err["mse_high"], dtype=np.float64)
    keep = (err_lead >= int(lead[0])) & (err_lead <= int(lead[-1]))
    err_lead = err_lead[keep]
    mse_high = mse_high[keep]
    if err_lead.shape != lead.shape or not np.array_equal(err_lead, lead):
        raise RuntimeError("fine MSE leads do not match the exit window")
    OUT.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(err_lead, mse_high, color="#1f77b4", lw=1.2)
    _mark(ax)
    ax.set_xlabel("lead")
    ax.set_ylabel("fine spatial MSE")
    ax.set_title(rf"stem {STEM} fine error, exit at {EXIT_LEAD}")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    mse_path = OUT / "fine_mse_vs_lead.png"
    fig.savefig(mse_path, dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(lead, eta, color="0.25", lw=1.1, label=r"$\|\eta_n\|$")
    ax.plot(lead, nu, color="#1f77b4", lw=1.2, label=r"$\|\nu_n\|$")
    ax.plot(lead, xi, color="#ff7f0e", lw=1.2, label=r"$\|\xi_n\|$")
    _mark(ax)
    ax.set_xlabel("lead")
    ax.set_ylabel("norm")
    ax.set_title(rf"stem {STEM} proxy off-graph, $D\Phi'=D$")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    off_path = OUT / "offgraph_vs_lead.png"
    fig.savefig(off_path, dpi=140)
    plt.close(fig)
    print(f"wrote {mse_path}", flush=True)
    print(f"wrote {off_path}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("check", "stream", "plot", "all"), default="all")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--start-lead", type=int, default=0)
    p.add_argument("--n-steps", type=int, default=TRANSITION_STEPS)
    p.add_argument("--out-name", default="", help="directory name under the stem folder")
    p.add_argument("--mark-leads", default="", help="comma-separated rollout leads to mark")
    return p.parse_args()


def _parse_mark_leads(text: str) -> tuple[int, ...]:
    leads = tuple(int(part) for part in text.split(",") if part.strip())
    if not leads:
        raise RuntimeError("--mark-leads was empty")
    for lead in leads:
        if lead < 1 or lead > N_STEPS:
            raise RuntimeError(f"mark lead {lead} outside 1..{N_STEPS}")
    return leads


def main() -> None:
    global OUT, START_LEAD, TRANSITION_STEPS, MARK_LEADS
    args = parse_args()
    if args.mark_leads.strip():
        MARK_LEADS = _parse_mark_leads(args.mark_leads)
    if args.start_lead:
        START_LEAD = int(args.start_lead)
        TRANSITION_STEPS = int(args.n_steps)
        last = START_LEAD + TRANSITION_STEPS - 1
        # The last plotted lead still needs its successor as eta_{n+1}.
        if START_LEAD < 1 or last + 1 > N_STEPS:
            raise RuntimeError(f"window {START_LEAD}..{last} needs a successor inside 1..{N_STEPS}")
        name = args.out_name or "task1_series_transition"
        OUT = RUN / "unstable" / f"stem_{STEM}" / name
    focused = OUT.name == "task1_series_exit60"
    if args.mode == "plot":
        plot_exit_window() if focused else run_plot()
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is not available")
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if START_LEAD:
        if args.mode == "check":
            verify_memmap_alignment(_window_check_leads())
        elif args.mode in ("stream", "all"):
            run_stream(device)
        if args.mode == "all":
            plot_exit_window() if focused else run_plot()
        return
    if args.mode in ("check", "all") and not (OUT / "check_ok.json").is_file():
        run_check(device)
    elif args.mode == "check":
        print(f"check already recorded at {OUT / 'check_ok.json'}", flush=True)
    if args.mode in ("stream", "all"):
        run_stream(device)
    if args.mode == "all":
        run_plot()


if __name__ == "__main__":
    main()
