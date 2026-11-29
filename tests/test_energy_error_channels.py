"""Kinetic-energy channel budgets. No checkpoint and no GPU."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "eval"
for entry in (_REPO, _EVAL):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from energy_metric import EnergyMetric
from eval_kinetic_energy_survival import kinetic_energy_torch
from eval_stem96085_energy_errors import (
    FLOAT_KEYS,
    L2Point,
    append_row,
    assert_same_spec,
    channel_quantities,
    connect_lines,
    done_prefix,
    field2d,
    free_errors_from_saved,
    inner_G_torch,
    jvp_both_u,
    jvp_both_z,
    load_channel_state,
    plot_directory,
    pool_mean,
    restoring_score,
    saved_model_field,
    select_input_leads,
    spec_payload,
    write_actual_arrays,
    write_channel_bundle,
)
from l2_fd_jvp import jvp_pair

DS = 2
NORM = 10.0
SIGN_TOL = 1e-8


def _close(got: float, want: float, tol: float = 1e-8) -> None:
    scale = max(1.0, abs(got), abs(want))
    assert abs(got - want) <= tol * scale, (got, want, tol * scale)


def _waves(metric: EnergyMetric):
    return (
        torch.from_numpy(np.ascontiguousarray(metric.Kx)),
        torch.from_numpy(np.ascontiguousarray(metric.Ky)),
        torch.from_numpy(np.ascontiguousarray(metric.invKsq)),
    )


def _upsample(z: torch.Tensor) -> torch.Tensor:
    return z.repeat_interleave(DS, dim=-2).repeat_interleave(DS, dim=-1)


def step_linear(u: torch.Tensor, z: torch.Tensor):
    high = 0.4 * u + 0.15 * _upsample(z) + 0.02
    coarse = 0.25 * F.avg_pool2d(u, DS) + 0.3 * z - 0.01
    return high, coarse


def step_quadratic(u: torch.Tensor, z: torch.Tensor):
    high, coarse = step_linear(u, z)
    return high + 0.05 * u * u, coarse + 0.02 * z * z


def _field(rng: np.random.Generator, size: int, scale: float, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(rng.normal(size=(1, 1, size, size)), dtype=dtype) * scale


def _scenario(step, seed: int, error_scale: float = 0.1):
    rng = np.random.default_rng(seed)
    dtype = torch.float64
    u = _field(rng, 8, 1.0, dtype)
    u_next = _field(rng, 8, 1.0, dtype)
    u_after = _field(rng, 8, 1.0, dtype)
    z = F.avg_pool2d(u_next, DS)
    z_next = F.avg_pool2d(u_after, DS)
    e_n = _field(rng, 8, error_scale, dtype)
    eta_n = _field(rng, 4, error_scale, dtype)
    with torch.no_grad():
        pred_u, pred_z = step(u + e_n, z + eta_n)
    point = L2Point(
        u.detach(),
        z.detach(),
        torch.ones(1, dtype=dtype),
        u_next.detach(),
        z_next.detach(),
        (0, 0, 0),
    )
    return point, e_n.detach(), eta_n.detach(), (pred_u - u_next).detach(), (pred_z - z_next).detach()


def _quantities(step, seed: int, error_scale: float = 0.1):
    point, e_n, eta_n, e_next, eta_next = _scenario(step, seed, error_scale)
    row = channel_quantities(
        step,
        point,
        e_n,
        eta_n,
        e_next,
        eta_next,
        EnergyMetric(8, 8),
        EnergyMetric(4, 4),
        NORM,
        SIGN_TOL,
    )
    return row, point, e_n, eta_n, e_next, eta_next


def test_energy_matches_kinetic_energy_at_both_resolutions():
    for resolution, seed in ((32, 1), (256, 2)):
        metric = EnergyMetric(resolution, resolution)
        rng = np.random.default_rng(seed)
        left = rng.normal(size=(resolution, resolution))
        right = rng.normal(size=(resolution, resolution))
        kx, ky, inv = _waves(metric)
        torch_energy = float(kinetic_energy_torch(torch.from_numpy(left), kx, ky, inv))
        _close(metric.energy(left), torch_energy, 1e-8)
        got = float(inner_G_torch(metric, torch.from_numpy(left), torch.from_numpy(right)))
        _close(got, metric.inner_G(left, right), 1e-8)
        _close(float(inner_G_torch(metric, torch.from_numpy(left), torch.from_numpy(left))) * 0.5, torch_energy, 1e-8)
        assert abs(metric.energy(np.ones((resolution, resolution)))) <= 1e-10
        axis = np.arange(resolution)
        # cos(pi x) sits in the real Nyquist column. Velocity multiplies by i k,
        # so that column is imaginary and irfft drops it. invKsq itself is kept.
        nyquist = np.cos(np.pi * axis)[None, :] * np.ones((resolution, 1))
        nyquist_torch = float(kinetic_energy_torch(torch.from_numpy(nyquist), kx, ky, inv))
        _close(metric.energy(nyquist), nyquist_torch, 1e-8)
        assert abs(metric.energy(nyquist)) <= 1e-8
        wave = np.sin(2.0 * np.pi * axis / resolution)[None, :] * np.ones((resolution, 1))
        assert metric.energy(wave) > 1e-4
        assert np.all(np.isfinite(metric.invKsq[:, -1]))
        assert metric.invKsq[0, 0] == 0.0


def test_midpoint_identity_matches_energy_difference_and_split():
    metric = EnergyMetric(16, 16)
    rng = np.random.default_rng(3)
    truth = rng.normal(size=(16, 16))
    predicted = rng.normal(size=(16, 16))
    error = predicted - truth
    midpoint = 0.5 * (predicted + truth)
    delta = metric.energy(predicted) - metric.energy(truth)
    _close(metric.inner_G(midpoint, error), delta, 1e-8)
    split = metric.energy_split(truth, predicted)
    _close(split["L"] + split["Q"], delta, 1e-8)
    _close(split["signed_energy_error"], delta, 1e-8)
    _close(split["closure"], 0.0, 1e-8)


def test_norm_is_applied_once():
    metric = EnergyMetric(16, 16)
    rng = np.random.default_rng(4)
    physical = rng.normal(size=(16, 16))
    model = physical / NORM
    physical_inner = metric.inner_G(physical, physical)
    model_inner = metric.inner_G(model, model)
    _close(physical_inner / model_inner, NORM ** 2, 1e-10)
    restored = model * NORM
    _close(metric.inner_G(restored, restored), physical_inner, 1e-10)
    assert physical_inner > 50.0 * model_inner


def test_saved_index_and_coarse_stagger_use_the_next_frame():
    array = np.zeros((5, 1, 8, 8), dtype=np.float32)
    array[2, 0] = 1.5
    assert np.all(saved_model_field(array, 3) == 1.5)
    assert np.all(saved_model_field(array, 1) == 0.0)
    with pytest.raises(ValueError):
        saved_model_field(array, 0)

    rng = np.random.default_rng(5)
    omega_n = rng.normal(size=(8, 8))
    omega_next = rng.normal(size=(8, 8)) + 4.0
    pred_high = omega_n / NORM + 0.2
    pred_coarse = pool_mean(omega_next / NORM, DS) + 0.05
    error, eta = free_errors_from_saved(pred_high, pred_coarse, omega_n, omega_next, NORM, DS)
    assert np.allclose(error, 0.2)
    assert np.allclose(eta, 0.05)
    _, eta_same_frame = free_errors_from_saved(pred_high, pred_coarse, omega_n, omega_n, NORM, DS)
    assert not np.allclose(eta, eta_same_frame)
    assert np.allclose(pool_mean(omega_next, DS), F.avg_pool2d(torch.from_numpy(omega_next).view(1, 1, 8, 8), DS)[0, 0].numpy())


def test_block_assignment_and_jvp_linearity():
    dtype = torch.float64
    rng = np.random.default_rng(6)
    point, e_n, eta_n, _, _ = _scenario(step_linear, 6)
    direction_u = _field(rng, 8, 0.3, dtype)
    direction_z = _field(rng, 4, 0.3, dtype)
    action_a, action_c = jvp_both_u(step_linear, point, direction_u, 0.0)
    action_b, action_k = jvp_both_z(step_linear, point, direction_z, 0.0)
    assert torch.allclose(action_a, 0.4 * direction_u, rtol=1e-10, atol=1e-10)
    assert torch.allclose(action_c, 0.25 * F.avg_pool2d(direction_u, DS), rtol=1e-10, atol=1e-10)
    assert torch.allclose(action_b, 0.15 * _upsample(direction_z), rtol=1e-10, atol=1e-10)
    assert torch.allclose(action_k, 0.3 * direction_z, rtol=1e-10, atol=1e-10)
    # A swapped block assignment would match the other head.
    assert not torch.allclose(action_a, action_c.repeat_interleave(DS, -1).repeat_interleave(DS, -2))

    left_u = _field(rng, 8, 0.2, dtype)
    right_u = _field(rng, 8, 0.2, dtype)
    left_z = _field(rng, 4, 0.2, dtype)
    right_z = _field(rng, 4, 0.2, dtype)
    first_u, first_z = jvp_pair(step_linear, point.u, point.z, left_u, left_z)
    second_u, second_z = jvp_pair(step_linear, point.u, point.z, right_u, right_z)
    both_u, both_z = jvp_pair(step_linear, point.u, point.z, left_u + right_u, left_z + right_z)
    assert torch.allclose(both_u, first_u + second_u, rtol=1e-10, atol=1e-10)
    assert torch.allclose(both_z, first_z + second_z, rtol=1e-10, atol=1e-10)
    zero_u, zero_z = jvp_pair(step_linear, point.u, point.z, torch.zeros_like(point.u), torch.zeros_like(point.z))
    assert torch.count_nonzero(zero_u) == 0
    assert torch.count_nonzero(zero_z) == 0


def test_linear_budgets_close_and_match_known_blocks():
    row, point, e_n, eta_n, e_next, _eta_next = _quantities(step_linear, 7)
    for key in ("closure_u", "closure_z", "increment_closure_u", "increment_closure_z", "T_residual_u", "T_residual_z"):
        _close(row[key], 0.0, 1e-8)
    _close(row["linearized_budget_u"], row["delta_E_u"], 1e-8)
    _close(row["linearized_budget_z"], row["delta_E_z"], 1e-8)
    metric_h = EnergyMetric(8, 8)
    metric_l = EnergyMetric(4, 4)
    midpoint_u = (point.u_next + 0.5 * e_next) * NORM
    expected_a = float(inner_G_torch(metric_h, field2d(midpoint_u), field2d(0.4 * e_n * NORM)))
    _close(row["T_A"], expected_a, 1e-8)
    midpoint_z = (point.z_next + 0.5 * _eta_next) * NORM
    expected_k = float(inner_G_torch(metric_l, field2d(midpoint_z), field2d(0.3 * eta_n * NORM)))
    _close(row["T_K"], expected_k, 1e-8)
    _close(row["D_A"] + row["T_B"] + row["T_eps_u"] + row["T_residual_u"], row["delta_E_u"] - row["delta_E_u_input"], 1e-8)


def test_quadratic_residual_closes_the_budget_the_linear_map_misses():
    row, *_rest = _quantities(step_quadratic, 8)
    _close(row["closure_u"], 0.0, 1e-7)
    _close(row["closure_z"], 0.0, 1e-7)
    _close(row["increment_closure_u"], 0.0, 1e-7)
    _close(row["increment_closure_z"], 0.0, 1e-7)
    assert abs(row["T_residual_u"]) > 1e-6
    assert abs(row["T_residual_z"]) > 1e-6
    assert abs(row["linearized_budget_u"] - row["delta_E_u"]) > 1e-6
    assert abs(row["linearized_budget_z"] - row["delta_E_z"]) > 1e-6
    _close(row["linearized_budget_u"] + row["T_residual_u"], row["delta_E_u"], 1e-7)


def test_zero_direction_and_undefined_restoring_sign():
    point, _e, _eta, _en, _zn = _scenario(step_linear, 9)
    e_n = torch.zeros_like(point.u)
    eta_n = torch.zeros_like(point.z)
    with torch.no_grad():
        pred_u, pred_z = step_linear(point.u, point.z)
    row = channel_quantities(
        step_linear,
        point,
        e_n,
        eta_n,
        (pred_u - point.u_next).detach(),
        (pred_z - point.z_next).detach(),
        EnergyMetric(8, 8),
        EnergyMetric(4, 4),
        NORM,
        SIGN_TOL,
    )
    for key in ("T_A", "T_B", "T_C", "T_K"):
        _close(row[key], 0.0, 1e-10)
    _close(row["closure_u"], 0.0, 1e-8)
    _close(row["closure_z"], 0.0, 1e-8)
    assert abs(row["delta_E_u_input"]) < SIGN_TOL
    assert math.isnan(row["R_A"]) and math.isnan(row["R_B"])
    assert math.isnan(row["R_C"]) and math.isnan(row["R_K"])
    assert restoring_score(1.0, 2.0, SIGN_TOL) == -2.0
    assert restoring_score(-3.0, 1.5, SIGN_TOL) == 1.5
    assert math.isnan(restoring_score(0.0, 2.0, SIGN_TOL))
    assert math.isnan(restoring_score(1e-12, 2.0, SIGN_TOL))
    assert not math.isnan(restoring_score(-1e-6, 2.0, SIGN_TOL))


def test_lead_selection_keeps_events_and_explicit_lists():
    grid = select_input_leads(0, 300, 100, [], [150, 56127], True, 77335)
    assert set(grid.tolist()) == {0, 100, 149, 150, 200, 300}
    explicit = select_input_leads(0, 77335, None, [50000, 56127], [56127], False, 77335)
    assert explicit.tolist() == [50000, 56127]
    mixed = select_input_leads(0, 100, 50, [7], [], False, 77335)
    assert set(mixed.tolist()) == {0, 7, 50, 100}
    assert connect_lines(np.array([5, 6, 7]))
    assert not connect_lines(np.array([50000, 56126, 56127]))
    with pytest.raises(ValueError):
        select_input_leads(0, 10, None, [77336], [], False, 77335)


def test_resume_preserves_completed_leads_and_rejects_a_different_spec(tmp_path: Path):
    resolved = np.array([0, 2, 4, 6], dtype=np.int64)
    spec = spec_payload(0, 6, 2, [], False, "float64", "checkpoint-last.pth", SIGN_TOL, NORM, resolved)
    band = {
        "exit_lead": np.array([56127], dtype=np.int64),
        "entry_lead": np.array([65815], dtype=np.int64),
        "mu_E": 1.25,
        "sigma_E": 0.2,
    }

    def row(lead: int, value: float) -> dict:
        payload = {key: value for key in FLOAT_KEYS}
        payload.update(
            {
                "input_lead": lead,
                "arrival_lead": lead + 1,
                "input_stem": 96085 + 5 * lead,
                "arrival_stem": 96085 + 5 * (lead + 1),
            }
        )
        return payload

    write_channel_bundle(tmp_path, spec, [row(0, 1.0), row(2, 2.0)], band, False)
    loaded, got, completed = load_channel_state(tmp_path)
    assert completed is False
    assert [item["input_lead"] for item in got] == [0, 2]
    assert got[0]["T_A"] == 1.0
    assert_same_spec(loaded, spec)
    kept = append_row(got, row(2, 99.0))
    assert kept[1]["T_A"] == 2.0
    extended = append_row(kept, row(4, 4.0))
    assert [item["input_lead"] for item in extended] == [0, 2, 4]
    assert done_prefix(resolved, extended) == 3
    changed = dict(spec)
    changed["resolved_leads"] = [0, 2, 4, 8]
    with pytest.raises(RuntimeError):
        assert_same_spec(loaded, changed)
    changed = dict(spec)
    changed["jacobian_dtype"] = "float32"
    with pytest.raises(RuntimeError):
        assert_same_spec(loaded, changed)
    changed = dict(spec)
    changed["checkpoint"] = "other.pth"
    with pytest.raises(RuntimeError):
        assert_same_spec(loaded, changed)
    with pytest.raises(RuntimeError):
        done_prefix(np.array([0, 4, 2, 6]), extended)


def test_plot_mode_writes_png_pdf_and_zip_without_a_model(tmp_path: Path):
    leads = np.array([54126, 56126], dtype=np.int64)
    spec = spec_payload(54126, 56126, None, leads.tolist(), False, "float64", "checkpoint-last.pth", SIGN_TOL, NORM, leads)
    band = {
        "exit_lead": np.array([56127], dtype=np.int64),
        "entry_lead": np.array([65815], dtype=np.int64),
        "mu_E": 1.0,
        "sigma_E": 0.1,
    }
    rows = []
    for lead, value in ((54126, 0.2), (56126, -0.4)):
        payload = {key: value for key in FLOAT_KEYS}
        payload.update(
            {
                "input_lead": lead,
                "arrival_lead": lead + 1,
                "input_stem": 96085 + 5 * lead,
                "arrival_stem": 96085 + 5 * (lead + 1),
                "T_A": value,
                "T_B": -value,
                "delta_E_u": value / 2,
                "delta_E_z": value / 3,
            }
        )
        rows.append(payload)
    write_channel_bundle(tmp_path, spec, rows, band, True)
    lead = np.arange(54000, 67100, dtype=np.int64)
    high = np.full(lead.shape, 1.2)
    high_gt = np.full(lead.shape, 1.0)
    write_actual_arrays(tmp_path, lead, high, high_gt, high * 0.5, high_gt * 0.5, band["exit_lead"], band["entry_lead"], 1.0, 0.1)
    written = plot_directory(tmp_path, rolling_window=0)
    assert (tmp_path / "plots" / "energy_error_A_fine_self.png").is_file()
    assert (tmp_path / "plots" / "energy_error_A_fine_self.pdf").is_file()
    assert (tmp_path / "plots" / "energy_error_A_fine_self_zoom.png").is_file()
    assert (tmp_path / "plots" / "energy_error_fine_total.png").is_file()
    assert (tmp_path / "plots" / "energy_error_recovery_summary.png").is_file()
    assert (tmp_path / "energy_error_channels.zip").is_file()
    assert (tmp_path / "energy_error_channels.zip") in written or (tmp_path / "energy_error_channels.zip").stat().st_size > 0
