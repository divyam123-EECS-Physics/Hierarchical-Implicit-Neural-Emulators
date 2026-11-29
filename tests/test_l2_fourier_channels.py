"""CPU checks for Fourier-shell interference. No checkpoint and no GPU."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "eval"
for entry in (_REPO, _EVAL):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from energy_metric import EnergyMetric
from fourier_channel_shells import reduce_bands, shell_interference, signed_shells, support_table


def _mode(metric: EnergyMetric, ky: int, kx: int, amplitude: float = 1.0) -> np.ndarray:
    hat = np.zeros(metric.hat_shape, dtype=np.complex128)
    hat[ky, kx] = amplitude
    return np.fft.irfft2(hat, s=(metric.ny, metric.nx)).real.astype(np.float64)


def _scale(residual: float, scale: float) -> bool:
    return abs(residual) <= 1e-8 + 1e-8 * max(abs(scale), 1.0)


def test_constructive_same_mode():
    metric = EnergyMetric(32, 32)
    mode = _mode(metric, 2, 2, 1.0)
    shells = shell_interference(metric, mode, 0.5 * mode)
    assert np.nanmax(shells["cos"]) > 0.99
    assert np.nansum(shells["I_sx"]) > 0.0
    assert np.nansum(shells["delta_E"]) > 0.0
    assert np.nanmax(shells["R"]) > 1.0


def test_opposite_mode_cancels():
    metric = EnergyMetric(32, 32)
    mode = _mode(metric, 2, 2, 1.0)
    shells = shell_interference(metric, mode, -mode)
    assert abs(np.nansum(shells["E_sum"])) <= 1e-10
    finite = shells["valid_cos"]
    assert np.all(np.isclose(shells["cos"][finite], -1.0))
    active = shells["valid_cancel"] & (shells["denom_cancel"] > 1e-12)
    assert np.all(np.isclose(shells["cancellation"][active], 1.0))


def test_orthogonal_modes_have_zero_interaction():
    metric = EnergyMetric(32, 32)
    left = _mode(metric, 1, 1)
    right = _mode(metric, 4, 3)
    shells = shell_interference(metric, left, right)
    assert abs(float(np.sum(shells["I_sx"]))) <= 1e-10 * max(metric.energy(left), 1.0)
    assert abs(float(np.sum(shells["delta_E"]) - metric.energy(right))) <= 1e-8


def test_negative_cosine_need_not_reduce_energy():
    metric = EnergyMetric(32, 32)
    base = _mode(metric, 1, 1)
    other = _mode(metric, 2, 2)
    cross = -0.2 * base + 4.0 * other
    shells = shell_interference(metric, base, cross)
    assert float(np.sum(shells["I_sx"])) < 0.0
    assert float(np.sum(shells["delta_E"])) > 0.0


def test_shell_sums_match_inner_product_and_energy():
    metric = EnergyMetric(32, 32)
    left = _mode(metric, 2, 1) + 0.3 * _mode(metric, 5, 2)
    right = _mode(metric, 3, 2)
    shells = shell_interference(metric, left, right)
    assert _scale(float(np.sum(shells["I_sx"])) - metric.inner_G(left, right), metric.inner_G(left, left))
    assert _scale(float(np.sum(shells["E_self"])) - metric.energy(left), metric.energy(left))
    assert _scale(float(np.sum(shells["E_cross"])) - metric.energy(right), metric.energy(right))
    assert _scale(float(np.sum(shells["E_sum"])) - metric.energy(left + right), metric.energy(left + right))


def test_combined_energy_identity_per_shell():
    metric = EnergyMetric(32, 32)
    shells = shell_interference(metric, _mode(metric, 2, 2), _mode(metric, 3, 1))
    assert np.max(np.abs(shells["identity_residual"])) <= 1e-10


def test_mean_and_nyquist():
    metric = EnergyMetric(32, 32)
    mean = np.ones((32, 32), dtype=np.float64)
    assert metric.energy(mean) == 0.0
    shells = shell_interference(metric, mean, mean)
    assert np.all(shells["E_self"] == 0.0)
    nyquist = _mode(metric, 0, metric.nx // 2, 1.0)
    nyquist_shells = shell_interference(metric, nyquist, nyquist)
    assert np.isfinite(nyquist_shells["E_self"]).all()
    assert _scale(float(np.sum(nyquist_shells["E_self"])) - metric.energy(nyquist), 1.0)
    near = _mode(metric, 1, metric.nx // 2 - 1, 1.0)
    assert metric.energy(near) > 0.0
    near_shells = shell_interference(metric, near, near)
    assert _scale(float(np.sum(near_shells["E_self"])) - metric.energy(near), metric.energy(near))


def test_coarse_and_fine_shell_normalization():
    fine = EnergyMetric(32, 32)
    coarse = EnergyMetric(16, 16)
    for metric in (fine, coarse):
        field = _mode(metric, 1, 1)
        shells = shell_interference(metric, field, 0.25 * field)
        assert metric.invKsq[0, 0] == 0.0
        assert _scale(float(np.sum(shells["E_self"])) - metric.energy(field), metric.energy(field))
    table = support_table(fine, coarse)
    assert table["axis_nyquist_fine"] == 16
    assert table["axis_nyquist_coarse"] == 8
    assert table["corner_fine"] > table["axis_nyquist_fine"]
    assert set(np.unique(table["kind"])) <= {"absent", "fine_only", "partial", "full"}
    assert np.any(table["kind"] == "fine_only")
    assert np.any(table["kind"] == "full")


def test_physical_scales_by_norm_squared():
    metric = EnergyMetric(32, 32)
    field = _mode(metric, 2, 1)
    norm = 10.0
    assert _scale(metric.energy(norm * field) - norm**2 * metric.energy(field), metric.energy(norm * field))
    model = shell_interference(metric, field / norm, field / norm)
    physical = shell_interference(metric, field, field)
    assert _scale(
        float(np.sum(physical["E_self"]) - norm**2 * np.sum(model["E_self"])),
        float(np.sum(physical["E_self"])),
    )


def test_wrapper_matches_quad_and_cross_shells():
    metric = EnergyMetric(32, 32)
    left = _mode(metric, 2, 2)
    right = _mode(metric, 1, 3)
    shells = shell_interference(metric, left, right)
    assert np.allclose(shells["E_self"], metric.quad_shells(left))
    assert np.allclose(shells["I_sx"], metric.cross_shells(left, right))


def test_undefined_ratios_stay_nan():
    metric = EnergyMetric(32, 32)
    mode = _mode(metric, 2, 1)
    shells = shell_interference(metric, mode, np.zeros_like(mode))
    assert np.all(np.isnan(shells["cos"]))
    assert np.all(np.isnan(shells["R"][shells["E_self"] == 0.0]))
    zero = shell_interference(metric, np.zeros_like(mode), np.zeros_like(mode))
    assert np.all(np.isnan(zero["cos"]))
    assert np.all(np.isnan(zero["cancellation"]))
    assert np.all(np.isnan(zero["R"]))


def test_band_ratio_sums_before_dividing_and_empty_band_is_nan():
    metric = EnergyMetric(32, 32)
    field = _mode(metric, 2, 2)
    shells = shell_interference(metric, field, -0.5 * field)
    available = np.bincount(metric.k_bin.ravel(), minlength=metric.n_shells) > 0
    bands = reduce_bands(metric, shells, available, relative=False)
    assert np.isnan(bands["129+"]["cos"])
    assert bands["129+"]["n_shells"] == 0.0
    occupied = [name for name, row in bands.items() if row["n_shells"] > 0 and row["E_self"] > 0]
    assert occupied
    name = occupied[0]
    assert abs(bands[name]["cancellation"] - (-bands[name]["I_sx"] / (bands[name]["E_self"] + bands[name]["E_cross"]))) < 1e-12


def test_signed_pieces_add_the_cross_channel():
    metric = EnergyMetric(32, 32)
    reference = _mode(metric, 1, 1)
    self_field = _mode(metric, 2, 1)
    cross = -0.5 * self_field
    signed = signed_shells(metric, reference, self_field, cross)
    delta = signed["L_cross"] + signed["Q_cross"] + signed["Q_interaction"]
    assert np.allclose(signed["delta_signed"], delta)
    both = metric.energy(reference + self_field + cross) - metric.energy(reference)
    alone = metric.energy(reference + self_field) - metric.energy(reference)
    assert _scale(float(np.sum(signed["signed_both"])) - both, both)
    assert _scale(float(np.sum(signed["signed_self"])) - alone, alone)
