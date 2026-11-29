"""Fourier-shell interference of a self channel and a cross channel.

Fields are physical vorticity. Shells use EnergyMetric, so E_k is kinetic
energy and I_k is the kinetic-energy inner product. Ratios with a zero
denominator stay NaN.
"""

from __future__ import annotations

import numpy as np

from energy_metric import EnergyMetric

BANDS = (
    ("1-3", 1, 3),
    ("4-5", 4, 5),
    ("6-8", 6, 8),
    ("9-16", 9, 16),
    ("17-32", 17, 32),
    ("33-64", 33, 64),
    ("65-128", 65, 128),
    ("129+", 129, 10**9),
)
LEGACY_BANDS = (
    ("low", 1, 16),
    ("middle", 17, 64),
    ("high", 65, 10**9),
)
# Fractions of each grid's axis Nyquist. The cuts match the integer bands on a 256 grid.
RELATIVE_FRACTIONS = (
    ("rel-1-3", 0.0, 3.0 / 128.0),
    ("rel-4-5", 3.0 / 128.0, 5.0 / 128.0),
    ("rel-6-8", 5.0 / 128.0, 8.0 / 128.0),
    ("rel-9-16", 8.0 / 128.0, 16.0 / 128.0),
    ("rel-17-32", 16.0 / 128.0, 32.0 / 128.0),
    ("rel-33-64", 32.0 / 128.0, 64.0 / 128.0),
    ("rel-65-128", 64.0 / 128.0, 1.0),
    ("rel-above-nyquist", 1.0, 10**9),
)


def _ratio(numer: np.ndarray, denom: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    numer = np.asarray(numer, dtype=np.float64)
    denom = np.asarray(denom, dtype=np.float64)
    ok = np.isfinite(numer) & np.isfinite(denom) & (np.abs(denom) > 0.0)
    out = np.full(numer.shape, np.nan, dtype=np.float64)
    out[ok] = numer[ok] / denom[ok]
    return out, ok


def shell_interference(metric: EnergyMetric, self_field: np.ndarray, cross_field: np.ndarray) -> dict[str, np.ndarray]:
    """Shell diagnostics of self s and cross x on one grid."""
    self_field = np.asarray(self_field, dtype=np.float64)
    cross_field = np.asarray(cross_field, dtype=np.float64)
    combined = self_field + cross_field
    i_ss = metric.cross_shells(self_field, self_field)
    i_xx = metric.cross_shells(cross_field, cross_field)
    i_sx = metric.cross_shells(self_field, cross_field)
    e_s = 0.5 * i_ss
    e_x = 0.5 * i_xx
    e_sum = metric.quad_shells(combined)
    identity = e_s + e_x + i_sx
    cos, valid_cos = _ratio(i_sx, np.sqrt(np.maximum(i_ss, 0.0) * np.maximum(i_xx, 0.0)))
    # A negative factor under the square root is not a usable denominator.
    bad_product = (i_ss < 0.0) | (i_xx < 0.0) | ~np.isfinite(i_ss) | ~np.isfinite(i_xx)
    cos = cos.copy()
    valid_cos = valid_cos & ~bad_product
    cos[~valid_cos] = np.nan
    cancel, valid_cancel = _ratio(-i_sx, e_s + e_x)
    delta = e_x + i_sx
    ratio, valid_ratio = _ratio(e_sum, e_s)
    return {
        "I_self": i_ss,
        "I_cross": i_xx,
        "I_sx": i_sx,
        "E_self": e_s,
        "E_cross": e_x,
        "E_sum": e_sum,
        "identity": identity,
        "identity_residual": e_sum - identity,
        "cos": cos,
        "cancellation": cancel,
        "delta_E": delta,
        "R": ratio,
        "denom_cos": np.sqrt(np.maximum(i_ss, 0.0) * np.maximum(i_xx, 0.0)),
        "denom_cancel": e_s + e_x,
        "denom_R": e_s,
        "valid_cos": valid_cos,
        "valid_cancel": valid_cancel,
        "valid_R": valid_ratio,
    }


def signed_shells(
    metric: EnergyMetric,
    reference: np.ndarray,
    self_field: np.ndarray,
    cross_field: np.ndarray,
) -> dict[str, np.ndarray]:
    """Signed energy pieces of adding the cross channel onto the self channel."""
    reference = np.asarray(reference, dtype=np.float64)
    self_field = np.asarray(self_field, dtype=np.float64)
    cross_field = np.asarray(cross_field, dtype=np.float64)
    pair = shell_interference(metric, self_field, cross_field)
    l_self = metric.cross_shells(reference, self_field)
    l_cross = metric.cross_shells(reference, cross_field)
    signed_self = l_self + pair["E_self"]
    signed_both = l_self + l_cross + pair["E_sum"]
    shrink = np.full(signed_self.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(signed_self) & np.isfinite(signed_both)
    shrink[finite] = (np.abs(signed_both[finite]) < np.abs(signed_self[finite])).astype(np.float64)
    pair.update(
        {
            "L_self": l_self,
            "L_cross": l_cross,
            "Q_self": pair["E_self"],
            "Q_cross": pair["E_cross"],
            "Q_interaction": pair["I_sx"],
            "delta_signed": l_cross + pair["E_cross"] + pair["I_sx"],
            "signed_self": signed_self,
            "signed_both": signed_both,
            "abs_shrinks": shrink,
        }
    )
    return pair


def support_table(fine: EnergyMetric, coarse: EnergyMetric) -> dict[str, np.ndarray]:
    """Which integer shells exist on the fine grid, the coarse grid, or both."""
    fine_count = np.bincount(fine.k_bin.ravel(), minlength=fine.n_shells).astype(np.int64)
    coarse_count_native = np.bincount(coarse.k_bin.ravel(), minlength=coarse.n_shells).astype(np.int64)
    coarse_count = np.zeros(fine.n_shells, dtype=np.int64)
    shared = min(fine.n_shells, coarse_count_native.size)
    coarse_count[:shared] = coarse_count_native[:shared]
    axis = float(coarse.nx // 2)
    inside = (np.abs(fine.Kx) <= axis) & (np.abs(fine.Ky) <= axis)
    inside_count = np.bincount(
        fine.k_bin.ravel(), weights=inside.ravel().astype(np.float64), minlength=fine.n_shells
    )
    kind = np.full(fine.n_shells, "absent", dtype=object)
    for k in range(fine.n_shells):
        if fine_count[k] == 0 and coarse_count[k] == 0:
            kind[k] = "absent"
        elif coarse_count[k] == 0:
            kind[k] = "fine_only"
        elif inside_count[k] == fine_count[k] and fine_count[k] > 0:
            kind[k] = "full"
        else:
            kind[k] = "partial"
    return {
        "k": fine.shell_k.copy(),
        "fine_count": fine_count,
        "coarse_count": coarse_count,
        "kind": kind.astype(str),
        "axis_nyquist_fine": np.float64(fine.nx // 2),
        "axis_nyquist_coarse": np.float64(coarse.nx // 2),
        "corner_fine": np.float64(np.max(fine.Kabs)),
        "corner_coarse": np.float64(np.max(coarse.Kabs)),
    }


def _band_mask(k: np.ndarray, available: np.ndarray, lo: float, hi: float, relative: float | None) -> np.ndarray:
    value = k.astype(np.float64) if relative is None else k.astype(np.float64) / float(relative)
    if relative is None:
        return available & (k >= int(lo)) & (k <= int(hi))
    return available & (value > float(lo)) & (value <= float(hi))


def reduce_bands(
    metric: EnergyMetric,
    shells: dict[str, np.ndarray],
    available: np.ndarray,
    relative: bool = False,
) -> dict[str, dict[str, float]]:
    """Sum inner products over each band, then form the ratios."""
    k = metric.shell_k
    nyquist = float(metric.nx // 2)
    specs = RELATIVE_FRACTIONS if relative else BANDS + LEGACY_BANDS
    out: dict[str, dict[str, float]] = {}
    for name, lo, hi in specs:
        mask = _band_mask(k, available, lo, hi, nyquist if relative else None)
        if not np.any(mask):
            out[name] = {
                "I_self": np.nan,
                "I_cross": np.nan,
                "I_sx": np.nan,
                "E_self": np.nan,
                "E_cross": np.nan,
                "E_sum": np.nan,
                "cos": np.nan,
                "cancellation": np.nan,
                "delta_E": np.nan,
                "R": np.nan,
                "n_shells": 0.0,
            }
            continue
        i_ss = float(np.sum(shells["I_self"][mask]))
        i_xx = float(np.sum(shells["I_cross"][mask]))
        i_sx = float(np.sum(shells["I_sx"][mask]))
        e_s = float(np.sum(shells["E_self"][mask]))
        e_x = float(np.sum(shells["E_cross"][mask]))
        e_sum = float(np.sum(shells["E_sum"][mask]))
        cos = np.nan if i_ss <= 0.0 or i_xx <= 0.0 else i_sx / np.sqrt(i_ss * i_xx)
        cancel = np.nan if (e_s + e_x) == 0.0 else -i_sx / (e_s + e_x)
        ratio = np.nan if e_s == 0.0 else e_sum / e_s
        out[name] = {
            "I_self": i_ss,
            "I_cross": i_xx,
            "I_sx": i_sx,
            "E_self": e_s,
            "E_cross": e_x,
            "E_sum": e_sum,
            "cos": float(cos),
            "cancellation": float(cancel),
            "delta_E": e_x + i_sx,
            "R": float(ratio),
            "n_shells": float(np.count_nonzero(mask)),
        }
    return out
