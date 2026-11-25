#!/usr/bin/env python3
"""The pooled-forecast shift must pair coarse output k with fine output k+1."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "eval"
for p in (_REPO, _EVAL):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_l2_pooled_forecast import compare_rollout, same_index_coarse_truth


def _field(value: float, steps: int, size: int) -> np.ndarray:
    return np.full((1, steps, 1, size, size), value, dtype=np.float32)


def _archive() -> dict:
    # Saved index 0 targets fine lead 1 and coarse lead 2.
    # Saved index 1 targets fine lead 2 and coarse lead 3.
    fine_lead1 = _field(1.0, 1, 4)
    fine_lead2 = _field(3.0, 1, 4)
    gt_high = np.concatenate([fine_lead1, fine_lead2], axis=1)
    gt_coarse = np.concatenate([_field(3.0, 1, 2), _field(7.0, 1, 2)], axis=1)
    latent = np.concatenate([_field(10.0, 1, 2), _field(0.0, 1, 2)], axis=1)
    fine_pred = np.concatenate([_field(0.0, 1, 4), _field(5.0, 1, 4)], axis=1)
    saved_mse = np.array([[49.0, 49.0]], dtype=np.float64)
    return {
        "ar_pred_coarse_0": latent,
        "ar_pred_high": fine_pred,
        "gt_high": gt_high,
        "gt_coarse_0": gt_coarse,
        "ar_mse_coarse_0": saved_mse,
        "lead": np.array([1, 2], dtype=np.int64),
        "target_stem": np.array([[11, 22]], dtype=np.int64),
        "norm": np.float64(10.0),
    }


def test_same_index_pairing_fails_and_shift_passes() -> None:
    data = _archive()
    unshifted = same_index_coarse_truth(data["gt_high"], 2)
    assert not np.allclose(unshifted, data["gt_coarse_0"])
    result = compare_rollout(data)
    assert int(result["ds"]) == 2
    assert result["target_lead"].tolist() == [2]
    assert result["target_file_stem"].tolist() == [[22]]
    np.testing.assert_allclose(result["latent_mse"], [[49.0]])
    np.testing.assert_allclose(result["pooled_fine_mse"], [[4.0]])
    np.testing.assert_allclose(result["removed_fraction"], [1.0 - 4.0 / 49.0])
    assert float(result["norm"]) == 10.0


def test_zero_latent_mse_leaves_fraction_undefined() -> None:
    data = _archive()
    data["ar_pred_coarse_0"] = np.concatenate([_field(3.0, 1, 2), _field(0.0, 1, 2)], axis=1)
    data["ar_mse_coarse_0"] = np.array([[0.0, 49.0]], dtype=np.float64)
    result = compare_rollout(data)
    assert np.isnan(result["removed_fraction"][0])


if __name__ == "__main__":
    test_same_index_pairing_fails_and_shift_passes()
    test_zero_latent_mse_leaves_fraction_undefined()
    print("ok")
