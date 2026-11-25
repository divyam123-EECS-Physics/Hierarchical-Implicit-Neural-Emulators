#!/usr/bin/env python3
"""Dense spatial-pooling traces. No checkpoint and no GPU."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "eval"
for entry in (_REPO, _EVAL):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from coarse_lift_ops import LiftedBlocks
from l2_fd_jvp import L2Point
from spatial_trace_ops import identity_ok, pooling_matrices, raw_block_traces, spatial_probe


def _point(u, z) -> L2Point:
    t = torch.ones(u.shape[0], dtype=u.dtype)
    return L2Point(u=u, z=z, t=t, u_next=u.clone(), z_next=z.clone(), stems=(0, 0, 0))


def _step(A, B, C, K):
    mats = [torch.tensor(item, dtype=torch.float64) for item in (A, B, C, K)]

    def step(u, z, _mats=mats):
        fine = _mats[0] @ u.reshape(-1) + _mats[1] @ z.reshape(-1)
        coarse = _mats[2] @ u.reshape(-1) + _mats[3] @ z.reshape(-1)
        return fine.reshape(u.shape), coarse.reshape(z.shape)

    return step


def test_nine_blocks_and_round_trips():
    side, factor = 4, 2
    pool = pooling_matrices(side, factor)
    n_fine, n_coarse = int(pool["N"]), int(pool["M"])
    assert pool["rank_P"] == n_coarse
    rng = np.random.default_rng(7)
    A = rng.normal(size=(n_fine, n_fine))
    B = rng.normal(size=(n_fine, n_coarse))
    C = rng.normal(size=(n_coarse, n_fine))
    K = rng.normal(size=(n_coarse, n_coarse))
    B1 = rng.normal(size=(n_fine, n_coarse))
    C1 = rng.normal(size=(n_coarse, n_fine))
    K1 = rng.normal(size=(n_coarse, n_coarse))
    A1 = rng.normal(size=(n_fine, n_fine))
    traces = raw_block_traces(A, B, C, K, B1, C1, pool)
    assert abs(traces["paq"]) < 1e-8
    assert abs(traces["qap"]) < 1e-8
    assert abs(traces["pap"] + traces["qaq"] - traces["a"]) < 1e-8
    assert abs(traces["fine_p"] + traces["fine_q"] - traces["bc"]) < 1e-8
    assert abs(traces["lat_p"] + traces["lat_q"] - traces["cb"]) < 1e-8
    assert abs(traces["cd_star"] - traces["cd"]) > 1e-3
    wrong = raw_block_traces(A, B, C, K, B, C, pool)
    assert abs(wrong["fine_p"] - traces["fine_p"]) > 1e-3
    assert abs(wrong["lat_p"] - traces["lat_p"]) > 1e-3

    vector = rng.normal(size=n_fine)
    projected = pool["P"] @ vector
    assert not np.isclose(np.linalg.norm(projected), np.linalg.norm(vector))
    assert np.allclose(pool["P"] @ A @ projected, pool["P"] @ (A @ projected))

    blank = torch.zeros(1, 1, side, side, dtype=torch.float64)
    coarse = torch.zeros(1, 1, side // factor, side // factor, dtype=torch.float64)
    first = LiftedBlocks(_step(A, B, C, K), _point(blank, coarse), factor, norm=10.0)
    second = LiftedBlocks(_step(A1, B1, C1, K1), _point(blank.clone(), coarse.clone()), factor, norm=10.0)
    samples = []
    for _ in range(6):
        fine = rng.choice(np.asarray([-1.0, 1.0]), size=(side, side))
        latent = rng.choice(np.asarray([-1.0, 1.0]), size=(side // factor, side // factor))
        got = spatial_probe(first, second, fine, latent, check_actions=True)
        samples.append(got)
        flat = fine.reshape(-1)
        lifted = pool["P"] @ flat
        within = pool["Q"] @ flat
        coarse_flat = latent.reshape(-1)
        assert abs(got["pap"] - lifted @ A @ lifted) < 1e-8
        assert abs(got["qaq"] - within @ A @ within) < 1e-8
        assert abs(got["a"] - flat @ A @ flat) < 1e-8
        assert abs(got["k"] - coarse_flat @ K @ coarse_flat) < 1e-8
        assert abs(got["db"] - coarse_flat @ pool["D"] @ B @ coarse_flat) < 1e-8
        assert abs(got["cd"] - coarse_flat @ C @ pool["D_plus"] @ coarse_flat) < 1e-8
        assert abs(got["fine_p"] - lifted @ B1 @ C @ lifted) < 1e-8
        assert abs(got["fine_q"] - within @ B1 @ C @ within) < 1e-8
        assert abs(got["lat_p"] - coarse_flat @ C1 @ pool["P"] @ B @ coarse_flat) < 1e-8
        assert abs(got["lat_q"] - coarse_flat @ C1 @ pool["Q"] @ B @ coarse_flat) < 1e-8
        assert got["action_rel"] < 1e-8
    from spatial_trace_ops import aggregate_probes

    summary = aggregate_probes(samples, n_fine, n_coarse)
    assert identity_ok(summary)


def test_plot_reads_tables(tmp=None):
    from plot_spatial_traces import plot_available

    root = Path(__file__).resolve().parent / "_spatial_plot_tmp"
    if root.exists():
        import shutil

        shutil.rmtree(root)
    keys = (
        "pap",
        "qaq",
        "a",
        "k",
        "db",
        "cd",
        "fine_p",
        "fine_q",
        "bc",
        "lat_p",
        "lat_q",
        "cb",
    )
    for name, shift in (("l2_k4", 0.01), ("l2_k5", 0.02)):
        folder = root / name
        folder.mkdir(parents=True)
        count = 6
        payload = {
            "sample": np.arange(count),
            "step": np.array([0, 20, 38, 0, 20, 38], dtype=np.float64),
            "stem": np.arange(90000, 90000 + count),
            "N": np.full(count, 16.0),
            "M": np.full(count, 4.0),
            "factor": np.full(count, 2.0),
            "action_rel": np.zeros(count),
        }
        for key in keys:
            raw = shift + 0.001 * np.arange(count)
            payload[f"{key}_raw"] = raw
            payload[f"{key}_se"] = np.full(count, 1e-4)
            payload[f"{key}_norm"] = raw / 4.0
            payload[f"{key}_norm_se"] = np.full(count, 1e-5)
        for name_id in ("id_fine", "id_round_fine", "id_round_lat"):
            payload[f"{name_id}_mean"] = np.zeros(count)
            payload[f"{name_id}_se"] = np.full(count, 1e-6)
        np.savez_compressed(folder / "metrics.npz", **payload)
        (folder / "spatial_meta.json").write_text(
            '{"forcing": %d, "n_probes": 2, "seed": 0, "checkpoint_sha256": "abc"}' % (4 if name.endswith("4") else 5)
        )
    out = root / "out"
    zip_path = root / "out.zip"
    written = plot_available(root, out, zip_path)
    assert (out / "nine_kf4.png").is_file()
    assert (out / "nine_compare.png").is_file()
    assert (out / "base_compare.png").is_file()
    assert (out / "twostep_compare.png").is_file()
    assert zip_path.is_file()
    assert len(written) == 5
    import shutil

    shutil.rmtree(root)


def main() -> None:
    test_nine_blocks_and_round_trips()
    test_plot_reads_tables()
    print("ok")


if __name__ == "__main__":
    main()
