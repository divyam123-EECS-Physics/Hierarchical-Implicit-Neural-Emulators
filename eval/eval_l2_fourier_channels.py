#!/usr/bin/env python3
"""Fourier-shell interference on the kf=5 stem-96085 free rollout.

The Jacobian is the model step at the ground-truth state (u_n, D u_{n+1}).
The direction is the saved free-rollout error. Each lead is independent.
Ranks split the lead list and write shell arrays only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
_EVAL = Path(__file__).resolve().parent
for entry in (_REPO, _EVAL):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from energy_metric import EnergyMetric
from eval_stem96085_energy_errors import (
    FrameStore,
    _load_diagnostic,
    _step_fn,
    _to_model,
)
from fourier_channel_shells import shell_interference, signed_shells, support_table
from l2_fd_jvp import jvp_both_u, jvp_both_z, lock_precision, make_point

STEM = 96085
STRIDE = 5
NORM = 10.0
IMG = 256
COARSE = 32
N_SAVED = 62336
N_TOTAL = 77336
FIRST_EXIT = 56127
LAST_ENTRY = 65815
SMOKE_LEADS = (56126, 56127, 60000)
CKPT = "/pscratch/sd/d/divyam/hine_runs/k5/l2/checkpoint-last.pth"
DATA = Path("/global/homes/d/divyam/TACSLAB/k5_data")
SAVED = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off/unstable/stem_96085")
TAIL = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end")
OUT = Path("/pscratch/sd/d/divyam/hine_runs/fourier_channel_analysis/fkx5_stem96085")

SHELL_KEYS = (
    "I_self",
    "I_cross",
    "I_sx",
    "E_self",
    "E_cross",
    "E_sum",
    "identity_residual",
    "cos",
    "cancellation",
    "delta_E",
    "R",
    "denom_cos",
    "denom_cancel",
    "denom_R",
    "L_self",
    "L_cross",
    "delta_signed",
    "signed_self",
    "signed_both",
    "abs_shrinks",
    "E_eps",
    "E_res",
    "I_ref_eps",
    "I_ref_res",
)
SCALAR_KEYS = (
    "field_residual",
    "shell_identity",
    "signed_closure",
    "signed_scale",
)


def sample_leads(smoke: bool) -> np.ndarray:
    if smoke:
        return np.asarray(SMOKE_LEADS, dtype=np.int64)
    coarse = np.arange(0, 77301, 100, dtype=np.int64)
    band = np.arange(54120, 67001, 10, dtype=np.int64)
    return np.array(sorted(set(coarse.tolist()) | set(band.tolist())), dtype=np.int64)


def _phys(tensor: torch.Tensor) -> np.ndarray:
    array = tensor.detach().double().cpu().numpy()
    return np.asarray(array.reshape(array.shape[-2], array.shape[-1]), dtype=np.float64) * NORM


class Forecast:
    """Saved free fields. Lead 0 is the ground-truth initial condition."""

    def __init__(self) -> None:
        self.high = np.load(SAVED / "pred_high.npy", mmap_mode="r")
        self.coarse = np.load(SAVED / "pred_coarse0.npy", mmap_mode="r")
        self.high_tail = np.load(TAIL / "pred_high_tail.npy", mmap_mode="r")
        self.coarse_tail = np.load(TAIL / "pred_coarse0_tail.npy", mmap_mode="r")

    def pair(self, lead: int) -> tuple[np.ndarray, np.ndarray] | None:
        n = int(lead)
        if n == 0:
            return None
        if n <= N_SAVED:
            return self.high[n - 1, 0], self.coarse[n - 1, 0]
        index = n - N_SAVED - 1
        if index < 0 or index >= self.high_tail.shape[0]:
            raise IndexError(f"lead {n} is outside the saved tail")
        return self.high_tail[index, 0], self.coarse_tail[index, 0]


def _grid_record(
    metric: EnergyMetric,
    reference: np.ndarray,
    self_field: np.ndarray,
    cross_field: np.ndarray,
    eps: np.ndarray,
    residual: np.ndarray,
    arrival: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    shells = signed_shells(metric, reference, self_field, cross_field)
    shells["E_eps"] = metric.quad_shells(eps)
    shells["E_res"] = metric.quad_shells(residual)
    shells["I_ref_eps"] = metric.cross_shells(reference, eps)
    shells["I_ref_res"] = metric.cross_shells(reference, residual)
    field_residual = float(np.max(np.abs(arrival - (self_field + cross_field + eps + residual))))
    signed = metric.energy(reference + arrival) - metric.energy(reference)
    signed_from_shells = float(np.sum(metric.cross_shells(reference, arrival)) + metric.energy(arrival))
    scalars = {
        "field_residual": field_residual,
        "shell_identity": float(np.max(np.abs(shells["identity_residual"]))),
        "signed_closure": signed_from_shells - signed,
        "signed_scale": abs(signed),
    }
    kept = {key: np.asarray(shells[key], dtype=np.float64) for key in SHELL_KEYS}
    return kept, scalars


def analyze_lead(model, ema, frames: FrameStore, forecast: Forecast, lead: int, device, dtype, metric_h, metric_l):
    point = make_point(
        [frames.omega(lead), frames.omega(lead + 1), frames.omega(lead + 2)],
        model,
        device,
        dtype,
        NORM,
    )
    step = _step_fn(ema, point)
    current = forecast.pair(lead)
    nxt = forecast.pair(lead + 1)
    if current is None:
        u_hat, z_hat = point.u.detach(), point.z.detach()
    else:
        u_hat = _to_model(current[0], device, dtype)
        z_hat = _to_model(current[1], device, dtype)
    if nxt is None:
        raise RuntimeError(f"arrival lead {lead + 1} is not saved")
    u_next = _to_model(nxt[0], device, dtype)
    z_next = _to_model(nxt[1], device, dtype)
    e_n = u_hat - point.u.detach()
    eta_n = z_hat - point.z.detach()
    e_next = u_next - point.u_next.detach()
    eta_next = z_next - point.z_next.detach()
    action_u, action_c = jvp_both_u(step, point, e_n, 0.0)
    action_b, action_k = jvp_both_z(step, point, eta_n, 0.0)
    with torch.no_grad():
        pred_u, pred_z = step(point.u, point.z)
    eps_u = (pred_u - point.u_next).detach()
    eps_z = (pred_z - point.z_next).detach()
    res_u = (e_next - action_u - action_b - eps_u).detach()
    res_z = (eta_next - action_c - action_k - eps_z).detach()
    fine, fine_scalar = _grid_record(
        metric_h,
        _phys(point.u_next),
        _phys(action_u),
        _phys(action_b),
        _phys(eps_u),
        _phys(res_u),
        _phys(e_next),
    )
    coarse, coarse_scalar = _grid_record(
        metric_l,
        _phys(point.z_next),
        _phys(action_k),
        _phys(action_c),
        _phys(eps_z),
        _phys(res_z),
        _phys(eta_next),
    )
    return fine, coarse, fine_scalar, coarse_scalar


def _shard_path(directory: Path, rank: int) -> Path:
    return directory / "shards" / f"rank{rank:02d}.npz"


def _load_shard(path: Path) -> dict[str, np.ndarray] | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as blob:
        return {key: np.array(blob[key]) for key in blob.files}


def _save_shard(path: Path, payload: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, path)


def _empty_store() -> dict[str, list]:
    store: dict[str, list] = {"input_lead": [], "arrival_lead": []}
    for grid in ("fine", "coarse"):
        for key in SHELL_KEYS:
            store[f"{grid}_{key}"] = []
        for key in SCALAR_KEYS:
            store[f"{grid}_{key}"] = []
    return store


def _append(store: dict[str, list], lead: int, fine: dict, coarse: dict, fine_s: dict, coarse_s: dict) -> None:
    store["input_lead"].append(int(lead))
    store["arrival_lead"].append(int(lead) + 1)
    for key in SHELL_KEYS:
        store[f"fine_{key}"].append(fine[key])
        store[f"coarse_{key}"].append(coarse[key])
    for key in SCALAR_KEYS:
        store[f"fine_{key}"].append(fine_s[key])
        store[f"coarse_{key}"].append(coarse_s[key])


def _pack(store: dict[str, list]) -> dict[str, np.ndarray]:
    payload = {
        "input_lead": np.asarray(store["input_lead"], dtype=np.int64),
        "arrival_lead": np.asarray(store["arrival_lead"], dtype=np.int64),
    }
    for grid in ("fine", "coarse"):
        for key in SHELL_KEYS:
            payload[f"{grid}_{key}"] = np.stack(store[f"{grid}_{key}"]).astype(np.float64)
        for key in SCALAR_KEYS:
            payload[f"{grid}_{key}"] = np.asarray(store[f"{grid}_{key}"], dtype=np.float64)
    return payload


def _store_from_payload(payload: dict[str, np.ndarray]) -> dict[str, list]:
    store = _empty_store()
    leads = np.asarray(payload["input_lead"], dtype=np.int64)
    for index, lead in enumerate(leads.tolist()):
        store["input_lead"].append(int(lead))
        store["arrival_lead"].append(int(lead) + 1)
        for grid in ("fine", "coarse"):
            for key in SHELL_KEYS:
                store[f"{grid}_{key}"].append(np.asarray(payload[f"{grid}_{key}"][index], dtype=np.float64))
            for key in SCALAR_KEYS:
                store[f"{grid}_{key}"].append(float(payload[f"{grid}_{key}"][index]))
    return store


def _closures_ok(fine_s: dict, coarse_s: dict) -> bool:
    for scalars in (fine_s, coarse_s):
        if abs(scalars["field_residual"]) > 1e-5:
            return False
        if abs(scalars["shell_identity"]) > 1e-6:
            return False
        if abs(scalars["signed_closure"]) > 1e-5 + 1e-6 * max(scalars["signed_scale"], 1.0):
            return False
    return True


def run_compute(smoke: bool, rank: int, n_ranks: int, device: torch.device) -> None:
    lock_precision()
    directory = OUT / "smoke" if smoke else OUT
    leads = sample_leads(smoke)
    if smoke:
        mine = leads
        rank = 0
        n_ranks = 1
    else:
        mine = leads[rank::n_ranks]
    path = _shard_path(directory, rank)
    existing = _load_shard(path)
    store = _store_from_payload(existing) if existing is not None else _empty_store()
    done = set(int(v) for v in store["input_lead"])
    pending = [int(lead) for lead in mine.tolist() if int(lead) not in done]
    print(
        f"rank {rank}/{n_ranks} pending {len(pending)} of {mine.size} "
        f"tf32={torch.backends.cuda.matmul.allow_tf32}",
        flush=True,
    )
    if not pending:
        print(f"rank {rank} already complete", flush=True)
        return
    model, ema, dtype = _load_diagnostic(CKPT, device, "float64")
    frames = FrameStore(DATA, STEM, STRIDE)
    forecast = Forecast()
    metric_h = EnergyMetric(IMG, IMG)
    metric_l = EnergyMetric(COARSE, COARSE)
    failures = []
    started = time.time()
    for count, lead in enumerate(pending, start=1):
        t0 = time.perf_counter()
        fine, coarse, fine_s, coarse_s = analyze_lead(
            model, ema, frames, forecast, lead, device, dtype, metric_h, metric_l
        )
        ok = _closures_ok(fine_s, coarse_s)
        if not ok:
            failures.append(lead)
        _append(store, lead, fine, coarse, fine_s, coarse_s)
        if count == 1 or count % 10 == 0 or count == len(pending):
            _save_shard(path, _pack(store))
        print(
            f"rank {rank} lead {lead} {time.perf_counter() - t0:.2f}s "
            f"fine_id={fine_s['shell_identity']:.2e} coarse_id={coarse_s['shell_identity']:.2e} "
            f"field={fine_s['field_residual']:.2e}",
            flush=True,
        )
    _save_shard(path, _pack(store))
    meta = {
        "rank": rank,
        "n_ranks": n_ranks,
        "n_done": len(store["input_lead"]),
        "failures": failures,
        "seconds": time.time() - started,
        "linearization": "teacher-forced ground truth (u_n, D u_{n+1})",
        "direction": "free-rollout error e_n, eta_n",
    }
    (path.with_suffix(".json")).write_text(json.dumps(meta, indent=2) + "\n")
    print(f"rank {rank} wrote {path} failures={failures}", flush=True)
    if failures:
        raise SystemExit(2)


def merge_shards(smoke: bool) -> Path:
    directory = OUT / "smoke" if smoke else OUT
    leads = sample_leads(smoke)
    paths = sorted((directory / "shards").glob("rank*.npz"))
    if not paths:
        raise RuntimeError(f"no shards in {directory / 'shards'}")
    parts = [_load_shard(path) for path in paths]
    order = np.argsort(np.concatenate([part["input_lead"] for part in parts]))
    merged = {"input_lead": np.concatenate([part["input_lead"] for part in parts])[order]}
    merged["arrival_lead"] = merged["input_lead"] + 1
    for part in parts:
        for key in SHELL_KEYS:
            for grid in ("fine", "coarse"):
                name = f"{grid}_{key}"
                if name not in merged:
                    merged[name] = []
        for key in SCALAR_KEYS:
            for grid in ("fine", "coarse"):
                name = f"{grid}_{key}"
                if name not in merged:
                    merged[name] = []
    collected: dict[str, list] = {}
    for part in parts:
        for key, value in part.items():
            if key in ("input_lead", "arrival_lead"):
                continue
            collected.setdefault(key, []).append(value)
    for key, chunks in collected.items():
        merged[key] = np.concatenate(chunks)[order]
    found = merged["input_lead"]
    if found.size != np.unique(found).size:
        raise RuntimeError("duplicate leads in the shards")
    missing = sorted(set(leads.tolist()) - set(found.tolist()))
    if missing:
        raise RuntimeError(f"missing {len(missing)} leads, first {missing[:8]}")
    fine = EnergyMetric(IMG, IMG)
    coarse = EnergyMetric(COARSE, COARSE)
    table = support_table(fine, coarse)
    merged["shell_k"] = table["k"]
    merged["shell_kind"] = np.asarray(table["kind"])
    merged["fine_count"] = table["fine_count"]
    merged["coarse_count"] = table["coarse_count"]
    merged["axis_nyquist_fine"] = table["axis_nyquist_fine"]
    merged["axis_nyquist_coarse"] = table["axis_nyquist_coarse"]
    merged["corner_fine"] = table["corner_fine"]
    merged["corner_coarse"] = table["corner_coarse"]
    dest = directory / "shells.npz"
    _save_shard(dest, merged)
    print(f"merged {found.size} leads to {dest}", flush=True)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "compute", "merge", "plot"), required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--n-ranks", type=int, default=1)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.mode == "plot":
        sys.path.insert(0, str(_REPO / "plotting"))
        from plot_l2_fourier_channels import plot_case

        plot_case(OUT / "shells.npz", OUT / "plots", Path("/global/homes/d/divyam/fourier_channel_analysis_plots.zip"))
        return
    if args.mode == "merge":
        merge_shards(False)
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda was requested and is not available")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(0)
    run_compute(args.mode == "smoke", int(args.rank), int(args.n_ranks), device)
    if args.mode == "smoke":
        merge_shards(True)
        shard = _load_shard(OUT / "smoke" / "shells.npz")
        worst = max(
            float(np.max(np.abs(shard["fine_shell_identity"]))),
            float(np.max(np.abs(shard["coarse_shell_identity"]))),
            float(np.max(np.abs(shard["fine_field_residual"]))),
            float(np.max(np.abs(shard["coarse_field_residual"]))),
        )
        print(f"smoke worst residual {worst:.3e}", flush=True)
        if worst > 1e-5:
            raise SystemExit(2)
    print("FOURIER_CHANNELS_DONE", flush=True)


if __name__ == "__main__":
    main()
