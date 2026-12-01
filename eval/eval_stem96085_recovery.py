#!/usr/bin/env python3
"""Run the stem-96085 consistency-coordinate diagnostics and merge audited shards."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from functools import cached_property, lru_cache, partial
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from coarse_lift_ops import D_numpy, D_dagger_numpy, Q_numpy, inspect_checkpoint_downsampler
from energy_metric import EnergyMetric
from eval_jacobian_frame_spectrum import spectrum
from eval_jacobian_frame_sv import largest_singular_values
from eval_stem96085_energy_errors import FrameStore, _load_rollout
from eval_stem96085_jacobian_modes import (
    BASE, CKPT, DATA, DNS_DIR, FACTOR, NORM, ROOT as LEGACY, SAVED, Rollout, stem_of,
)
from l2_fd_jvp import model_step

OUTPUT = BASE.parent / "stem96085_recovery_consistency"
LO, HI = 55999, 65943
EXIT, KE_PEAK, ENTRY = 56127, 60616, 65815
PILOT_LEADS = (EXIT, KE_PEAK, 62336, 62337, ENTRY)
BASES = ("dns", "prediction", "corrected")
HORIZONS = (1, 2, 4, 8)
DELAYS = (0, 1, 2, 4)
SEED = 96085
DT = 0.05
PROBES = 32
TRIAL_STEPS = 128
BUDGET_TOL = 1e-5
ALGEBRA_TOL = 1e-8
SPECTRAL_NAMES = (
    "A", "B", "C", "K", "minimal", "augmented", "increment",
    "DAD", "CD", "DB_I", "direct", "coarse_only", "Q_direct", "two_call",
    "BC_frozen", "BC_next", "lift", "revision", "CB_P", "CB_Q",
    "latent_0", "latent_1", "latent_2", "latent_4",
    "latent_frozen_0", "latent_frozen_1", "latent_frozen_2", "latent_frozen_4",
)


def atomic(path, write, mode="wb"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            write(tmp)
            tmp.close()
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)


def save_npz(path, **data):
    atomic(path, lambda f: np.savez(f, **data))


def save_json(path, data):
    atomic(path, lambda f: json.dump(data, f, indent=2, allow_nan=False), "w")


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _digest(f)


def _digest(f):
    result = hashlib.sha256()
    for chunk in iter(lambda: f.read(1 << 20), b""):
        result.update(chunk)
    return result.hexdigest()


def provenance():
    def git(*argv):
        return subprocess.check_output(["git", *argv], cwd=REPO, text=True).strip()

    checkpoint = Path(CKPT)
    wrapper = REPO / "nersc_job_launchers" / "eval_stem96085_recovery.sh"
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest(checkpoint),
        "git_head": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"),
        "runner_sha256": digest(Path(__file__)),
        "wrapper_sha256": digest(wrapper),
        "paths": {"prefix": str(SAVED), "tail": str(BASE), "dns": str(DATA),
                  "legacy_dns": str(DNS_DIR), "legacy_modes": str(LEGACY)},
        "precision": {"forward": "float32 TF32 off batch one, float64 budget arithmetic",
                      "directional": "float32 autodiff, float64 RMS arithmetic",
                      "spectrum": "float32 autodiff and ARPACK, RMS block metric",
                      "trial": "float32 TF32 off batch one, float64 physical diagnostics"},
        "archive_prefix_batch_ics": 10,
        "seed": SEED, "probes": PROBES, "dt": DT, "factor": FACTOR,
        "vorticity_scale": NORM, "algebra_tolerance": ALGEBRA_TOL,
        "finite_tolerance": BUDGET_TOL,
    }


def read_leads(path):
    with np.load(path) as blob:
        return set(map(int, blob["leads"]))


def make_manifest(path, forward_shards, directional_shards, spectral_shards, pilot=False):
    if path.exists():
        raise FileExistsError(f"manifest already exists: {path}")
    with np.load(BASE / "energy.npz") as blob:
        leads, energy = blob["lead"], blob["high_E"]
        mu, sigma = float(blob["mu_E"]), float(blob["sigma_E"])
        exits = [int(n) for n in blob["exit_lead"] if LO <= n <= HI]
        entries = [int(n) for n in blob["entry_lead"] if LO <= n <= HI]
        if not np.array_equal(blob["stem_at_lead"], stem_of(0) + 5 * leads):
            raise ValueError("saved lead/stem mapping mismatch")
    band = (mu - 5 * sigma, mu + 5 * sigma)
    inside = (energy >= band[0]) & (energy <= band[1])
    derived_exits = leads[1:][inside[:-1] & ~inside[1:]]
    derived_entries = leads[1:][~inside[:-1] & inside[1:]]
    window = (leads >= LO) & (leads <= HI)
    if (exits[0], entries[-1], int(leads[window][np.argmax(energy[window])])) != (EXIT, ENTRY, KE_PEAK):
        raise ValueError("historical markers do not match the handoff")
    for saved, derived in ((exits, derived_exits), (entries, derived_entries)):
        if not np.array_equal(saved, derived[(derived >= LO) & (derived <= HI)]):
            raise ValueError("historical crossings do not match the saved energy")

    rollout = Rollout()
    dense = list(range(LO, HI + 1))
    losses = np.array([sq(pool(rollout.high(n)) - rollout.coarse(n - 1)) for n in dense])
    chi_peak = dense[int(np.argmax(losses))]
    within_energy_band = np.flatnonzero(inside[window])
    chi_peak_in_energy_band = dense[within_energy_band[np.argmax(losses[within_energy_band])]]
    in_excursion = np.flatnonzero((leads[window] >= EXIT) & (leads[window] <= ENTRY))
    chi_peak_in_excursion = dense[in_excursion[np.argmax(losses[in_excursion])]]
    legacy = {}
    for mode, source in (
        ("dns", DNS_DIR / "eigs_uu.npz"),
        ("prediction", LEGACY / "prediction" / "consistency_ops.npz"),
        ("corrected", LEGACY / "consistency" / "consistency_ops.npz"),
    ):
        legacy[mode] = sorted(n for n in read_leads(source) if LO <= n <= HI)
    union = set().union(*legacy.values())
    boundaries = {n + j for n in (EXIT, ENTRY) for j in (-1, 0, 1)}
    landmarks = sorted(boundaries | {KE_PEAK, chi_peak} | union)
    directional = sorted(set(range(56000, HI + 1, 100)) | set(landmarks) | {LO, HI})
    if pilot:
        dense, directional, landmarks = sorted({*PILOT_LEADS, chi_peak}), [KE_PEAK], [KE_PEAK]

    tasks = []

    def append(family, n, shard, base="", operator="", solve=""):
        key = ".".join(str(s) for s in (family, n, base, operator, solve) if s != "")
        tasks.append(dict(id=key, family=family, lead=int(n), stem=stem_of(n),
                          shard=int(shard), base=base, operator=operator, solve=solve))

    for rank, chunk in enumerate(np.array_split(dense, forward_shards)):
        for n in chunk:
            append("forward", n, rank)
    for i, n in enumerate(directional):
        append("directional", n, i % directional_shards)
    spectral_index = 0
    for i, n in enumerate(landmarks):
        append("trial", n, i % forward_shards)
        for base in BASES:
            if pilot and base != "prediction":
                continue
            for name in (("DAD", "A", "minimal", "ordered_8") if pilot else
                         SPECTRAL_NAMES + tuple(f"ordered_{h}" for h in HORIZONS if base == "prediction")):
                solves = ["sv"]
                if name not in ("B", "C") and not name.startswith("ordered_"):
                    solves.append("eig")
                for solve in solves:
                    append("spectrum", n, spectral_index % spectral_shards, base, name, solve)
                    spectral_index += 1
            append("spectrum", n, spectral_index % spectral_shards, base, "probes", "trace")
            spectral_index += 1
    if not pilot:
        # Balance independent solves across workers. Relative costs track the
        # number of network actions per Krylov iteration and the pilot timings.
        work = np.zeros(spectral_shards)
        spectral_tasks = [task for task in tasks if task["family"] == "spectrum"]
        for task in sorted(spectral_tasks, key=spectral_cost, reverse=True):
            worker = int(work.argmin())
            task["shard"] = worker
            work[worker] += spectral_cost(task)
    manifest = {
        "version": 1, "pilot": pilot, "provenance": provenance(),
        "band": list(band), "energy_scale": sigma, "consistency_scale": float(np.sqrt(np.median(losses))),
        "markers": {"first_exit": EXIT, "ke_peak": KE_PEAK, "last_reentry": ENTRY,
                    "chi_peak": chi_peak, "chi_peak_ke_in_band": int(chi_peak_in_energy_band),
                    "chi_peak_in_excursion": int(chi_peak_in_excursion),
                    "exits": exits, "entries": entries},
        "archived_l_chi_max": float(losses.max()), "legacy_leads": legacy,
        "dense": dense, "directional": directional, "landmarks": landmarks,
        "shards": {"forward": forward_shards, "trial": forward_shards,
                   "directional": directional_shards, "spectrum": spectral_shards},
        "tasks": tasks,
    }
    save_json(path, manifest)
    print(f"manifest {path} markers={ {k: v for k, v in manifest['markers'].items() if not isinstance(v, list)} } "
          f"dense={len(dense)} directional={len(directional)} landmarks={len(landmarks)} tasks={len(tasks)}")
    return manifest


def spectral_cost(task):
    name, solve = task["operator"], task["solve"]
    if solve == "trace":
        return 400
    if name.startswith("ordered_"):
        return 11 * int(name.split("_")[-1])
    if name.startswith("latent_"):
        calls = 2 + int(name.split("_")[-1])
    elif name in ("direct", "coarse_only", "Q_direct", "two_call", "BC_frozen", "BC_next", "revision", "CB_P", "CB_Q"):
        calls = 2
    else:
        calls = 1
    return calls * (25 if solve == "sv" else 15)


pool = partial(D_numpy, factor=FACTOR)
lift = partial(D_dagger_numpy, factor=FACTOR)
unresolved = partial(Q_numpy, factor=FACTOR)


def dot(a, b):
    return float(np.mean(np.multiply(a, b, dtype=np.float64)))


def sq(a):
    return dot(a, a)


def rms(a):
    return np.sqrt(sq(a))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def joint_dot(a, b):
    return sum(dot(x, y) for x, y in zip(a, b, strict=True))


def norm(a):
    return np.sqrt(joint_dot(a, a))


def relative(delta, *scales):
    return float(delta / max(*scales, 1e-12))


def closure(value, *terms):
    return relative(abs(value - sum(terms)), abs(value), sum(map(abs, terms)))


def require_close(label, errors, tol):
    worst = max(errors)
    if not np.isfinite(errors).all() or worst >= tol:
        raise ArithmeticError(f"{label} closure {worst:.3e} (tolerance {tol:g})")
    return worst


@dataclass(frozen=True)
class State:
    """Physical ordering of the augmented state, in model units."""

    u: np.ndarray
    now: np.ndarray
    future: np.ndarray

    @cached_property
    def chi(self):
        return self.u - lift(self.now)

    @cached_property
    def d(self):
        return pool(self.chi)

    @property
    def minimal(self):
        return self.u, self.future

    @property
    def augmented(self):
        return self.chi, self.now, self.future

    @cached_property
    def corrected(self):
        return State(self.u - lift(self.d), self.now, self.future)


def advance_augmented(step, chi, now, future, factor=FACTOR):
    u_next, z_next = step(chi + D_dagger_numpy(now, factor), future)
    return u_next - D_dagger_numpy(future, factor), future, z_next


@lru_cache(maxsize=2)
def metric(size):
    return EnergyMetric(size, size)


def energy(u):
    return metric(u.shape[-1]).energy(NORM * u)


def energy_cross(u, v):
    return NORM**2 * metric(u.shape[-1]).inner_G(u, v)


def enstrophy(u):
    return 0.5 * NORM**2 * sq(u)


def band_distance(value, band):
    return float(value - np.clip(value, *band))


class Experiment:
    def __init__(self, device, manifest):
        self.manifest = manifest
        self.band = manifest["band"]
        self.rollout = Rollout()
        self.truth = FrameStore(DATA, stem_of(0), 5)
        with np.load(BASE / "energy.npz") as blob:
            self.saved_ke = blob["high_E"]
        self.device = torch.device(device)
        model, self.ema, self.dtype = _load_rollout(CKPT, self.device)
        self.ema.requires_grad_(False)
        info = inspect_checkpoint_downsampler(model)
        if not info.ok or info.factor != FACTOR:
            raise ValueError(info.message)
        print(f"downsampler={info} dtype={self.dtype} device={self.device}", flush=True)
        self.clock = torch.ones(1, device=self.device, dtype=self.dtype)

    def tensor(self, a):
        return torch.as_tensor(np.ascontiguousarray(a), device=self.device, dtype=self.dtype)[None, None]

    def forward_tensor(self, u, z):
        return model_step(self.ema, u, z, self.clock)

    @torch.no_grad()
    def step(self, u, z):
        return tuple(t[0, 0].detach().cpu().numpy().astype(np.float64)
                     for t in self.forward_tensor(self.tensor(u), self.tensor(z)))

    @lru_cache(maxsize=20)
    def archive(self, n):
        return State(self.rollout.high(n), self.rollout.coarse(n - 1), self.rollout.coarse(n))

    @lru_cache(maxsize=20)
    def dns(self, n):
        return State(self.truth.omega(n).astype(np.float64) / NORM, self.dns_pool(n), self.dns_pool(n + 1))

    @lru_cache(maxsize=24)
    def dns_pool(self, n):
        return pool(self.truth.omega(n).astype(np.float64) / NORM)

    def point(self, n, base):
        if base == "dns":
            return self.dns(n)
        archived = self.archive(n)
        return archived if base == "prediction" else archived.corrected

    @lru_cache(maxsize=20)
    def replay(self, n):
        p = self.archive(n)
        return State(*self._shift(p, self.step(*p.minimal)))

    @staticmethod
    def _shift(point, outputs):
        return outputs[0], point.future, outputs[1]

    def advance(self, state):
        return State(*self._shift(state, self.step(*state.minimal)))

    def finite(self, n, fields=False, check_map=False):
        p, prev = self.archive(n), self.archive(n - 1)
        a1, a2 = self.archive(n + 1), self.archive(n + 2)
        corrected = p.corrected
        out, prev_out = self.replay(n), self.replay(n - 1)
        c1 = self.advance(corrected)
        temporal_mixed = self.step(p.u, p.now)
        temporal_fine = sub(temporal_mixed, prev_out.minimal)
        temporal_latent = sub(out.minimal, temporal_mixed)
        temporal_d_fine = pool(temporal_fine[0])
        temporal_d_latent = pool(temporal_latent[0]) - (p.future - p.now)
        temporal_d_replay = (a1.d - out.d) - (p.d - prev_out.d)
        signed_weight = a1.d + p.d
        t_fine, t_latent, t_replay = (dot(signed_weight, v) for v in
                                     (temporal_d_fine, temporal_d_latent, temporal_d_replay))

        generation = c1.d
        propagation = pool(out.u - c1.u)
        replay = a1.d - out.d
        l_chi, l_next, l_replay = sq(p.d), sq(a1.d), sq(out.d)
        gen, prop = sq(generation), sq(propagation) - l_chi
        interference = 2 * dot(generation, propagation)
        replay_loss = dot(a1.d + out.d, replay)

        p2, c2 = self.advance(out), self.advance(c1)
        mixed2 = self.step(out.u, c1.future)
        direct = pool(mixed2[0] - c2.u)
        delayed = pool(p2.u - mixed2[0]) - (out.future - c1.future)
        replay2 = a2.d - p2.d
        two_call = p2.d - c2.d
        two_finite_interference = 2 * dot(direct, delayed)
        two_direct_signed = dot(p2.d + c2.d, direct)
        two_latent_signed = dot(p2.d + c2.d, delayed)
        two_replay_signed = dot(a2.d + p2.d, replay2)
        ep, ea, er, ec = map(energy, (p.u, a1.u, out.u, c1.u))
        b, b_next = band_distance(ep, self.band), band_distance(ea, self.band)
        se2, sc2 = self.manifest["energy_scale"]**2, self.manifest["consistency_scale"]**2
        coarse_energy = energy(p.now) - energy(pool(p.u))
        errors = {
            "correction": relative(rms(corrected.d), rms(p.now)),
            "q_preservation": relative(rms(unresolved(p.u) - unresolved(corrected.u)), rms(unresolved(p.u))),
            "generation_vector": relative(rms(out.d - generation - propagation), rms(out.d), rms(generation), rms(propagation)),
            "generation_loss": closure(l_replay - l_chi, gen, prop, interference),
            "archive_loss": closure(l_next - l_chi, gen, prop, interference, replay_loss),
            "temporal_vector": relative(rms(a1.d - p.d - temporal_d_fine - temporal_d_latent - temporal_d_replay),
                                        rms(a1.d - p.d), rms(temporal_d_fine), rms(temporal_d_latent)),
            "temporal_loss": closure(l_next - l_chi, t_fine, t_latent, t_replay),
            "two_call_vector": relative(rms(a2.d - c2.d - direct - delayed - replay2),
                                        rms(a2.d - c2.d), rms(direct), rms(delayed)),
            "two_call_loss": closure(sq(a2.d) - sq(c2.d), two_direct_signed, two_latent_signed, two_replay_signed),
            "coarse_energy": closure(coarse_energy, -0.5 * energy_cross(p.now + pool(p.u), p.d)),
            "energy_retention": closure(er - ec, 0.5 * energy_cross(out.u + c1.u, out.u - c1.u)),
            "energy_drift": closure(ea - ep, 0.5 * energy_cross(a1.u + p.u, a1.u - p.u)),
            "archive_energy_index": relative(abs(ep - self.saved_ke[n - 1]), abs(ep)),
            "archive_successor_energy_index": relative(abs(ea - self.saved_ke[n]), abs(ea)),
        }
        if check_map:
            aug = advance_augmented(self.step, *p.augmented)
            errors["exact_map"] = relative(norm(sub(aug, out.augmented)), norm(out.augmented))
            if not np.array_equal(a1.now, p.future) or not np.array_equal(a2.now, a1.future):
                raise ValueError("archive latent indexing failed")
        worst = require_close(f"lead {n}", list(errors.values()), BUDGET_TOL)
        data = dict(
            l_chi=l_chi, l_chi_next=l_next, l_chi_replayed_next=l_replay,
            generation=gen, propagation=prop, interference=interference,
            replay_loss=replay_loss, delta_l_chi=l_next - l_chi,
            d_rms_phys=NORM * rms(p.d), chi_rms_phys=NORM * rms(p.chi),
            q_chi_rms_phys=NORM * rms(unresolved(p.chi)),
            temporal_fine_loss=t_fine, temporal_latent_loss=t_latent, temporal_replay_loss=t_replay,
            two_direct_rms_phys=NORM * rms(direct), two_latent_rms_phys=NORM * rms(delayed),
            two_interference=two_finite_interference, two_net_feedback=sq(delayed) + two_finite_interference,
            two_direct_loss=two_direct_signed, two_latent_loss=two_latent_signed,
            two_replay_loss=two_replay_signed, two_replay_d_rms_phys=NORM * rms(replay2),
            two_call_finite_gain=relative(rms(two_call), rms(p.d)),
            replay_u_rms_phys=NORM * rms(a1.u - out.u),
            replay_z_rms_phys=NORM * rms(a1.future - out.future),
            replay_d_rms_phys=NORM * rms(replay),
            prev_replay_u_rms_phys=NORM * rms(prev_out.u - p.u),
            prev_replay_z_rms_phys=NORM * rms(prev_out.future - p.future),
            ke=ep, ke_next=ea, ke_replay_next=er, ke_corrected_next=ec, ke_drift=ea - ep,
            ke_archive=float(self.saved_ke[n - 1]),
            finite_ke_retention=er - ec, archive_ke_retention=ea - ec, replay_ke=ea - er,
            coarse_ke_discrepancy=coarse_energy, enstrophy=enstrophy(p.u),
            enstrophy_next=enstrophy(a1.u), enstrophy_corrected_next=enstrophy(c1.u),
            band_distance=b, band_distance_next=b_next, band_component=b**2 / se2,
            consistency_component=l_chi / sc2, V=b**2 / se2 + l_chi / sc2,
            V_next=b_next**2 / se2 + l_next / sc2,
            delta_band_component=(b_next**2 - b**2) / se2, delta_consistency_component=(l_next - l_chi) / sc2,
            max_closure=worst,
        )
        data.update({f"closure_{key}": val for key, val in errors.items()})
        if fields:
            vectors = dict(chi=p.chi, disagreement=p.d, generation=generation, propagation=propagation,
                           replay=replay, temporal_fine=temporal_d_fine, temporal_latent=temporal_d_latent,
                           two_fine=direct, two_latent=delayed, two_replay=replay2, two_total=two_call)
            data.update({f"field_{key}_phys": (NORM * val).astype(np.float32) for key, val in vectors.items()})
        return data


@dataclass(frozen=True)
class Operator:
    """Block actions and adjoints for the sum of squared grid RMS norms."""

    source: tuple
    target: tuple
    mv: object
    rm: object

    def __matmul__(self, right):
        if right.target != self.source:
            raise ValueError("incompatible operator composition")
        return Operator(right.source, self.target,
                        lambda x: self.mv(right.mv(x)), lambda y: right.rm(self.rm(y)))

    def __sub__(self, right):
        if self.source != right.source or self.target != right.target:
            raise ValueError("incompatible operator difference")
        return Operator(self.source, self.target,
                        lambda x: sub(self.mv(x), right.mv(x)), lambda y: sub(self.rm(y), right.rm(y)))

    def __add__(self, right):
        if self.source != right.source or self.target != right.target:
            raise ValueError("incompatible operator sum")
        return Operator(self.source, self.target,
                        lambda x: tuple(a + b for a, b in zip(self.mv(x), right.mv(x), strict=True)),
                        lambda y: tuple(a + b for a, b in zip(self.rm(y), right.rm(y), strict=True)))

    def actions(self):
        return (
            lambda x: pack(self.mv(unpack(x, self.source))).astype(np.float32),
            lambda y: pack(self.rm(unpack(y, self.target))).astype(np.float32),
        )


def pack(blocks):
    return np.concatenate([x.ravel() / np.sqrt(x.size) for x in blocks])


def unpack(flat, shapes):
    blocks, offset = [], 0
    for shape in shapes:
        size = int(np.prod(shape))
        blocks.append(flat[offset:offset + size].astype(np.float64).reshape(shape) * np.sqrt(size))
        offset += size
    return tuple(blocks)


def identity(shapes):
    return Operator(shapes, shapes, lambda x: x, lambda y: y)


def block(j, i, o):
    def insert(x, shapes, index):
        return tuple(x[0] if k == index else np.zeros(shape) for k, shape in enumerate(shapes))

    return Operator((j.source[i],), (j.target[o],),
                    lambda x: (j.mv(insert(x, j.source, i))[o],),
                    lambda y: (j.rm(insert(y, j.target, o))[i],))


def restrict_lift(j, factor):
    fine, coarse = j.source
    return Operator((fine,), (coarse,), lambda x: (D_numpy(x[0], factor),),
                    lambda y: (D_dagger_numpy(y[0], factor),))


def augmented(j, factor):
    d = restrict_lift(j, factor)
    fine, coarse = j.source

    def mv(x):
        chi, now, future = x
        du, dz = j.mv((chi + d.rm((now,))[0], future))
        return du - d.rm((future,))[0], future, dz

    def rm(y):
        chi_bar, now_bar, future_bar = y
        u_bar, z_bar = j.rm((chi_bar, future_bar))
        return u_bar, d.mv((u_bar,))[0], z_bar + now_bar - d.mv((chi_bar,))[0]

    return Operator((fine, coarse, coarse), (fine, coarse, coarse), mv, rm)


def ordered(ops):
    product = ops[0]
    for op in ops[1:]:
        product = op @ product
    return product


def network_jacobian(exp, point):
    primals = tuple(map(exp.tensor, point.minimal))
    shapes = tuple(x.shape for x in point.minimal)
    sizes = tuple(int(np.prod(shape)) for shape in shapes)

    def numpy(tensors):
        return tuple(x[0, 0].detach().cpu().numpy().astype(np.float64) for x in tensors)

    def mv(x):
        tangents = tuple(map(exp.tensor, x))
        _, result = torch.autograd.functional.jvp(exp.forward_tensor, primals, tangents)
        return numpy(result)

    def rm(y):
        # VJP is Euclidean in the native tensors. Convert each input and output metric.
        cotangents = tuple(exp.tensor(x / n) for x, n in zip(y, sizes, strict=True))
        _, result = torch.autograd.functional.vjp(exp.forward_tensor, primals, cotangents)
        return tuple(x * n for x, n in zip(numpy(result), sizes, strict=True))

    return Operator(shapes, shapes, mv, rm)


class LocalOperators:
    def __init__(self, exp, lead, base):
        self.exp, self.lead, self.base = exp, lead, base

    @lru_cache(maxsize=128)
    def jac(self, offset=0):
        return network_jacobian(self.exp, self.exp.point(self.lead + offset, self.base))

    @lru_cache(maxsize=256)
    def blocks(self, offset=0):
        j = self.jac(offset)
        return {name: block(j, i, o) for name, i, o in
                (("A", 0, 0), ("B", 1, 0), ("C", 0, 1), ("K", 1, 1))}

    @cached_property
    def named(self):
        j = self.jac()
        d = restrict_lift(j, FACTOR)
        ell = Operator(d.target, d.source, d.rm, d.mv)
        i = identity(d.target)
        a, b, c, k = (self.blocks()[name] for name in ("A", "B", "C", "K"))
        an, bn = (self.blocks(1)[name] for name in ("A", "B"))
        q = identity(d.source) - ell @ d
        dad = d @ a @ ell
        direct = d @ an @ a @ ell
        coarse_only = d @ an @ ell @ dad
        aug = augmented(j, FACTOR)
        aug_pair = ordered([aug, augmented(self.jac(1), FACTOR)])
        from_coarse = Operator(
            d.target, aug.source, lambda x: (ell.mv(x)[0], np.zeros(d.target[0]), np.zeros(d.target[0])),
            lambda y: d.mv((y[0],)),
        )
        two_call = Operator(
            aug.target, d.target, lambda x: d.mv((x[0],)),
            lambda y: (ell.mv(y)[0], np.zeros(d.target[0]), np.zeros(d.target[0])),
        ) @ aug_pair @ from_coarse
        return {
            "A": a, "B": b, "C": c, "K": k, "minimal": j, "augmented": aug,
            "increment": aug - identity(aug.source),
            "DAD": dad, "CD": c @ ell, "DB_I": d @ b - i, "direct": direct,
            "coarse_only": coarse_only, "Q_direct": d @ an @ q @ a @ ell,
            "two_call": two_call, "BC_frozen": b @ c, "BC_next": bn @ c,
            "lift": ell @ c, "revision": (bn - ell) @ c,
            "CB_P": c @ ell @ d @ b, "CB_Q": c @ q @ b,
        }

    def get(self, name):
        if name.startswith("ordered_"):
            h = int(name.split("_")[-1])
            return ordered([self.jac(i) for i in range(h)])
        if name.startswith("latent_"):
            frozen = name.startswith("latent_frozen_")
            j = int(name.split("_")[-1])
            d = restrict_lift(self.jac(), FACTOR)
            b = self.blocks(0 if frozen else j + 1)["B"]
            response = self.named["CD"]
            for k in range(1, j + 1):
                response = self.blocks(0 if frozen else k)["K"] @ response
            return (d @ b - identity(d.target)) @ response
        return self.named[name]


def compare(target, estimate, direction):
    target_norm, estimate_norm, direction_norm = map(norm, (target, estimate, direction))
    return np.asarray([
        NORM * target_norm, NORM * estimate_norm, NORM * norm(sub(target, estimate)),
        relative(norm(sub(target, estimate)), target_norm),
        joint_dot(target, estimate) / (target_norm * estimate_norm) if target_norm * estimate_norm else np.nan,
        relative(target_norm, direction_norm), relative(estimate_norm, direction_norm),
    ])


def curvature(exp, base, v, step_size=0.25):
    plus = tuple(x + step_size * y for x, y in zip(base, v, strict=True))
    minus = tuple(x - step_size * y for x, y in zip(base, v, strict=True))
    fp, fm, f0 = exp.step(*plus), exp.step(*minus), exp.step(*base)
    return tuple(((p - f) + (m - f)) / (step_size**2) for p, m, f in zip(fp, fm, f0, strict=True))


def decorrelation(actual, reference):
    pa, pr = actual - actual.mean(), reference - reference.mean()
    sp, sr = rms(pa), rms(pr)
    r = dot(pa, pr) / (sp * sr) if sp * sr else np.nan
    mean_sq = float((actual.mean() - reference.mean())**2)
    covariance = -2 * dot(pa, pr)
    mse = sq(actual - reference)
    return np.asarray([NORM**2 * mse, NORM**2 * mean_sq, NORM**2 * sp**2, NORM**2 * sr**2,
                       r, NORM**2 * covariance, closure(mse, mean_sq, sp**2, sr**2, covariance)])


def export_fields(payload, prefix, arrays):
    for j, field in enumerate(arrays):
        payload[f"field_{prefix}_{j}_phys"] = (NORM * field).astype(np.float32)


def loss_signs(current, finite, estimate):
    start = norm(current)**2
    return np.sign([norm(finite)**2 - start, norm(estimate)**2 - start]).astype(np.int8)


def short_raw_propagation(exp, lead):
    """Propagate the initial error, teacher injection, Taylor remainder and replay."""
    times = np.arange(5)
    result = {}
    for mode in ("dns", "prediction"):
        p, t = exp.archive(lead), exp.dns(lead)
        state = [sub(p.minimal, t.minimal)] + [tuple(np.zeros_like(x) for x in p.minimal)] * 3
        history, errors = [[NORM * norm(v) for v in state]], [0.]
        for k in range(4):
            n = lead + k
            p, t = exp.archive(n), exp.dns(n)
            pa, ta = exp.archive(n + 1), exp.dns(n + 1)
            j = network_jacobian(exp, p if mode == "prediction" else t)
            fp, ft = exp.replay(n).minimal, exp.step(*t.minimal)
            err = sub(p.minimal, t.minimal)
            sources = (
                sub(ft, ta.minimal),
                sub(sub(fp, ft), j.mv(err)),
                sub(pa.minimal, fp),
            )
            state = [j.mv(v) if norm(v) else v for v in state]
            for i, source in enumerate(sources, start=1):
                state[i] = tuple(x + y for x, y in zip(state[i], source, strict=True))
            total = tuple(sum(items) for items in zip(*state, strict=True))
            target = sub(pa.minimal, ta.minimal)
            history.append([NORM * norm(v) for v in state])
            errors.append(relative(norm(sub(total, target)), norm(target)))
        result[f"{mode}_raw_propagation_rms_phys"] = np.asarray(history)
        result[f"{mode}_raw_propagation_relative_closure"] = np.asarray(errors)
    return dict(raw_propagation_steps=times, **result)


def directional(exp, n, fields=False):
    p, prev, p1 = exp.archive(n), exp.archive(n - 1), exp.archive(n + 1)
    t, t1, c = exp.dns(n), exp.dns(n + 1), p.corrected
    fp, fprev = exp.replay(n), exp.replay(n - 1)
    fc, ft = exp.advance(c), exp.advance(t)
    correction = sub(p.minimal, c.minimal)
    raw = sub(p.minimal, t.minimal)
    temporal = sub(p.augmented, prev.augmented)
    target = sub(fp.minimal, fc.minimal)
    raw_finite = sub(fp.minimal, ft.minimal)
    correction2 = (exp.advance(fp).d - exp.advance(fc).d,)
    temporal_out = sub(fp.augmented, fprev.augmented)
    v = p.future - p.now
    mix = exp.step(p.u, t.future)
    injection = sub(ft.minimal, t1.minimal)
    replay = sub(p1.minimal, fp.minimal)
    same_time_error = p.now - t.now
    pool_error = pool(raw[0])
    raw_fine, raw_latent = sub(mix, ft.minimal), sub(fp.minimal, mix)
    raw_next = sub(p1.minimal, t1.minimal)
    result = dict(
        dns_ke=energy(t.u), dns_advanced_ke=energy(t1.u), dns_enstrophy=enstrophy(t.u),
        dns_ke_error=energy(p.u) - energy(t.u),
        error_split_fine=decorrelation(p.u, t.u), error_split_latent=decorrelation(p.future, t.future),
        consistency_dns_split=NORM**2 * np.asarray([sq(pool_error), sq(same_time_error),
                                                   -2 * dot(pool_error, same_time_error), sq(p.d)]),
        raw_injection_rms_phys=NORM * np.asarray([rms(x) for x in injection]),
        raw_replay_rms_phys=NORM * np.asarray([rms(x) for x in replay]),
        raw_fine_rms_phys=NORM * np.asarray([rms(x) for x in raw_fine]),
        raw_latent_rms_phys=NORM * np.asarray([rms(x) for x in raw_latent]),
        raw_next_rms_phys=NORM * np.asarray([rms(x) for x in raw_next]),
        raw_next_closure=relative(norm(sub(raw_next, tuple(sum(parts) for parts in
                                  zip(injection, raw_fine, raw_latent, replay, strict=True)))), norm(raw_next)),
        legacy_fine_rms_phys=float(exp.rollout.e_stored[n]) / np.sqrt(p.u.size),
        legacy_future_latent_rms_phys=float(exp.rollout.eta_stored[n]) / np.sqrt(p.future.size),
        raw_finite_loss_terms_phys=NORM**2 * np.asarray([
            [dot(x + y, i), dot(x + y, f), dot(x + y, z), dot(x + y, r), sq(y) - sq(x)]
            for x, y, i, f, z, r in zip(raw, raw_next, sub(injection, raw), raw_fine, raw_latent, replay, strict=True)
        ]),
    )
    for label, state in (("prediction", p), ("dns", t), ("corrected", c)):
        physical = NORM * state.u
        spec = metric(state.u.shape[-1])
        result[f"{label}_ke_shells"] = spec.quad_shells(physical)
        omega_hat = np.fft.rfft2(physical)
        modal = 0.5 * spec.weight * np.abs(omega_hat)**2 / spec.n**2
        result[f"{label}_enstrophy_shells"] = np.bincount(spec.k_bin.ravel(), modal.ravel(), minlength=spec.n_shells)
    rng = np.random.default_rng(SEED + n)
    fine_signs = rng.choice([-1., 1.], p.u.shape)
    latent_signs = rng.choice([-1., 1.], p.future.shape)
    for base in BASES:
        local = LocalOperators(exp, n, base)
        prefix = base + "_"
        j = local.jac()
        point = exp.point(n, base)
        a, z = j.mv(correction)
        result[prefix + "correction"] = compare(target, (a, z), correction)
        result[prefix + "correction_coarse"] = compare((pool(target[0]),), (pool(a),), (p.d,))
        result[prefix + "correction_coarse_orientation"] = np.asarray([
            relative(dot(p.d, pool(a) - p.d), sq(p.d)),
            relative(sq(pool(a)), sq(p.d)) - 1,
        ])
        result[prefix + "correction_latent"] = compare((target[1],), (z,), (p.d,))
        result[prefix + "correction_loss_sign"] = loss_signs((p.d,), (fp.d,), (fc.d + pool(a),))
        t_lin = augmented(j, FACTOR).mv(temporal)
        result[prefix + "temporal"] = compare(temporal_out, t_lin, temporal)
        temporal_d = pool(t_lin[0])
        result[prefix + "temporal_coarse"] = compare((fp.d - fprev.d,), (temporal_d,), (p.d - prev.d,))
        result[prefix + "temporal_loss_sign"] = loss_signs((p.d,), (p1.d,), (p.d + temporal_d,))
        zero = np.zeros_like(p.u)
        bz, kz = j.mv((zero, v))
        base_result = exp.step(*point.minimal)
        latent_shift = exp.step(point.u, point.future + v)
        finite_latent = sub(latent_shift, base_result)
        result[prefix + "latent_revision"] = compare((pool(finite_latent[0]) - v,), (pool(bz) - v,), (v,))
        result[prefix + "latent_retention"] = compare((finite_latent[1],), (kz,), (v,))
        probe_f, probe_c = j.mv((fine_signs, latent_signs))
        result[prefix + "shared_sign_gain"] = relative(norm((probe_f, probe_c)), norm((fine_signs, latent_signs)))
        raw_lin = j.mv(raw)
        result[prefix + "raw_taylor"] = compare(raw_finite, raw_lin, raw)
        raw_estimate = tuple(x + y for x, y in zip(injection, raw_lin, strict=True))
        result[prefix + "raw_loss_sign"] = loss_signs(raw, raw_next, raw_estimate)
        if base == "corrected":
            displacements = (correction, sub(t.minimal, c.minimal))
            both_curv = [curvature(exp, c.minimal, w) for w in displacements]
            raw_quadratic = tuple(x + 0.5 * y for x, y in zip(raw_lin, sub(*both_curv), strict=True))
            result[prefix + "raw_taylor_second_order"] = compare(raw_finite, raw_quadratic, raw)
            result[prefix + "isolated_raw_loss_sign"] = loss_signs(
                raw, raw_next, tuple(x + y for x, y in zip(sub(fc.minimal, t1.minimal), (a, z), strict=True))
            )
        else:
            sign = 0.5 if base == "dns" else -0.5
            raw_quad = curvature(exp, point.minimal, raw)
            result[prefix + "raw_taylor_second_order"] = compare(
                raw_finite, tuple(x + sign * y for x, y in zip(raw_lin, raw_quad, strict=True)), raw,
            )
        if base != "dns":
            sign = 0.5 if base == "corrected" else -0.5
            quad = curvature(exp, point.minimal, correction)
            result[prefix + "correction_second_order"] = compare(
                target, (a + sign * quad[0], z + sign * quad[1]), correction,
            )
            if base == "prediction":
                prev_increment = sub(p.minimal, prev.minimal)
                temporal_quad = curvature(exp, p.minimal, prev_increment)
                result[prefix + "temporal_second_order"] = compare(
                    temporal_out, (t_lin[0] - 0.5 * temporal_quad[0], t_lin[1], t_lin[2] - 0.5 * temporal_quad[1]),
                    temporal,
                )
        next_j = local.jac(1)
        zero_z = np.zeros_like(z)
        direct = pool(next_j.mv((a, zero_z))[0])
        coarse_direct = pool(next_j.mv((lift(pool(a)), zero_z))[0])
        q_direct = pool(next_j.mv((unresolved(a), zero_z))[0])
        raw_return = next_j.mv((zero, z))[0]
        ret = pool(raw_return) - z
        two = direct + ret
        result[prefix + "two_call_matched"] = compare(correction2, (two,), (p.d,))
        result[prefix + "route_rms_phys"] = NORM * np.asarray([rms(x) for x in (direct, ret, coarse_direct, q_direct)])
        result[prefix + "route_cross_net"] = NORM**2 * np.asarray([2 * dot(direct, ret), sq(ret) + 2 * dot(direct, ret)])
        result[prefix + "route_q_closure"] = relative(rms(direct - coarse_direct - q_direct), rms(direct), rms(q_direct))
        result[prefix + "return_rms_phys"] = NORM * np.asarray([
            rms(j.mv((zero, z))[0]), rms(raw_return), rms(lift(z)), rms(raw_return - lift(z)),
        ])
        result[prefix + "delayed_rms_phys"] = NORM * np.asarray([
            [rms(local.get(f"latent_{kind}{delay}").mv((p.d,))[0]) for delay in DELAYS]
            for kind in ("", "frozen_")
        ])
        if base == "corrected":
            coherent_j = network_jacobian(exp, fc)
            coherent_direct = pool(coherent_j.mv((a, zero_z))[0])
            coherent_latent = pool(coherent_j.mv((zero, z))[0]) - z
            coherent = coherent_direct + coherent_latent
            result[prefix + "two_call_coherent"] = compare(correction2, (coherent,), (p.d,))
            result[prefix + "coherent_route_rms_phys"] = NORM * np.asarray([rms(coherent_direct), rms(coherent_latent)])
            result[prefix + "coherent_feedback_net"] = NORM**2 * (
                sq(coherent_latent) + 2 * dot(coherent_direct, coherent_latent))
            if fields:
                export_fields(result, prefix + "two_coherent", (coherent, coherent_direct, coherent_latent))
        if fields:
            for tag, arrays in (("correction_linear", (pool(a), z)), ("direct", (direct,)),
                                ("latent", (ret,)), ("omitted_q", (q_direct,)),
                                ("latent_probe_response", (pool(bz) - v, kz)),
                                ("raw_remainder", sub(raw_finite, raw_lin))):
                export_fields(result, prefix + tag, arrays)
    if fields:
        result.update(short_raw_propagation(exp, n))
        for tag, values in (("raw_error", raw), ("injection", injection), ("raw_fine", raw_fine),
                            ("raw_latent", raw_latent), ("raw_replay", replay)):
            export_fields(result, tag, values)
    return result


def trial(exp, n):
    p = exp.archive(n)
    correction = p.corrected.u - p.u
    rng = np.random.default_rng(SEED + 2 * n)
    controls = []
    for i in range(4):
        if i < 2:
            direction = unresolved(rng.standard_normal(p.u.shape))
        else:
            coarse = rng.standard_normal(p.d.shape)
            if sq(p.d):
                coarse -= dot(coarse, p.d) / sq(p.d) * p.d
            direction = lift(coarse)
        controls.append(direction * (rms(correction) / rms(direction)))
    perturbations = [np.zeros_like(p.u), correction, *controls]
    labels = ["baseline", "corrected", "Q1", "Q2", "P1", "P2"]
    observables = ("ke", "enstrophy", "l_chi", "band_distance")
    results = np.empty((len(labels), TRIAL_STEPS + 1, len(observables)))
    replay = {}
    for i, perturbation in enumerate(perturbations):
        state = State(p.u + perturbation, p.now, p.future)
        for step in range(TRIAL_STEPS + 1):
            value = energy(state.u)
            results[i, step] = value, enstrophy(state.u), sq(state.d), band_distance(value, exp.band)
            if i == 0 and step == 1:
                archived = exp.archive(n + 1)
                replay = dict(replay_u_rms_phys=NORM * rms(state.u - archived.u),
                              replay_z_rms_phys=NORM * rms(state.future - archived.future),
                              replay_ke=value - energy(archived.u))
            if step < TRIAL_STEPS:
                state = exp.advance(state)
    inside = results[:, :, 3] == 0
    first_in = [int(hits[0]) if hits.size else -1 for hits in map(np.flatnonzero, inside)]
    returns = [[int(x) + 1 for x in np.flatnonzero(~row[:-1] & row[1:])] for row in inside]
    errors = [
        relative(abs(rms(v) - rms(correction)), rms(correction)) for v in controls
    ] + [
        relative(abs(dot(correction, v)), rms(correction) * rms(v)) for v in controls
    ] + [
        relative(rms(pool(v) if i < 2 else unresolved(v)), rms(v)) for i, v in enumerate(controls)
    ]
    require_close(f"lead {n} trial controls", errors, ALGEBRA_TOL)
    return dict(
        steps=np.arange(TRIAL_STEPS + 1), branches=np.asarray(labels), observables=np.asarray(observables),
        values=results, changes_from_trial_baseline=results - results[:1],
        archived_ke=[energy(exp.archive(n + k).u) for k in range(TRIAL_STEPS + 1)],
        first_in_band=first_in, first_return=[r[0] if r else -1 for r in returns],
        steps_in_band=inside[:, 1:].sum(axis=1), initial_in_band=inside[:, 0],
        initial_perturbation_rms_phys=NORM * np.asarray([rms(v) for v in perturbations]),
        initial_perturbations_phys=(NORM * np.asarray(perturbations)).astype(np.float32),
        control_max_closure=max(errors), **replay,
    )


def adjoint_error(op, rng):
    x = tuple(rng.standard_normal(s) for s in op.source)
    y = tuple(rng.standard_normal(s) for s in op.target)
    jx, jy = op.mv(x), op.rm(y)
    return relative(abs(joint_dot(jx, y) - joint_dot(x, jy)), norm(jx) * norm(y), norm(x) * norm(jy))


def solve_spectrum(local, task, retry=False):
    op = local.get(task["operator"])
    mv, rm = op.actions()
    n_in = sum(int(np.prod(s)) for s in op.source)
    n_out = sum(int(np.prod(s)) for s in op.target)
    name, solve = task["operator"], task["solve"]
    rng = np.random.default_rng(SEED + local.lead)
    adjoint = adjoint_error(op, rng)
    actions = np.zeros(2, dtype=np.int64)

    def counted_mv(x):
        actions[0] += 1
        return mv(x)

    def counted_rm(x):
        actions[1] += 1
        return rm(x)

    seed = SEED + local.lead
    k = 1 if name.startswith("ordered_") else 5
    tol, ncv, maxiter = (1e-3, 32, 400) if retry else (1e-3, 18, 140)
    key = "eigenvalues" if solve == "eig" else "singular_values"
    try:
        if solve == "eig":
            data = spectrum(counted_mv, n_in, k, ncv, maxiter, tol, seed)
        else:
            data = largest_singular_values(counted_mv, counted_rm, n_out, n_in, k, ncv, maxiter, tol, seed)
            if not data["converged"]:
                # The legacy helper returns Ritz values of X*X on partial ARPACK convergence.
                data[key] = np.sqrt(np.maximum(data[key], 0.0))
    except (ArpackError, ArpackNoConvergence, np.linalg.LinAlgError) as exc:
        data = {key: np.empty(0, dtype=np.complex128 if solve == "eig" else np.float64),
                "residual": np.empty(0), "converged": False, "error": str(exc)}
    if data[key].size:
        good = np.isfinite(data["residual"]) & (data["residual"] <= 0.01 * np.maximum(np.abs(data[key]), 1.0))
    else:
        good = np.empty(0, dtype=bool)
    data.update(
        requested=k, returned=data[key].size, tolerance=tol, adjoint_relative_error=adjoint,
        action_counts=actions, residual_accepted=good,
        converged=bool(data["converged"]) and data[key].size == k and bool(good.all()) and adjoint < BUDGET_TOL,
    )
    if name.startswith("ordered_") and data[key].size:
        horizon = int(name.split("_")[1])
        data["log_growth_rate"] = np.log(data[key][0]) / (horizon * DT)
    return data


def trace_probes(local):
    rng = np.random.default_rng(SEED + local.lead)
    j = local.jac()
    d = restrict_lift(j, FACTOR)
    fine, coarse = (s for s in j.source)
    jnext = local.jac(1)
    zf, zc = np.zeros(fine), np.zeros(coarse)
    output = {}

    def add(name, value):
        output.setdefault(name, []).append(value)

    def trace_gain(name, source, response):
        add(name + "_trace", joint_dot(source, response))
        add(name + "_gain2", joint_dot(response, response) / joint_dot(source, source))

    for _ in range(PROBES):
        x, y, mem = (rng.choice([-1., 1.], s) for s in (fine, coarse, coarse))
        ac, cc = j.mv((lift(y), zc))
        a, c = j.mv((x, zc))
        b, k = j.mv((zf, y))
        trace_gain("A_increment", (x,), (a - x,))
        trace_gain("K_increment", (y,), (k - y,))
        trace_gain("DAD_increment", (y,), (pool(ac) - y,))
        trace_gain("CD", (y,), (cc,))
        trace_gain("DB_I", (y,), (pool(b) - y,))
        trace_gain("A", (x,), (a,))
        trace_gain("K", (y,), (k,))
        trace_gain("DAD", (y,), (pool(ac),))
        add("B_gain2", sq(b))
        add("C_gain2", sq(c))
        add("minimal_trace", (np.prod(fine) * dot(x, a) + np.prod(coarse) * dot(y, k)) /
            (np.prod(fine) + np.prod(coarse)))
        # Rademacher probes in RMS-orthonormal coordinates give the Frobenius gain per input dimension.
        j_metric_sign = [x * np.sqrt(np.prod(fine)), y * np.sqrt(np.prod(coarse))]
        min_response = j.mv(j_metric_sign)
        add("minimal_gain2", norm(min_response)**2 / (np.prod(fine) + np.prod(coarse)))
        aug_op = augmented(j, FACTOR)
        aug_probe = (j_metric_sign[0], mem * np.sqrt(np.prod(coarse)), j_metric_sign[1])
        aug_response = aug_op.mv(aug_probe)
        aug_size = np.prod(fine) + 2 * np.prod(coarse)
        add("augmented_trace", joint_dot(aug_probe, aug_response) / aug_size)
        add("augmented_gain2", norm(aug_response)**2 / aug_size)
        aug_increment = sub(aug_response, aug_probe)
        add("increment_trace", joint_dot(aug_probe, aug_increment) / aug_size)
        add("increment_gain2", norm(aug_increment)**2 / aug_size)
        px, qx = lift(pool(x)), unresolved(x)
        ap, cp = j.mv((px, zc))
        aq = a - ap
        bc_frozen = j.mv((zf, c))[0]
        bc_next = jnext.mv((zf, c))[0]
        bc_next_p = jnext.mv((zf, cp))[0]
        bc_frozen_p = j.mv((zf, cp))[0]
        q_normalization = np.prod(fine) / (np.prod(fine) - np.prod(coarse))
        for label, p_out, q_out in (("A_increment", ap - px, aq - qx),
                                    ("BC_next", bc_next_p, bc_next - bc_next_p),
                                    ("BC_frozen", bc_frozen_p, bc_frozen - bc_frozen_p)):
            add(label + "_P_trace", dot(px, p_out) * np.prod(fine) / np.prod(coarse))
            add(label + "_Q_trace", dot(qx, q_out) * q_normalization)
        trace_gain("BC_frozen", (x,), (bc_frozen,))
        trace_gain("BC_next", (x,), (bc_next,))
        trace_gain("lift", (x,), (lift(c),))
        trace_gain("revision", (x,), (bc_next - lift(c),))
        cbp = j.mv((lift(pool(b)), zc))[1]
        cbq = j.mv((unresolved(b), zc))[1]
        trace_gain("CB_P", (y,), (cbp,))
        trace_gain("CB_Q", (y,), (cbq,))
        direct_f = jnext.mv((a, zc))[0]
        add("fine_mixed_trace", dot(direct_f, bc_next))
        add("fine_feedback_net", 2 * dot(direct_f, bc_next) + sq(bc_next))
        direct = pool(jnext.mv((ac, zc))[0])
        direct_p = pool(jnext.mv((lift(pool(ac)), zc))[0])
        ret = pool(jnext.mv((zf, cc))[0]) - cc
        trace_gain("direct", (y,), (direct,))
        trace_gain("coarse_only", (y,), (direct_p,))
        trace_gain("Q_direct", (y,), (direct - direct_p,))
        trace_gain("two_call", (y,), (direct + ret,))
        add("coarse_mixed_trace", dot(direct, ret))
        add("coarse_feedback_net", 2 * dot(direct, ret) + sq(ret))
        for frozen in (False, True):
            retained = cc
            for extra in range(max(DELAYS) + 1):
                ret_map = local.jac(0 if frozen else 1 + extra)
                returned, next_retained = ret_map.mv((zf, retained))
                if extra in DELAYS:
                    response = pool(returned) - retained
                    key = f"latent_frozen_{extra}" if frozen else f"latent_{extra}"
                    trace_gain(key, (y,), (response,))
                retained = next_retained
    data = {"probe_count": PROBES, "converged": True}
    for key, vals in output.items():
        data[key] = np.asarray(vals)
        data[key + "_mean"] = np.mean(vals)
        data[key + "_se"] = np.std(vals, ddof=1) / np.sqrt(len(vals))
    return data


def toy():
    rng = np.random.default_rng(SEED)
    fine, coarse, factor = (4, 4), (2, 2), 2
    shapes = (fine, coarse)
    state_shapes = (fine, coarse, coarse)
    n1, n2 = 16, 4
    weights = np.repeat([1 / n1, 1 / n2], [n1, n2])
    rawpack = lambda xs: np.concatenate([x.ravel() for x in xs])

    def rawsplit(vec):
        return vec[:n1].reshape(fine), vec[n1:].reshape(coarse)

    lift_matrix = np.column_stack([D_dagger_numpy(x.reshape(coarse), factor).ravel() for x in np.eye(n2)])
    forward = rng.normal(size=(n1 + n2, n1 + n2)) / 4, rng.normal(size=(n1 + n2, n1 + n2)) / 4
    checks = {}
    aug_ops, dense = [], []
    for i, mat in enumerate(forward):
        adjoint = (mat.T * weights[None, :]) / weights[:, None]
        op = Operator(shapes, shapes, lambda x, a=mat: rawsplit(a @ rawpack(x)),
                      lambda y, a=adjoint: rawsplit(a @ rawpack(y)))
        aug = augmented(op, factor)
        aug_ops.append(aug)
        a, b, c, k = mat[:n1, :n1], mat[:n1, n1:], mat[n1:, :n1], mat[n1:, n1:]
        full = np.block([[a, a @ lift_matrix, b - lift_matrix],
                         [np.zeros((n2, n1 + n2)), np.eye(n2)],
                         [c, c @ lift_matrix, k]])
        dense.append(full)
        x = tuple(rng.standard_normal(s) for s in state_shapes)
        checks[f"map_{i}"] = relative(
            np.linalg.norm(rawpack(aug.mv(x)) - full @ rawpack(x)), np.linalg.norm(full @ rawpack(x)))
        checks[f"minimal_adjoint_{i}"] = adjoint_error(op, rng)
        checks[f"augmented_adjoint_{i}"] = adjoint_error(aug, rng)
        inc = aug - identity(aug.source)
        checks[f"increment_adjoint_{i}"] = adjoint_error(inc, rng)
        checks[f"increment_{i}"] = relative(
            np.linalg.norm(rawpack(inc.mv(x)) - (full - np.eye(len(full))) @ rawpack(x)),
            np.linalg.norm(rawpack(inc.mv(x))))
        nonlinear = lambda u, z, a=mat: rawsplit(np.tanh(a @ rawpack((u, z))))
        u_next, z_next = nonlinear(x[0] + D_dagger_numpy(x[1], factor), x[2])
        observed = advance_augmented(nonlinear, *x, factor=factor)
        expected = (u_next - D_dagger_numpy(x[2], factor), x[2], z_next)
        checks[f"nonlinear_map_{i}"] = relative(norm(sub(
            observed, expected)), norm(expected))
    product = ordered(aug_ops)
    target = dense[1] @ dense[0] @ rawpack(x)
    checks["ordered_product"] = relative(np.linalg.norm(rawpack(product.mv(x)) - target), np.linalg.norm(target))
    checks["ordered_adjoint"] = adjoint_error(product, rng)
    checks["maximum"] = require_close("dense float64 algebra", list(checks.values()), ALGEBRA_TOL)
    return checks


def record_path(root, task):
    return root / "records" / task["family"] / (task["id"] + ".npz")


def checked_record(path, task, manifest_hash):
    if not path.is_file():
        return False
    with np.load(path, allow_pickle=False) as item:
        for key, expected in (("task_id", task["id"]), ("manifest_sha256", manifest_hash),
                              ("lead", task["lead"]), ("stem", task["stem"])):
            if item[key].item() != expected:
                raise ValueError(f"{path} mismatches {key}")
        return bool(item["complete"])


def run_tasks(root, manifest_path, args, pilot_kind=None):
    manifest = read_json(manifest_path)
    manifest_hash = digest(manifest_path)
    for file, key in ((Path(__file__), "runner_sha256"),
                      (REPO / "nersc_job_launchers" / "eval_stem96085_recovery.sh", "wrapper_sha256")):
        if digest(file) != manifest["provenance"][key]:
            raise ValueError(f"{key} differs from manifest")
    if args.family != "all" and args.shard_id is not None and args.shard_id >= manifest["shards"][args.family]:
        raise ValueError(f"shard {args.shard_id} is outside the manifest for {args.family}")
    tasks = [t for t in manifest["tasks"]
             if (args.family == "all" or args.family == t["family"])
             and (args.shard_id is None or args.shard_id == t["shard"])
             and (pilot_kind != "forward" or t["family"] == "forward")
             and (pilot_kind != "spectral" or t["family"] in ("directional", "spectrum"))]
    if args.task_id:
        tasks = [t for t in tasks if t["id"] in args.task_id]
        if len(tasks) != len(set(args.task_id)):
            raise ValueError("requested task IDs are outside the selected shard, family or manifest")
    if not tasks:
        raise ValueError("no tasks match selection")
    print(f"shard={args.shard_id} family={args.family} tasks={len(tasks)} manifest={manifest_hash}", flush=True)
    exp = None
    skipped, written = 0, 0
    status = {}
    for task in tasks:
        path = record_path(root, task)
        if checked_record(path, task, manifest_hash):
            with np.load(path) as existing:
                retry = args.retry_nonconverged and not bool(existing["converged"])
            if not retry:
                skipped += 1
                continue
        if exp is None:
            if args.device == "cuda":
                if torch.cuda.device_count() != 1:
                    raise RuntimeError(f"expected one visible GPU, found {torch.cuda.device_count()}")
                torch.cuda.reset_peak_memory_stats()
            if digest(Path(CKPT)) != manifest["provenance"]["checkpoint_sha256"]:
                raise ValueError("checkpoint differs from manifest")
            exp = Experiment(args.device, manifest)
        start = time.perf_counter()
        n, family = task["lead"], task["family"]
        fields = n in manifest["landmarks"] or manifest["pilot"]
        print(f"start task={task['id']} lead={n} stem={task['stem']}", flush=True)
        if family == "forward":
            result = exp.finite(n, fields, check_map=manifest["pilot"])
        elif family == "directional":
            result = directional(exp, n, fields)
        elif family == "trial":
            result = trial(exp, n)
        else:
            local = LocalOperators(exp, n, task["base"])
            result = trace_probes(local) if task["solve"] == "trace" else solve_spectrum(
                local, task, retry=args.retry_nonconverged)
        converged = bool(result.pop("converged", True))
        elapsed = time.perf_counter() - start
        max_bytes = torch.cuda.max_memory_allocated() if args.device == "cuda" else 0
        save_npz(path, task_id=task["id"], manifest_sha256=manifest_hash, lead=n, stem=task["stem"],
                 complete=True, converged=converged, elapsed_s=elapsed, peak_allocated_bytes=max_bytes,
                 base=task["base"], operator=task["operator"], solve=task["solve"],
                 slurm_job_id=os.environ.get("SLURM_JOB_ID", "local"),
                 slurm_procid=os.environ.get("SLURM_PROCID", "local"), **result)
        status[task["id"]] = elapsed
        written += 1
        residual = result.get("residual", result.get("max_closure", "-"))
        print(f"done task={task['id']} elapsed_s={elapsed:.3f} converged={converged} residual={residual} path={path}", flush=True)
    print(f"completed new={written} reused={skipped} total={len(tasks)}", flush=True)
    return status, skipped


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))

    def write(file):
        out = csv.DictWriter(file, fieldnames=keys)
        out.writeheader()
        out.writerows(rows)

    atomic(path, write, "w")


def row_from(data):
    return {key: value.item() for key, value in data.items() if np.ndim(value) == 0}


def legacy_comparison(tasks, records):
    rows = []
    cache = {}
    for task, item in zip(tasks, records, strict=True):
        mode, name, solve = (task[k] for k in ("base", "operator", "solve"))
        if solve not in ("eig", "sv"):
            continue
        key = "eigenvalues" if solve == "eig" else "singular_values"
        if item[key].size == 0:
            continue
        filename = {
            ("A", "eig"): "eigs_uu.npz" if mode == "dns" else "eigs.npz",
            ("K", "eig"): "eigs_zz.npz",
            ("A", "sv"): "sv_uu.npz", ("B", "sv"): "sv_zu.npz",
            ("C", "sv"): "sv_uz.npz", ("K", "sv"): "sv_zz.npz",
        }.get((name, solve))
        root = DNS_DIR if mode == "dns" else LEGACY / ("prediction" if mode == "prediction" else "consistency")
        legacy_key = key
        legacy_convergence = "converged"
        if not filename and mode != "dns" and name in ("DAD", "CD", "DB_I", "latent_0"):
            filename = "consistency_ops.npz"
            legacy_name = "DB_next_CD" if name == "latent_0" else name
            legacy_key = f"{legacy_name}_{key}"
            legacy_convergence = f"{legacy_name}_{solve[0]}_converged"
        if not filename:
            continue
        src = root / filename
        if src not in cache:
            with np.load(src) as blob:
                cache[src] = dict(blob)
        old = cache[src]
        hits = np.flatnonzero(old["leads"] == task["lead"])
        if not hits.size:
            continue
        i = hits[0]
        if int(old["stems"][i]) != task["stem"]:
            raise ValueError(f"legacy stem mismatch in {src}")
        reference = old[legacy_key][i]
        finite = np.abs(reference[np.isfinite(reference)])
        old_top = float(np.max(finite)) if finite.size else np.nan
        # The archived rectangular singular values use Euclidean norms.
        scale = FACTOR if name == "C" else 1 / FACTOR if name == "B" else 1.
        current = float(np.abs(item[key][0]))
        rows.append(dict(task_id=task["id"], lead=task["lead"], base=mode, operator=name, solve=solve,
                         new=current, legacy=scale * old_top, delta=current - scale * old_top,
                         new_converged=bool(item["converged"]),
                         legacy_converged=bool(old[legacy_convergence][i]), source=str(src)))
    return rows


def stack_family(root, family, selected, data):
    if not data:
        return
    directory = root / "merged"
    arrays = {}
    for key in dict.fromkeys(key for row in data for key in row):
        if key.startswith("field_") or key == "initial_perturbations_phys":
            continue
        present = [np.asarray(row[key]) for row in data if key in row]
        if len(present) == len(data) and all(x.shape == present[0].shape for x in present):
            arrays[key] = np.stack(present)
        elif all(x.ndim == 1 and x.dtype.kind in "fcbui" for x in present):
            width = max(x.size for x in present)
            dtype = np.complex128 if any(np.iscomplexobj(x) for x in present) else np.float64
            stacked = np.full((len(data), width), np.nan, dtype=dtype)
            for i, row in enumerate(data):
                if key in row:
                    stacked[i, :len(row[key])] = row[key]
            arrays[key] = stacked
        elif all(x.ndim == 0 and x.dtype.kind in "fcbui" for x in present):
            arrays[key] = np.asarray([row.get(key, np.nan).item() if key in row else np.nan for row in data])
    save_npz(directory / f"{family}.npz", **arrays)
    rows = [{**row_from(row), "base": task["base"], "operator": task["operator"], "solve": task["solve"]}
            for row, task in zip(data, selected, strict=True)]
    if family == "spectrum":
        for row, values in zip(rows, data, strict=True):
            for key in ("eigenvalues", "singular_values", "residual"):
                for i, val in enumerate(values.get(key, ())):
                    row[f"{key}_{i + 1}"] = val
    write_csv(directory / f"{family}.csv", rows)
    if family == "trial":
        trial_rows = []
        for item in data:
            for i, branch in enumerate(item["branches"]):
                for s in item["steps"]:
                    row = dict(start_lead=int(item["lead"]), lead=int(item["lead"]) + s, step=s, branch=branch)
                    row.update(zip(item["observables"], item["values"][i, s], strict=True))
                    row["archived_ke"] = item["archived_ke"][s]
                    trial_rows.append(row)
        write_csv(directory / "trial_timeseries.csv", trial_rows)
    fields = {f"{task['id']}.{key}": row[key] for task, row in zip(selected, data, strict=True) for key in row
              if key.startswith("field_") or key == "initial_perturbations_phys"}
    if fields:
        save_npz(directory / f"{family}_fields.npz", **fields)


def drift(root, rows, band):
    if not rows:
        return
    values = lambda key: np.asarray([r[key].item() for r in rows])
    l_chi, ke = values("l_chi"), values("ke")
    dl, de = values("delta_l_chi"), values("ke_drift")
    x_edges = np.unique(np.quantile(l_chi, np.linspace(0, 1, 9)))
    y_edges = np.unique(np.r_[np.quantile(ke, np.linspace(0, 1, 9)), band])
    cells = []
    for ix in range(len(x_edges) - 1):
        for iy in range(len(y_edges) - 1):
            x_hi = np.nextafter(x_edges[ix + 1], np.inf) if ix + 2 == len(x_edges) else x_edges[ix + 1]
            y_hi = np.nextafter(y_edges[iy + 1], np.inf) if iy + 2 == len(y_edges) else y_edges[iy + 1]
            hit = (l_chi >= x_edges[ix]) & (l_chi < x_hi) & (ke >= y_edges[iy]) & (ke < y_hi)
            if hit.any():
                cells.append(dict(l_chi_bin_lo=x_edges[ix], l_chi_bin_hi=x_edges[ix + 1],
                                  ke_bin_lo=y_edges[iy], ke_bin_hi=y_edges[iy + 1], count=int(hit.sum()),
                                  l_chi=np.mean(l_chi[hit]), ke=np.mean(ke[hit]),
                                  delta_l_chi=np.mean(dl[hit]), delta_ke=np.mean(de[hit]),
                                  delta_V=np.mean((values("V_next") - values("V"))[hit])))
    write_csv(root / "merged" / "joint_drift.csv", cells)
    if cells:
        save_npz(root / "merged" / "joint_drift.npz", **{k: [r[k] for r in cells] for k in cells[0]})


def report(root, manifest, coverage, rows, legacy):
    directory = root / "merged"
    marks = manifest["markers"]
    parts = ["# Stem 96085 recovery diagnostics", "",
             f"Coverage is **{coverage['complete']:,}/{coverage['expected']:,}** manifest records.",
             f"The historical kinetic-energy band spans {manifest['band'][0]:.6f} to {manifest['band'][1]:.6f}.",
             "The analysis uses one archived forcing-5, L=2 trajectory and batch-one paired interventions.",
             "The archived prefix used batch size 10. Each replay discrepancy is measured against the saved successor.",
             "Consistency losses are in model units squared. Physical vorticity uses the factor of ten.",
             "The drift functional uses unit weights, the historical KE standard deviation, and the median grid-RMS disagreement scale.",
             "The phase-space cells report empirical conditional means along this trajectory.", "",
             "| Family | Complete | Expected | Numerical flags |",
             "|---|---:|---:|---:|"]
    for family, counts in coverage["families"].items():
        parts.append(f"| {family} | {counts['complete']} | {counts['expected']} | {counts['numerical_flags']} |")
    forward = {int(row["lead"]): row for row in rows["forward"]}
    marker_names = {"first_exit": "First exit", "ke_peak": "KE peak",
                    "chi_peak": "Consistency peak", "last_reentry": "Last re-entry"}
    if forward:
        parts += ["", "## Finite budgets at the landmarks", "",
                  "| Landmark | Lead | Generation | Propagation | Interference | Replay | Delayed net effect | KE retained |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for key, label in marker_names.items():
            n = marks[key]
            if n in forward:
                r = forward[n]
                vals = " | ".join(f"{float(r[k]):+.4e}" for k in (
                    "generation", "propagation", "interference", "replay_loss", "two_net_feedback",
                    "finite_ke_retention"))
                parts.append(f"| {label} | {n:,} | {vals} |")
        parts += ["", f"Maximum scaled finite-budget closure was {max(float(r['max_closure']) for r in forward.values()):.3e}.",
                  f"Maximum archived one-call fine replay RMS was {max(float(r['replay_u_rms_phys']) for r in forward.values()):.3e}.",
                  "Positive KE retention means the replay with the original disagreement had higher next-step KE than the corrected call.",
                  "The delayed net effect is the change in squared two-call response from including the latent route."]
        for key, label in marker_names.items():
            if marks[key] not in forward:
                continue
            r = forward[marks[key]]
            propagation = "attenuated" if r["propagation"] < 0 else "amplified"
            interference = "reduced" if r["interference"] < 0 else "increased"
            retention = "raised" if r["finite_ke_retention"] > 0 else "lowered"
            delayed_effect = "reduced" if r["two_net_feedback"] < 0 else "increased"
            parts.append(f"At the {label.lower()} ({marks[key]:,}), the finite response {propagation} retained "
                         f"disagreement and interference {interference} the one-call loss. The latent route "
                         f"{delayed_effect} the squared two-call response. Retaining disagreement {retention} replayed KE.")
    if rows["directional"]:
        parts += ["", "## Linear response at the landmarks", "",
                  "| Lead | Base | Finite coarse gain | Linear coarse gain | Relative residual | Coherent two-call residual |",
                  "|---:|---|---:|---:|---:|---:|"]
        marked = {marks[k] for k in marker_names}
        for r in rows["directional"]:
            n = int(r["lead"])
            if n not in marked:
                continue
            for mode in BASES:
                vector = r[mode + "_correction_coarse"]
                coherent = f"{r['corrected_two_call_coherent'][3]:.4f}" if mode == "corrected" else "—"
                parts.append(f"| {n:,} | {mode} | {vector[5]:.4f} | {vector[6]:.4f} | {vector[3]:.4f} | {coherent} |")
    if rows["trial"]:
        parts += ["", "## Paired trials", "",
                  "| Start lead | Branch | First in-band step | First re-entry | Steps in band | Final KE |",
                  "|---|---|---:|---:|---:|---:|"]
        display = lambda x: str(x) if x >= 0 else "—"
        for r in rows["trial"]:
            for i, branch in enumerate(r["branches"]):
                parts.append(f"| {int(r['lead']):,} | {branch} | {display(r['first_in_band'][i])} | "
                             f"{display(r['first_return'][i])} | {r['steps_in_band'][i]} | {r['values'][i, -1, 0]:.6g} |")
    if legacy:
        valid = [abs(r["delta"]) for r in legacy if r["new_converged"] and r["legacy_converged"]
                 and np.isfinite(r["delta"])]
        parts += ["", f"The legacy comparison has {len(legacy)} overlapping operator solves and {len(valid)} "
                  "finite pairs accepted by both runs. Details are in `legacy_comparison.csv`."]
        if valid:
            parts.append(f"The median absolute top-gain or spectral-radius difference was {np.median(valid):.3e}.")
    if coverage["missing"] or coverage["nonconverged"]:
        parts += ["", "See `coverage.json` for pending task IDs and unresolved numerical flags. "
                  "Partial solves and residuals remain in the NPZ and CSV data."]
    atomic(directory / "report.md", lambda f: f.write("\n".join(parts) + "\n"), "w")


def merge(root, manifest_path, allow_partial):
    manifest, manifest_hash = read_json(manifest_path), digest(manifest_path)
    tasks = manifest["tasks"]
    ids = {t["id"] for t in tasks}
    if len(ids) != len(tasks) or any(t["stem"] != stem_of(t["lead"]) for t in tasks):
        raise ValueError("duplicate task or wrong lead/stem mapping")
    if not manifest["pilot"] and manifest["dense"] != list(range(LO, HI + 1)):
        raise ValueError("incorrect dense lead coverage")
    if manifest["markers"]["first_exit"] != EXIT or manifest["markers"]["last_reentry"] != ENTRY:
        raise ValueError("incorrect band markers")
    missing, nonconverged = [], []
    selected, records, totals = ({f: [] for f in manifest["shards"]}, {f: [] for f in manifest["shards"]},
                                {f: dict(expected=0, complete=0, numerical_flags=0) for f in manifest["shards"]})
    for task in tasks:
        family, path = task["family"], record_path(root, task)
        totals[family]["expected"] += 1
        if not checked_record(path, task, manifest_hash):
            missing.append(task["id"])
            continue
        with np.load(path, allow_pickle=False) as item:
            row = dict(item)
        if not bool(row["converged"]):
            nonconverged.append(task["id"])
            totals[family]["numerical_flags"] += 1
        if family == "forward" and not (0 <= float(row["max_closure"]) < BUDGET_TOL):
            raise ValueError(f"invalid finite budget {task['id']}")
        selected[family].append(task)
        records[family].append(row)
        totals[family]["complete"] += 1
    coverage = dict(expected=len(tasks), complete=len(tasks) - len(missing), missing=missing,
                    nonconverged=nonconverged, families=totals, manifest_sha256=manifest_hash)
    save_json(root / "merged" / "coverage.json", coverage)
    if missing and not allow_partial:
        raise RuntimeError(f"manifest has {len(missing)} missing records, see merged/coverage.json")
    if not missing and not manifest["pilot"]:
        got = [t["lead"] for t in selected["forward"]]
        if got != manifest["dense"]:
            raise ValueError("dense lead order or coverage mismatch")
        peak = got[int(np.argmax([v["l_chi"] for v in records["forward"]]))]
        if peak != manifest["markers"]["chi_peak"]:
            raise ValueError("merged consistency peak differs from manifest")
        for family, lead_key in (("directional", "directional"), ("trial", "landmarks")):
            actual = sorted(t["lead"] for t in selected[family])
            if actual != manifest[lead_key]:
                raise ValueError(f"{family} lead coverage mismatch")
    for family in selected:
        stack_family(root, family, selected[family], records[family])
    legacy = legacy_comparison(selected["spectrum"], records["spectrum"])
    write_csv(root / "merged" / "legacy_comparison.csv", legacy)
    drift(root, records["forward"], manifest["band"])
    report(root, manifest, coverage, records, legacy)
    print(f"merged {coverage['complete']}/{len(tasks)} records with {len(nonconverged)} numerical flags")


def plot(root, manifest_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    manifest = read_json(manifest_path)
    marks = manifest["markers"]
    directory = root / "merged"
    plots = root / "plots"
    plots.mkdir(exist_ok=True)

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(plots / f"{name}.{ext}", dpi=170)
        plt.close(fig)

    def events(axis):
        for key, color in (("first_exit", "0.5"), ("ke_peak", "#b35b19"),
                           ("chi_peak", "#86206e"), ("last_reentry", "0.5")):
            axis.axvline(marks[key], color=color, linewidth=0.8, alpha=0.7, linestyle="--")
        axis.set_xlabel("Rollout lead")

    if (directory / "forward.npz").exists():
        with np.load(directory / "forward.npz") as b:
            lead = b["lead"]
            fig, ax = plt.subplots(4, 1, figsize=(12, 11), sharex=True, layout="constrained")
            ax[0].axhspan(*manifest["band"], color="#d7e4ef", alpha=0.7)
            from matplotlib.transforms import blended_transform_factory
            transform = blended_transform_factory(ax[0].transData, ax[0].transAxes)
            for key, y, color in (("exits", 0.97, "#b35b19"), ("entries", 0.93, "#48789b")):
                ax[0].plot(marks[key], np.full(len(marks[key]), y), linestyle="none", marker="|",
                           markersize=4, color=color, transform=transform)
            for axis, series, label in (
                (ax[0], ("ke", "ke_corrected_next"), "Kinetic energy"),
                (ax[1], ("l_chi",), "Consistency loss"),
                (ax[2], ("generation", "propagation", "interference", "replay_loss"), "One-call loss budget"),
                (ax[3], ("two_direct_loss", "two_latent_loss", "two_replay_loss"), "Two-call loss budget"),
            ):
                for key in series:
                    x = lead + 1 if key == "ke_corrected_next" else lead
                    axis.plot(x, b[key], linewidth=0.9, label=key.replace("_", " "))
                events(axis)
                axis.set_ylabel(label)
                axis.legend(loc="upper right")
            save(fig, "finite_budgets")
            fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True, layout="constrained")
            for axis, series, label in (
                (ax[0], ("ke_drift", "finite_ke_retention", "replay_ke"), "KE response"),
                (ax[1], ("enstrophy", "enstrophy_corrected_next"), "Enstrophy"),
                (ax[2], ("band_component", "consistency_component"), "Drift functional"),
            ):
                for key in series:
                    axis.plot(lead, b[key], linewidth=0.9, label=key.replace("_", " "))
                events(axis)
                axis.set_ylabel(label)
                axis.legend(loc="upper right")
            save(fig, "physical_response")
    if (directory / "directional.npz").exists():
        with np.load(directory / "directional.npz") as b:
            fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True, layout="constrained")
            for mode in BASES:
                ax[0].plot(b["lead"], b[mode + "_correction_coarse"][:, 6], ".-", label=mode)
                ax[1].plot(b["lead"], b[mode + "_correction_coarse"][:, 3], ".-", label=mode)
                ax[2].plot(b["lead"], b[mode + "_two_call_matched"][:, 3], ".-", label=mode)
            for axis, ylabel in zip(ax, ("Local disagreement gain", "One-call relative residual",
                                         "Two-call relative residual"), strict=True):
                events(axis)
                axis.set_ylabel(ylabel)
                axis.legend()
            save(fig, "directional_response")
            lead = b["lead"]
            for key, label in (("ke", "Kinetic energy"), ("enstrophy", "Enstrophy")):
                fig, ax = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
                for n, axis in zip(dict.fromkeys(marks[x] for x in
                                    ("first_exit", "ke_peak", "chi_peak", "last_reentry")), ax.ravel()):
                    hits = np.flatnonzero(lead == n)
                    if not hits.size:
                        axis.set_axis_off()
                        continue
                    for mode in BASES:
                        shells = b[mode + f"_{key}_shells"][hits[0]]
                        k = np.arange(shells.size)
                        keep = (shells > 0) & (k > 0)
                        axis.loglog(k[keep], shells[keep], label=mode)
                    axis.set(title=f"Lead {n:,}", xlabel="Fourier shell", ylabel=label)
                    axis.legend()
                save(fig, f"{key}_shells")
    if (directory / "spectrum.npz").exists():
        with np.load(directory / "spectrum.npz") as b:
            if "operator" in b and "singular_values" in b:
                fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True, layout="constrained")
                for axis, op, ylabel in zip(ax, ("DAD", "latent_0", "two_call"),
                                            ("Coarse one-call gain", "Latent return gain", "Two-call coarse gain"),
                                            strict=True):
                    for mode in BASES:
                        hit = (b["base"] == mode) & (b["operator"] == op) & (b["solve"] == "sv")
                        if not hit.any():
                            continue
                        axis.plot(b["lead"][hit], b["singular_values"][hit, 0], ".-", label=mode)
                        flagged = hit & ~b["converged"]
                        axis.plot(b["lead"][flagged], b["singular_values"][flagged, 0], "x", color="black")
                    axis.set_ylabel(ylabel)
                    if axis.lines:
                        axis.legend()
                    events(axis)
                save(fig, "leading_singular_gains")
                if "log_growth_rate" in b:
                    fig, axis = plt.subplots(figsize=(11, 4), layout="constrained")
                    for h in HORIZONS:
                        hit = b["operator"] == f"ordered_{h}"
                        if hit.any():
                            axis.plot(b["lead"][hit], b["log_growth_rate"][hit], ".-", label=f"{h} calls")
                    events(axis)
                    axis.set_ylabel("Ordered log growth per unit time")
                    axis.legend()
                    save(fig, "ordered_growth")
    if (directory / "forward_fields.npz").exists():
        with np.load(directory / "forward_fields.npz") as b:
            for n in dict.fromkeys(marks[k] for k in ("first_exit", "ke_peak", "chi_peak", "last_reentry")):
                prefix = f"forward.{n}.field_"
                if prefix + "disagreement_phys" not in b:
                    continue
                fig, axs = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
                for axis, key in zip(axs.ravel(), ("disagreement", "generation", "propagation",
                                                    "two_fine", "two_latent", "replay"), strict=True):
                    field = b[prefix + key + "_phys"]
                    scale = float(np.max(np.abs(field))) or 1.
                    image = axis.imshow(field, cmap="RdBu_r", origin="lower", vmin=-scale, vmax=scale)
                    axis.set(title=key.replace("_", " "))
                    axis.set_axis_off()
                    fig.colorbar(image, ax=axis, shrink=0.72)
                fig.suptitle(f"Physical vorticity fields at lead {n:,}")
                save(fig, f"landmark_fields_{n}")
    if (directory / "trial.npz").exists():
        with np.load(directory / "trial.npz") as b:
            for n, steps, labels, rows, archived in zip(
                b["lead"], b["steps"], b["branches"], b["values"], b["archived_ke"], strict=True,
            ):
                fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
                ax[0].axhspan(*manifest["band"], color="#d7e4ef", alpha=0.7)
                ax[0].plot(n + steps, archived, "k:", label="archive")
                for label, values in zip(labels, rows, strict=True):
                    for j, axis in enumerate(ax):
                        axis.plot(n + steps, values[:, j], linewidth=1., label=label)
                for axis, label in zip(ax, ("Kinetic energy", "Enstrophy", "Consistency loss"), strict=True):
                    events(axis)
                    axis.set_xlim(n, n + TRIAL_STEPS)
                    axis.set_ylabel(label)
                ax[0].legend(ncol=4)
                save(fig, f"trial_{n}")
    print(f"figures {plots}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("manifest", "pilot", "compute", "merge", "plot"))
    p.add_argument("--output-root", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--family", choices=("all", "forward", "directional", "spectrum", "trial"), default="all")
    p.add_argument("--shard-id", type=int)
    p.add_argument("--task-id", action="append")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--forward-shards", type=int, default=8)
    p.add_argument("--directional-shards", type=int, default=8)
    p.add_argument("--spectral-shards", type=int, default=8)
    p.add_argument("--pilot-kind", choices=("toy", "forward", "spectral"), default="forward")
    p.add_argument("--pilot-manifest", action="store_true")
    p.add_argument("--retry-nonconverged", action="store_true")
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args()


def main():
    args = parse_args()
    root, path = args.output_root, args.manifest
    if args.shard_id is not None and args.shard_id < 0:
        raise ValueError("shard ID must be nonnegative")
    if args.stage == "manifest":
        if min(args.forward_shards, args.directional_shards, args.spectral_shards) < 1:
            raise ValueError("shard counts must be positive")
        make_manifest(path, args.forward_shards, args.directional_shards, args.spectral_shards, args.pilot_manifest)
    elif args.stage == "pilot":
        if args.pilot_kind == "toy":
            results = toy()
            save_json(root / "toy.json", results)
            print(json.dumps(results, indent=2))
        else:
            if not read_json(path)["pilot"]:
                raise ValueError("GPU pilots need a pilot manifest")
            timing, reused = run_tasks(root, path, args, pilot_kind=args.pilot_kind)
            timing_path = root / f"timing_{args.pilot_kind}_{args.shard_id}.json"
            if timing:
                save_json(timing_path, dict(elapsed_s=timing, reused=reused))
    elif args.stage == "compute":
        run_tasks(root, path, args)
    elif args.stage == "merge":
        merge(root, path, args.allow_partial)
    else:
        plot(root, path)


if __name__ == "__main__":
    main()
