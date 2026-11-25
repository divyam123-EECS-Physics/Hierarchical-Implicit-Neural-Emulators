#!/usr/bin/env python3
"""P/Q split and downsampled cosines for the finished L=2 forward pass.

P = D+ D is the block-average projector and Q = I - P is the fine residual.
No Jacobian. Sums start at lead 0. The free error is read from the saved rollout.
"""

from __future__ import annotations

import os
import sys
import time
import zipfile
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
import torch

import eval_stem91620_forward_only as base
import eval_stem91620_task1_series as series
from l2_fd_jvp import apply_D, apply_Dplus, make_point, model_step
from l2_retention import _cos

STEM = base.STEM
NORM = base.NORM
DS = base.DS
N_STEPS = base.N_STEPS
IMG = base.IMG
MARKS = base.MARKS
OUT = base.OUT.parent / "task1_forward_pq"
PRED_HIGH = base.PRED_HIGH
PRED_COARSE = base.PRED_COARSE

VERSION = 2
FIELD_ORDER = ("e", "sum", "rho", "eps")
FIELD_TEX = {
    "e": "e",
    "sum": r"\sum\epsilon^u",
    "rho": r"\rho",
    "eps": r"\epsilon^u",
}


def _pq_combinations():
    """Every unordered pair of fields, with all four P/Q placements, plus P-vs-Q of the same field."""
    within_p, within_q, cross, keys = [], [], [], []
    for i, left in enumerate(FIELD_ORDER):
        for right in FIELD_ORDER[i + 1 :]:
            for op, bucket in (("P", within_p), ("Q", within_q)):
                key = f"cos_{op}{left}_{op}{right}"
                label = rf"$\cos({op}{FIELD_TEX[left]},{op}{FIELD_TEX[right]})$"
                bucket.append((key, label, f"{key}.png"))
                keys.append(key)
            for first, second in (("P", "Q"), ("Q", "P")):
                key = f"cos_{first}{left}_{second}{right}"
                label = rf"$\cos({first}{FIELD_TEX[left]},{second}{FIELD_TEX[right]})$"
                cross.append((key, label, f"{key}.png"))
                keys.append(key)
        key = f"cos_P{left}_Q{left}"
        label = rf"$\cos(P{FIELD_TEX[left]},Q{FIELD_TEX[left]})$"
        cross.append((key, label, f"{key}.png"))
        keys.append(key)
    return tuple(keys), tuple(within_p), tuple(within_q), tuple(cross)


PQ_KEYS, WITHIN_P, WITHIN_Q, CROSS = _pq_combinations()

NORM_KEYS = (
    "pe_norm",
    "qe_norm",
    "psum_norm",
    "qsum_norm",
    "prho_norm",
    "qrho_norm",
    "peps_norm",
    "qeps_norm",
    "R_p",
    "R_q",
    "frac_pe",
    "frac_qe",
    "e_norm",
)
COS_KEYS = PQ_KEYS + (
    "cos_de_eta",
    "cos_deps_eps_z",
    "cos_dsum_sum_z",
    "cos_drho_rho_eta",
    "cos_de_nu",
    "cos_deps_xi",
    "cos_eta_dsum",
    "cos_rho_eta_dsum",
    "cos_eta_drho",
    "cos_nu_dsum",
    "cos_de_drho",
    "cos_de_dsum",
    "cos_identity_sum",
    "cos_identity_rho",
)
KEYS = NORM_KEYS + COS_KEYS

PART2 = (
    ("cos_de_eta", r"$\cos(De,\eta)$", "cos_de_eta.png"),
    ("cos_deps_eps_z", r"$\cos(D\epsilon^u,\epsilon^z)$", "cos_deps_eps_z.png"),
    ("cos_dsum_sum_z", r"$\cos(D\sum\epsilon^u,\sum\epsilon^z)$", "cos_dsum_sum_z.png"),
    ("cos_drho_rho_eta", r"$\cos(D\rho,\rho^{\eta})$", "cos_drho_rho_eta.png"),
    ("cos_de_nu", r"$\cos(De,\nu)$", "cos_de_nu.png"),
    ("cos_deps_xi", r"$\cos(D\epsilon^u,\xi)$", "cos_deps_xi.png"),
    ("cos_eta_dsum", r"$\cos(\eta,D\sum\epsilon^u)$", "cos_eta_dsum.png"),
    ("cos_rho_eta_dsum", r"$\cos(\rho^{\eta},D\sum\epsilon^u)$", "cos_rho_eta_dsum.png"),
    ("cos_eta_drho", r"$\cos(\eta,D\rho)$", "cos_eta_drho.png"),
    ("cos_nu_dsum", r"$\cos(\nu,D\sum\epsilon^u)$", "cos_nu_dsum.png"),
    ("cos_de_drho", r"$\cos(De,D\rho)$", "cos_de_drho.png"),
    ("cos_de_dsum", r"$\cos(De,D\sum\epsilon^u)$", "cos_de_dsum.png"),
)


def apply_P(v: torch.Tensor) -> torch.Tensor:
    return apply_Dplus(apply_D(v, DS), DS)


def apply_Q(v: torch.Tensor) -> torch.Tensor:
    return v - apply_P(v)


def _empty() -> dict[str, np.ndarray]:
    return {key: np.full(N_STEPS + 1, np.nan, dtype=np.float64) for key in KEYS}


def _fraction(part: float, whole: float) -> float:
    if not np.isfinite(part) or not np.isfinite(whole) or whole == 0.0:
        return float("nan")
    return (part / whole) ** 2


def record(store, index, e, eta, sum_u, sum_z, eps_u, eps_z) -> None:
    rho = e - sum_u
    rho_eta = eta - sum_z
    pe, qe = apply_P(e), apply_Q(e)
    psum, qsum = apply_P(sum_u), apply_Q(sum_u)
    prho, qrho = apply_P(rho), apply_Q(rho)
    peps, qeps = apply_P(eps_u), apply_Q(eps_u)
    pieces = {
        "e": (pe, qe),
        "sum": (psum, qsum),
        "rho": (prho, qrho),
        "eps": (peps, qeps),
    }
    de = apply_D(e, DS)
    dsum = apply_D(sum_u, DS)
    drho = apply_D(rho, DS)
    deps = apply_D(eps_u, DS)
    nu = eta - de
    xi = eps_z - deps
    e_norm = series.pnorm(e)
    pe_norm = series.pnorm(pe)
    qe_norm = series.pnorm(qe)
    psum_norm = series.pnorm(psum)
    qsum_norm = series.pnorm(qsum)
    store["e_norm"][index] = e_norm
    store["pe_norm"][index] = pe_norm
    store["qe_norm"][index] = qe_norm
    store["psum_norm"][index] = psum_norm
    store["qsum_norm"][index] = qsum_norm
    store["prho_norm"][index] = series.pnorm(prho)
    store["qrho_norm"][index] = series.pnorm(qrho)
    store["peps_norm"][index] = series.pnorm(peps)
    store["qeps_norm"][index] = series.pnorm(qeps)
    store["R_p"][index] = pe_norm - psum_norm
    store["R_q"][index] = qe_norm - qsum_norm
    store["frac_pe"][index] = _fraction(pe_norm, e_norm)
    store["frac_qe"][index] = _fraction(qe_norm, e_norm)
    for i, left in enumerate(FIELD_ORDER):
        for j, right in enumerate(FIELD_ORDER):
            if i < j:
                store[f"cos_P{left}_P{right}"][index] = _cos(pieces[left][0], pieces[right][0])
                store[f"cos_Q{left}_Q{right}"][index] = _cos(pieces[left][1], pieces[right][1])
                store[f"cos_Q{left}_P{right}"][index] = _cos(pieces[left][1], pieces[right][0])
            if i <= j:
                store[f"cos_P{left}_Q{right}"][index] = _cos(pieces[left][0], pieces[right][1])
    store["cos_de_eta"][index] = _cos(de, eta)
    store["cos_deps_eps_z"][index] = _cos(deps, eps_z)
    store["cos_dsum_sum_z"][index] = _cos(dsum, sum_z)
    store["cos_drho_rho_eta"][index] = _cos(drho, rho_eta)
    store["cos_de_nu"][index] = _cos(de, nu)
    store["cos_deps_xi"][index] = _cos(deps, xi)
    store["cos_eta_dsum"][index] = _cos(eta, dsum)
    store["cos_rho_eta_dsum"][index] = _cos(rho_eta, dsum)
    store["cos_eta_drho"][index] = _cos(eta, drho)
    store["cos_nu_dsum"][index] = _cos(nu, dsum)
    store["cos_de_drho"][index] = _cos(de, drho)
    store["cos_de_dsum"][index] = _cos(de, dsum)
    store["cos_identity_sum"][index] = store["cos_Pe_Psum"][index] - store["cos_de_dsum"][index]
    store["cos_identity_rho"][index] = store["cos_Pe_Prho"][index] - store["cos_de_drho"][index]


def _state_path() -> Path:
    return OUT / "state.pt"


def _series_path() -> Path:
    return OUT / "series.npz"


def save_checkpoint(steps_done, store, sum_u, sum_z) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    blob = {
        "steps_done": int(steps_done),
        "n_steps": int(N_STEPS),
        "version": int(VERSION),
        "series": {key: np.asarray(val) for key, val in store.items()},
        "sum_u": sum_u.detach().cpu(),
        "sum_z": sum_z.detach().cpu(),
    }
    tmp = OUT / "state.tmp.pt"
    torch.save(blob, tmp)
    os.replace(tmp, _state_path())
    arrays = {key: np.asarray(val) for key, val in store.items()}
    arrays["steps_done"] = np.asarray(steps_done, dtype=np.int64)
    arrays["n_steps"] = np.asarray(N_STEPS, dtype=np.int64)
    arrays["lead"] = np.arange(N_STEPS + 1, dtype=np.int64)
    arrays["mark_leads"] = np.asarray(MARKS, dtype=np.int64)
    arrays["stem"] = np.asarray(STEM, dtype=np.int64)
    arrays["version"] = np.asarray(VERSION, dtype=np.int64)
    tmp_np = OUT / "series.tmp.npz"
    np.savez_compressed(tmp_np, **arrays)
    os.replace(tmp_np, _series_path())


def load_checkpoint(device, dtype):
    path = _state_path()
    store = _empty()
    if not path.is_file():
        return 0, store, None, None
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    if int(blob["n_steps"]) != N_STEPS:
        raise RuntimeError(f"checkpoint n_steps {blob['n_steps']} != {N_STEPS}")
    if int(blob.get("version", 1)) != VERSION:
        print(f"checkpoint version {blob.get('version', 1)} is not {VERSION}, starting over", flush=True)
        return 0, store, None, None
    for key, val in blob["series"].items():
        if key in store:
            store[key] = np.asarray(val, dtype=np.float64)
    sum_u = blob["sum_u"].to(device=device, dtype=dtype)
    sum_z = blob["sum_z"].to(device=device, dtype=dtype)
    print(f"resume at step {int(blob['steps_done'])}", flush=True)
    return int(blob["steps_done"]), store, sum_u, sum_z


def run_stream(device) -> None:
    model, ema, dtype = series.load_bundle(device)
    steps_done, store, sum_u, sum_z = load_checkpoint(device, dtype)
    if steps_done >= N_STEPS:
        print("P/Q pass already complete", flush=True)
        return
    frames = series.FrameCache()
    pred_h = np.load(PRED_HIGH, mmap_mode="r")
    pred_c = np.load(PRED_COARSE, mmap_mode="r")
    reference = base._series_path()
    ref_e = None
    if reference.is_file():
        with np.load(reference) as ref:
            ref_e = np.asarray(ref["e_norm"], dtype=np.float64)
    zero_e = torch.zeros(1, 1, IMG, IMG, device=device, dtype=dtype)
    zero_eta = torch.zeros(1, 1, IMG // DS, IMG // DS, device=device, dtype=dtype)
    if sum_u is None:
        sum_u = torch.zeros_like(zero_e)
        sum_z = torch.zeros_like(zero_eta)
    if steps_done == 0 and not np.isfinite(store["pe_norm"][0]):
        record(store, 0, zero_e, zero_eta, sum_u, sum_z, zero_e, zero_eta)
        save_checkpoint(0, store, sum_u, sum_z)
    t0 = time.time()
    started = steps_done
    for n in range(steps_done, N_STEPS):
        point = make_point(
            [frames.omega(n), frames.omega(n + 1), frames.omega(n + 2)],
            model,
            device,
            dtype,
            NORM,
        )
        with torch.inference_mode():
            g, h = model_step(ema, point.u, point.z, point.t)
        eps_u = (g - point.u_next).detach()
        eps_z = (h - point.z_next).detach()
        sum_u = (sum_u + eps_u).detach()
        sum_z = (sum_z + eps_z).detach()
        e, eta = base.error_at(n + 1, frames, pred_h, pred_c, device, dtype)
        record(store, n + 1, e, eta, sum_u, sum_z, eps_u, eps_z)
        steps_done = n + 1
        if ref_e is not None and steps_done in (1, 200):
            gap = abs(store["e_norm"][steps_done] - ref_e[steps_done])
            if gap > 1e-3 * max(abs(ref_e[steps_done]), 1.0):
                raise RuntimeError(
                    f"e at lead {steps_done} differs from the finished forward series by {gap:.3e}"
                )
        if steps_done % 200 == 0 or steps_done == N_STEPS:
            save_checkpoint(steps_done, store, sum_u, sum_z)
        if steps_done == started + 1 or steps_done % 50 == 0:
            rate = (steps_done - started) / max(time.time() - t0, 1e-6)
            print(
                f"step {steps_done}/{N_STEPS} {rate:.2f} step/s "
                f"Pe={store['pe_norm'][steps_done]:.4e} "
                f"Qe={store['qe_norm'][steps_done]:.4e} "
                f"id={store['cos_identity_sum'][steps_done]:.3e}",
                flush=True,
            )
    show = np.arange(N_STEPS + 1) >= 1
    for key in ("cos_identity_sum", "cos_identity_rho", "cos_Pe_Qe"):
        vals = store[key][show]
        vals = vals[np.isfinite(vals)]
        print(f"{key} max abs {float(np.max(np.abs(vals))):.3e}", flush=True)
    print(f"wrote {_series_path()}", flush=True)


def _cosine_sheet(plot_dir: Path, lead, show, data, rows, stack_name, title) -> None:
    fig, axes = plt.subplots(len(rows), 1, figsize=(8.6, 2.6 * len(rows)), sharex=True)
    if len(rows) == 1:
        axes = [axes]
    for ax, (key, label, name) in zip(axes, rows):
        y = data[key][show]
        one, ax_one = plt.subplots(figsize=(8.6, 3.2))
        body = y[lead[show] >= 500]
        finite = body[np.isfinite(body)]
        ylim = None
        if finite.size:
            lo, hi = np.percentile(finite, [1, 99])
            pad = 0.12 * max(float(hi - lo), 1e-3)
            ylim = (float(lo - pad), float(hi + pad))
        for target in (ax, ax_one):
            target.plot(lead[show], y, lw=0.7, color="C0", label=label)
            target.axhline(0.0, color="0.4", lw=0.6)
            base._mark(target)
            target.set_ylabel("cosine")
            target.grid(True, alpha=0.25)
            target.legend(fontsize=8, frameon=False)
            if ylim is not None:
                target.set_ylim(*ylim)
        ax_one.set_xlabel("lead")
        ax_one.set_title(label + r", axis scaled to leads after 500")
        one.tight_layout()
        one.savefig(plot_dir / name, dpi=140)
        plt.close(one)
    axes[-1].set_xlabel("lead")
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    fig.savefig(plot_dir / stack_name, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _panel(plot_dir, lead, show, data, name, title, rows, ylabel) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for key, label in rows:
        ax.plot(lead[show], data[key][show], lw=0.8, label=label)
    base._mark(ax)
    ax.set_xlabel("lead")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / name, dpi=140)
    plt.close(fig)


def run_plot() -> None:
    with np.load(_series_path()) as z:
        done = int(np.asarray(z["steps_done"]))
        n_steps = int(np.asarray(z["n_steps"]))
        lead = np.asarray(z["lead"])
        data = {key: np.asarray(z[key], dtype=np.float64) for key in KEYS}
    if done < n_steps:
        raise RuntimeError(f"P/Q pass stopped at {done}/{n_steps}")
    plot_dir = OUT / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    show = lead >= 1
    title = f"stem {STEM}, L=2, sums from lead 0"
    _panel(
        plot_dir,
        lead,
        show,
        data,
        "norms_pq.png",
        title,
        (
            ("pe_norm", r"$\|Pe\|$"),
            ("qe_norm", r"$\|Qe\|$"),
            ("psum_norm", r"$\|P\sum\epsilon^u\|$"),
            ("qsum_norm", r"$\|Q\sum\epsilon^u\|$"),
            ("prho_norm", r"$\|P\rho\|$"),
            ("qrho_norm", r"$\|Q\rho\|$"),
            ("peps_norm", r"$\|P\epsilon^u\|$"),
            ("qeps_norm", r"$\|Q\epsilon^u\|$"),
        ),
        "norm",
    )
    _panel(
        plot_dir,
        lead,
        show,
        data,
        "retention_pq.png",
        title,
        (
            ("R_p", r"$\|Pe\|-\|P\sum\epsilon^u\|$"),
            ("R_q", r"$\|Qe\|-\|Q\sum\epsilon^u\|$"),
        ),
        "norm",
    )
    _panel(
        plot_dir,
        lead,
        show,
        data,
        "fractions_pq.png",
        title + r", $\|P\|^2+\|Q\|^2=\|e\|^2$",
        (
            ("frac_pe", r"$\|Pe\|^2/\|e\|^2$"),
            ("frac_qe", r"$\|Qe\|^2/\|e\|^2$"),
        ),
        "fraction",
    )
    _cosine_sheet(plot_dir, lead, show, data, WITHIN_P, "cosines_within_p.png", title + r", within $P$")
    _cosine_sheet(plot_dir, lead, show, data, WITHIN_Q, "cosines_within_q.png", title + r", within $Q$")
    _cosine_sheet(plot_dir, lead, show, data, CROSS, "cosines_cross_pq.png", title + r", $P$ against $Q$")
    _cosine_sheet(
        plot_dir,
        lead,
        show,
        data,
        PART2,
        "cosines_downsample.png",
        title + ", downsampled fine field against the coarse list",
    )
    ident = np.concatenate(
        [
            data["cos_identity_sum"][show],
            data["cos_identity_rho"][show],
        ]
    )
    ident = ident[np.isfinite(ident)]
    print(
        f"identity max abs {float(np.max(np.abs(ident))):.3e}" if ident.size else "identity empty",
        flush=True,
    )
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    ax.plot(lead[show], data["cos_identity_sum"][show], lw=0.7, label=r"$\cos(Pe,P\sum)-\cos(De,D\sum)$")
    ax.plot(lead[show], data["cos_identity_rho"][show], lw=0.7, label=r"$\cos(Pe,P\rho)-\cos(De,D\rho)$")
    base._mark(ax)
    ax.axhline(0.0, color="0.4", lw=0.6)
    ax.set_xlabel("lead")
    ax.set_ylabel("difference")
    ax.set_title(title + ", projector identity")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "cosine_identity.png", dpi=140)
    plt.close(fig)
    zip_path = OUT.parent / "stem91620_forward_pq_plots.zip"
    if zip_path.is_file():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(plot_dir.glob("*.png")):
            zf.write(path, f"plots/{path.name}")
    print(f"wrote {plot_dir}", flush=True)
    print(f"wrote {zip_path}", flush=True)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("stream", "plot", "all"), default="all")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    if args.mode == "plot":
        run_plot()
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is not available")
    device = torch.device(args.device)
    if args.mode in ("stream", "all"):
        run_stream(device)
    if args.mode == "all":
        run_plot()


if __name__ == "__main__":
    main()
