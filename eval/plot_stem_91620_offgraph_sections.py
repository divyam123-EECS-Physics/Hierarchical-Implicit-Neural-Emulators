#!/usr/bin/env python3
"""Full-sequence fine MSE and two off-graph sections for stem 91620.

The fine curve is the saved spatial MSE. The off-graph curves are the proxy
series already computed: leads 1..60 from the prefix run, and 120 leads
around the kinetic-energy exit from the exit window. No new rollout.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STEM_DIR = Path("/pscratch/sd/d/divyam/hine_runs/k5/l2/ke_long_20_tf32off/unstable/stem_91620")
EXIT_LEAD = 27995
PREFIX_LEADS = 60
# 120 leads cannot split evenly around one lead: 60 before the exit and 59 after.
WINDOW_BEFORE = 60
WINDOW_AFTER = 59


def main() -> None:
    errors = np.load(STEM_DIR / "errors.npz")
    mse_lead = np.asarray(errors["lead"], dtype=np.int64)
    mse = np.asarray(errors["mse_high"], dtype=np.float64)
    if mse_lead[0] != 1 or int(mse_lead[-1]) != mse.size:
        raise RuntimeError(f"unexpected fine-MSE leads {mse_lead[0]}..{mse_lead[-1]}")

    prefix = np.load(STEM_DIR / "task1_series" / "series.npz")
    # Index k is lead k. Index 0 is the zero error before the first step.
    if int(prefix["steps_done"]) < PREFIX_LEADS:
        raise RuntimeError(f"prefix series only has {int(prefix['steps_done'])} steps")
    early_lead = np.arange(1, PREFIX_LEADS + 1, dtype=np.int64)
    early = {
        "nu": np.asarray(prefix["nu_norm"], dtype=np.float64)[early_lead],
        "xi": np.asarray(prefix["xi_norm"], dtype=np.float64)[early_lead],
    }

    window = np.load(STEM_DIR / "task1_series_exit60" / "series.npz")
    wlead = np.asarray(window["lead"], dtype=np.int64)
    lo = EXIT_LEAD - WINDOW_BEFORE
    hi = EXIT_LEAD + WINDOW_AFTER
    keep = (wlead >= lo) & (wlead <= hi)
    if int(keep.sum()) != WINDOW_BEFORE + WINDOW_AFTER + 1:
        raise RuntimeError(f"exit series does not cover leads {lo}..{hi}")
    late_lead = wlead[keep]
    late = {
        "nu": np.asarray(window["nu_norm"], dtype=np.float64)[keep],
        "xi": np.asarray(window["xi_norm"], dtype=np.float64)[keep],
    }
    if int(late_lead[0]) != lo or int(late_lead[-1]) != hi or EXIT_LEAD not in set(late_lead.tolist()):
        raise RuntimeError("exit slice is not centered on the instability")

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.semilogy(mse_lead, np.clip(mse, 1e-16, None), color="#1f77b4", lw=0.8)
    ax.axvline(EXIT_LEAD, color="C3", ls=":", lw=1.0, label=f"first exit {EXIT_LEAD}")
    ax.set_xlabel("lead")
    ax.set_ylabel("fine spatial MSE")
    ax.set_title(f"stem {STEM_DIR.name.split('_')[-1]} fine error, full rollout")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    mse_path = STEM_DIR / "fine_mse_vs_lead.png"
    fig.savefig(mse_path, dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.4), sharey=False)
    sections = (
        (axes[0], early_lead, early, f"first {PREFIX_LEADS} leads", False),
        (axes[1], late_lead, late, f"{late_lead.size} leads around {EXIT_LEAD}", True),
    )
    for ax, lead, curves, title, mark in sections:
        ax.plot(lead, curves["nu"], color="#1f77b4", lw=1.2, label=r"$\|\nu_n\|$")
        ax.plot(lead, curves["xi"], color="#ff7f0e", lw=1.2, label=r"$\|\xi_n\|$")
        if mark:
            ax.axvline(EXIT_LEAD, color="C3", ls=":", lw=1.0, label=f"first exit {EXIT_LEAD}")
        ax.set_ylabel("norm")
        ax.set_title(title)
        ax.legend(fontsize=8, frameon=False)
        ax.grid(True, alpha=0.25)
    axes[1].set_xlabel("lead")
    fig.suptitle(r"stem 91620 proxy off-graph, $D\Phi'=D$", fontsize=12)
    fig.tight_layout()
    off_path = STEM_DIR / "offgraph_vs_lead.png"
    fig.savefig(off_path, dpi=140)
    plt.close(fig)
    print(f"early leads {int(early_lead[0])}..{int(early_lead[-1])}", flush=True)
    print(f"exit leads {int(late_lead[0])}..{int(late_lead[-1])} n={late_lead.size}", flush=True)
    print(f"wrote {mse_path}", flush=True)
    print(f"wrote {off_path}", flush=True)


if __name__ == "__main__":
    main()
