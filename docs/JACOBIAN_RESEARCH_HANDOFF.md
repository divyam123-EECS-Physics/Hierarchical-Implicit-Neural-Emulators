# HINE Jacobian stability research handoff

This document is an agent-first continuation guide and a compact scientific brief. It reconstructs the project from the local Cursor exports, implementation plans, current repository, worktrees, checkpoints, and saved numerical artifacts. Facts marked **verified** were checked directly in code or saved data. Items marked **chat report** were reported by a prior agent in a Cursor conversation but were not independently recomputed for this handoff. **Inference** identifies an interpretation rather than a measured result.

## 1. The question and the current evidence

HINE predicts a fine vorticity field and a hierarchy of future coarse fields. The research question is whether the hierarchy changes error propagation in a way that explains unusually long kinetic-energy survival. The work has moved from broad eigenvalue questions to a more precise decomposition:

1. Where is the learned map linearized: at DNS inputs, at the actual free-rollout inputs, or after enforcing fine/coarse consistency?
2. How do fine error and latent error propagate through `A`, `B`, `C`, and `K`?
3. Does the latent loop oppose the direct fine path, and does opposition actually reduce the relevant norm or energy?
4. Are the effects concentrated in block-average, within-block, or Fourier bands?
5. How do local linear diagnostics relate to the observed transition out of and back into the kinetic-energy reference band?

The strongest current evidence is mixed:

- **Verified:** on short matched trajectories, normalized direct traces and isolated directional energy changes are negative for the four L=1/L=2, forcing-4/forcing-5 settings in the trace-comparison suite. The latent loop's sampled two-step net energy effect is positive in both L=2 settings. See `eval/TRACE_COMPARE_REPORT.md` and `/pscratch/sd/d/divyam/hine_runs/trace_compare/n20_loader/summary.json`.
- **Verified:** in the forcing-5 stem-96085 instability interval, Fourier-resolved `Ae` and `B eta` contributions are constructively aligned in aggregate. Every reported fine-grid physical band has energy ratio above one; shells 1–3 contain about 70.1% of the self-channel energy and have cosine about 0.953. This does not support the original hypothesis that the cross channel cancels the self channel during this interval. See `/pscratch/sd/d/divyam/hine_runs/fourier_channel_analysis/fkx5_stem96085/REPORT.md`.
- **Chat report:** coarse-lift spectra on forcing 4 found leading `|lambda|` around 0.4–0.5 for `T=C D†`, while leading singular values could exceed one. This is consistent with a non-normal operator and shows why eigenvalue magnitude and maximum gain must be kept separate.
- **Inference:** local hierarchy-related damping may still exist in other directions, evaluation points, times, or metrics. The current evidence rules out a simple global story in which latent cross-channel cancellation alone explains the long rollout.

Use “within the kinetic-energy reference band,” “locally attenuating on the tested direction,” or “partial spectrum” in presentations. Avoid “provably stable.”

## 2. Model, indexing, and notation

### Direct-step maps

The active HINE architecture is in `model_plus.py` and `ufno_plus.py`. `FutureINNPlus.sample()` feeds the previous high state and coarse forecasts into the EMA network and replaces them with the returned complete states. The U-Net adds coarse features inside the encoder and produces coarse heads from decoder resolutions. There is no external `u + delta_u` Euler reconstruction in the evaluation map.

For L=2 (`num_coarse=1`):

```text
g, h = ema_vit(u_n, [z_{n+1}], t=1)
g     = predicted u_{n+1}
h     = predicted z_{n+2}
```

At a teacher-forced point, `z_{n+1}=D u_{n+1}`. A free rollout starts from `(u_0, D u_1)` and repeatedly applies the same direct-step map.

For L=1, the ablation map is fine-only: `u_n -> u_{n+1}`. `AblationEmulator.sample()` returns the complete fine prediction. Auxiliary-head L=1 variants may produce training heads, but the autonomous fine map still has no latent feedback state.

L=3 through L=5 extend the list of future coarse inputs and outputs. Most detailed error algebra in this document is implemented and validated only for L=2. Do not copy the L=2 off-graph block or retention recursion into deeper hierarchies without deriving the additional staggered errors and checking the latent index convention.

### State dimensions and pooling

For the principal 256-to-32 L=2 checkpoints:

```text
N = 256^2 fine coordinates
M = 32^2 latent coordinates
D = non-overlapping 8x8 average pooling
D† = block repetition, so D D† = I_M
D* = Euclidean adjoint = D† / 8^2
P = D† D
Q = I_N - P
```

`D†` and `D*` differ by a factor of 64. The lift used in the coarse-lift and consistency correction is `D†`.

### Error variables

The realized free-rollout errors are

```text
e_n   = u_hat_n - u_n
eta_n = z_hat_{n+1} - D u_{n+1}.
```

At a teacher-forced base `(u_n,D u_{n+1})`, the learned blocks are

```text
A_n = partial g / partial u
B_n = partial g / partial z
C_n = partial h / partial u
K_n = partial h / partial z.
```

The first-order recursions are

```text
e_{n+1}   = A_n e_n + B_n eta_n + epsilon^u_n + r^u_n
eta_{n+1} = C_n e_n + K_n eta_n + epsilon^z_n + r^z_n,
```

where

```text
epsilon^u_n = g(u_n,D u_{n+1}) - u_{n+1}
epsilon^z_n = h(u_n,D u_{n+1}) - D u_{n+2}
```

and `r^u_n`, `r^z_n` are nonlinear Taylor remainders for the realized error. The Task 1 report contains additional accumulated injection and retention channels. Its `r_H` and `r_z` are truncated first-factor approximations; they are not an exact split of `rho_n`.

Three coordinates must remain distinct:

| Quantity | Definition | Meaning |
| --- | --- | --- |
| Latent error | `eta_n = z_hat_{n+1} - D u_{n+1}` | Error of the future coarse forecast against coarse DNS. |
| Fine/coarse consistency | `d_n = D u_hat_n - z_hat_n` | Disagreement between two predictions for the same coarse-time state. |
| Physical off-graph error | `nu_n = eta_n - D Phi'_n e_n` | Departure from the tangent image of the physical fine error under the DNS flow map. |

The quick proxy `eta_n-D e_n` is not the physical off-graph definition. The sampled physical series uses a 512-grid Py2D JVP and is stored separately in `flow_nu.npz`.

### Units and time

The model sees `Omega/10`. Multiplying an input direction and output JVP by the same normalization makes the linear Jacobian numerically unchanged, but error norms and physical energy computations must restore the factor of 10 exactly once.

The stored evaluation frames are 0.01 apart. Keeping every fifth frame gives one emulator step `Delta t=0.05`, corresponding to 500 DNS microsteps at `dt_dns=1e-4`. Difference-quotient quantities such as `(A-I)/Delta t` are labels derived from the direct-step Jacobian; the network is not rewritten as a tendency model.

### Jacobian implementation

`eval/l2_fd_jvp.py` has a legacy finite-difference filename and header. Its current `jvp_pair()` calls `torch.autograd.functional.jvp`. Task 1 network blocks therefore use autograd JVPs in float64. Physical `Phi'` actions use the 512-grid Py2D JAX JVP when the run is labeled `py2d_jvp`; proxy mode replaces `D Phi'` by `D` and must remain explicitly labeled.

## 3. Evaluation points and directions

The project now distinguishes three bases for the same learned blocks:

| Mode | Base | Current state |
| --- | --- | --- |
| DNS-centered | `(u_n, D u_{n+1})` | Complete at 19 selected stem-96085 leads. |
| Prediction-centered | `(u_hat_n, z_hat_{n+1})` | Implemented in `eval_stem96085_jacobian_modes.py`; part files incomplete at handoff. |
| Consistency-corrected | `(u_hat_n-D† d_n, z_hat_{n+1})`, where `d_n=D u_hat_n-z_hat_n` | Implemented; correction preserves `Q u_hat_n` and enforces `D u_hat_n^c=z_hat_n`; part files incomplete. |

The evaluation point and the probe direction are independent choices. The DNS-centered 19-lead suite uses teacher-forced one-step residuals for its `dir_*` and feedback direction fields. The long-horizon energy and Fourier-channel suites linearize at DNS but apply the blocks to realized free-rollout errors `e_n` and `eta_n`. Prediction and consistency modes use those same realized errors for directional diagnostics.

Always state both choices in captions. “Jacobian on ground truth” describes the base, not the direction.

## 4. Research chronology and decisions

The citations below are local Cursor exports. Line numbers identify the relevant user request or decision, not a complete transcript.

### October 2026: baseline rollout and Jacobian infrastructure

The early work reproduced HINE evaluation, converted the Py2D data, established checkpoint and dataset paths, and added manual Jacobian, MSE, eigenvalue, and energy-spectrum analyses. The main implementation grew inside the HINE repository rather than the separate `Spectral_Stability` project.

### November 4–5: Task 1, physical tangent, and mechanisms

The project formalized L=2 block Jacobians, direct-step versus residual-map interpretation, and physical-flow tangent comparisons. Task 1 added Hutchinson traces, the effective fine map, the parasitic off-graph block, rollout injections, and retention channels. Parallel conversations developed:

- L=1 and auxiliary/unrolled ablations;
- conditional synchronization and slow/fine directions;
- coarse response, coupled growth, and the distinction between decay of the isolated off-graph block and growth of the coupled fine/latent system.

This period established a durable caution: an isolated `S` block can contract while the coupled perturbation grows through another route.

### November 10–18: validation, coarse lift, and energy metrics

Task 1 was rerun in float64 with the 512-grid Py2D JVP and replay gates. The refined report reused expensive trace and Arnoldi results but recomputed flow replay, injection sums, and physical off-graph alignment. Its report is under `/pscratch/sd/d/divyam/hine_runs/plus_L2_m32/task1_l2_n20_float64_py2d_jvp_20261116_204958_report/`.

Coarse-lift work introduced `T=C D†`, `U=D† C`, `C`, and `CQ`, including adjoints, partial spectra, and two-step `A_{n+1}A_n e+B_{n+1}C_n e`. Energy work introduced the kinetic-energy metric `G`, signed `A/B/C/K` channel budgets, and energy-weighted operators.

### November 19–20: comparison plots and spatial blocks

The explicit context request appears in [the November 19 chat](/global/homes/d/divyam/.specstory/history/2026-11-19_10-01-04Z-jacobian-stability-analysis-brief.md:50). It fixed the need to separate confirmed decisions, suggestions, and unresolved questions.

The nine-block spatial-pooling request appears at [line 14927](/global/homes/d/divyam/.specstory/history/2026-11-19_10-01-04Z-jacobian-stability-analysis-brief.md:14927). It required the exact `P/Q/latent` 3-by-3 layout, explicit zero versus undefined traces, and per-checkpoint figures. The saved spatial results contain 33 snapshots for each L=2 forcing setting—samples 0 through 10 at steps 0, 20, and 38—rather than the planned 60.

The four-setting trace comparison now includes L=1 and L=2 for both forcing wavenumbers. This supersedes the older statement that no forcing-5 L=1 checkpoint existed. The verified checkpoint is `/pscratch/sd/d/divyam/hine_runs/k5/l1/checkpoint-last.pth`.

### November 23–25: long rollout and instability transition

The forcing-5 L=2 unstable-case request begins at [line 967](/global/homes/d/divyam/.specstory/history/2026-11-23_05-35-20Z-context-building-review.md:967). The transition-focused request appears at [line 4795](/global/homes/d/divyam/.specstory/history/2026-11-23_05-35-20Z-context-building-review.md:4795).

Several corrections followed:

- Error accumulations must begin at lead zero. Restarting sums at the left edge of a zoomed plot changes the quantity.
- Forward-only passes are appropriate for injection and consistency series that do not require JVPs; retained `r_H/r_z` channels require sequential Jacobian actions.
- Batch-size-1 and batched CUDA rollouts were not assumed bitwise identical. Later comparisons therefore had to preserve the actual saved rollout rather than regenerate it under different batching.
- TF32 was turned off for the comparable long screens and recorded in metadata. TF32 changes can alter a chaotic trajectory enough to move a later instability interval even when short-horizon errors look similar.
- The selected post-fix stem-96085 series came from the TF32-off screen that rolled ten initial conditions at a time. A later batch-size-1 screen was stopped and does not provide a matched duplicate of the full diagnostic suite.

The long rollout was extended to lead 77,336. The energy-band array contains 137 exits and 137 entries. The first exit is 56,127; the final entry is 65,815. Red and green lines in plots should be described as the first exit and last entry bounding an intermittent region.

### November 25–28: energy channels, Fourier shells, and new bases

The long-horizon energy-channel runner computes `Ae`, `B eta`, `Ce`, `K eta`, teacher-forced injections, and nonlinear residuals at DNS-centered bases. The every-100 output is complete for 1,251 input leads; the denser Fourier-shell output contains 1,934 leads, sampling every 100 across the trajectory and every 10 around the instability interval.

The original working hypothesis was selective cross-channel cancellation. The saved Fourier report instead finds constructive alignment and increased combined perturbation energy in every reported band during the selected instability window. This result is a direct qualification of the hypothesis, not a failed computation: closure errors are around machine precision and all 1,934 rows are present.

The latest implementation adds prediction-centered and consistency-corrected Jacobians at 15 selected leads. A two-node, eight-GPU allocation was still running when this handoff was prepared. Existing part files are resumable and marked complete individually, but the suites were not ready for stacking or scientific interpretation.

## 5. Code and data map

| Analysis family | Primary entry point(s) | Base and direction | Saved source |
| --- | --- | --- | --- |
| Four-setting trace comparison | `eval/eval_trace_compare.py`, `eval/trace_compare_ops.py` | DNS bases; random probes and short realized-error directions | `/pscratch/sd/d/divyam/hine_runs/trace_compare/n20_loader/` |
| Refined L=2 Task 1 | `eval/eval_l2_stability_task1.py`, `l2_operators.py`, `l2_retention.py`, `py2d_inmem.py` | DNS base; random probes, injections, and rollout channels; Py2D JVP | `/pscratch/sd/d/divyam/hine_runs/plus_L2_m32/task1_l2_n20_float64_py2d_jvp_20261116_204958_report/` |
| Parasitic and conditional synchronization | `task3_parasitic_arnoldi.py`, `task5_sync_screen.py`, `task5_hine_vs_conditional.py` | DNS/physical bases specific to each experiment | `plus_L2_m32/task3_parasitic/`, `py2d_sync/`, `plus_L2_m32/task5_hine_vs_cond/` |
| Coarse lift | `eval_l2_coarse_lift.py`, `coarse_lift_ops.py`, `coarse_lift_spectral.py`, `coarse_lift_budget.py` | Teacher-forced L=2 bases | `plus_L2_m32/coarse_lift_l2_{budget_n20,spectral_n9}/` |
| Spatial 3-by-3 traces | `eval_spatial_traces.py`, `spatial_trace_ops.py` | Teacher-forced L=2 bases; shared Rademacher probes | `/pscratch/sd/d/divyam/hine_runs/spatial_traces/l2_{k4,k5}/` |
| L=2 energy diagnostics | `eval_l2_energy.py`, `energy_l2_model.py`, `energy_metric.py` | Teacher-forced bases; realized errors | `plus_L2_m32/energy_l2/` and branch-specific copies |
| Long stem-96085 rollout | `eval_stem96085_to_data_end.py`, `eval_stem96085_error_cosines.py` | Saved TF32-off free rollout | `/pscratch/sd/d/divyam/hine_runs/k5/l2/stem96085_to_data_end/` |
| Long energy channels | `eval_stem96085_energy_errors.py` | DNS bases; realized `e,eta` | `stem96085_to_data_end/energy_error_channels/` |
| Fourier error channels | `fourier_channel_shells.py` plus long-run driver/plot plan | DNS bases; realized `e,eta`, output-shell decomposition | `/pscratch/sd/d/divyam/hine_runs/fourier_channel_analysis/fkx5_stem96085/` |
| DNS-centered transition snapshots | `eval_stem96085_gt_frames.py` | DNS bases; random probes and teacher residuals | `k5/l2/stem96085_gt_frames/` |
| Prediction/consistency modes | `eval_stem96085_jacobian_modes.py` | Saved free-rollout and corrected bases; realized errors | `k5/l2/stem96085_jacobian_modes/{prediction,consistency}/` |
| Deeper hierarchies and FNO | `eval_long_horizon_cases.py`, `eval_forward_levels.py`, FNO-specific evaluators | Depends on runner; check metadata | `plus_L{4,5}_*`, `l3_sweep/`, `fno_*` |

Principal checkpoints and data:

| Setting | Checkpoint | Evaluation data |
| --- | --- | --- |
| L=1, forcing 4 | `/pscratch/sd/d/divyam/hine_runs/ablation_l1/checkpoint-last.pth` | `/pscratch/sd/d/divyam/training_data/paper_nx256_from10000/eval` |
| L=2, forcing 4 | `/pscratch/sd/d/divyam/hine_runs/plus_L2_m32/checkpoint-last.pth` | same forcing-4 eval set |
| L=1, forcing 5 | `/pscratch/sd/d/divyam/hine_runs/k5/l1/checkpoint-last.pth` | `/pscratch/sd/d/divyam/training_data/paper_nx256_fkx5/eval` |
| L=2, forcing 5 | `/pscratch/sd/d/divyam/hine_runs/k5/l2/checkpoint-last.pth` | same forcing-5 eval set and `TACSLAB/k5_data` for the extended stem series |

The forcing-4 L=1 versus L=2 comparison is the clean hierarchy comparison. A forcing-4 versus forcing-5 comparison also changes the physical forcing and must not be attributed to hierarchy alone.

## 6. Verified result inventory

### Stem 96085 series

`stem96085_to_data_end/energy.npz` contains 77,336 leads, with `lead=1..77336`, high and coarse energies, `P/Q` energies, and all band crossings. `error_cosines/series.npz` contains lead zero through 77,336 and is marked `done=77336`.

The physical off-graph file `error_cosines/flow_nu.npz` contains 768 sampled leads. It begins at lead 784 because the 512-grid DNS dump needs the preceding AB2 state. It includes the first exit and last entry explicitly.

### DNS-centered Jacobians

`stem96085_gt_frames/meta.json` and `traces.npz` record 19 leads:

```text
30000, 42000, 50000, 52000,
56126, 56127, 56128,
58000, 60000, 62000, 63000, 64500, 65500,
65814, 65815, 65816,
67000, 71000, 75000.
```

The suite saves top spectra, singular values, category traces, spatial traces, and feedback traces. Its metadata explicitly says that `dir_*` and feedback RMS/cosines use the one-step teacher residual, not the long-rollout error.

### Long energy and Fourier channels

`energy_error_channels/every100/energy_error_channels.npz` is marked complete and contains 1,251 sampled input leads. The separate 19-lead bundle matches the DNS-centered transition selection.

`fourier_channel_analysis/fkx5_stem96085/shells.npz` contains 1,934 rows. Fine and coarse shell identity and signed-budget closure errors are at roughly `10^-15`. The report’s instability-window fine-grid summary is:

| Band | Self-energy share | Cosine of self/cross | Combined/self energy ratio |
| --- | ---: | ---: | ---: |
| 1–3 | 0.701 | 0.953 | 3.977 |
| 4–5 | 0.146 | 0.912 | 3.318 |
| 6–8 | 0.080 | 0.837 | 2.219 |
| 9–16 | 0.048 | 0.610 | 1.674 |

All remaining reported bands also have ratio above one. These are output-shell contributions, not input-to-output transfer matrices.

### Spatial traces

Both `spatial_traces/l2_k4/metrics.npz` and `spatial_traces/l2_k5/metrics.npz` contain 33 snapshots. The principal normalized traces divide by the relevant subspace dimension and do not subtract identity. Cross-subspace square traces are exact zero by projector algebra even though their actions may be nonzero; rectangular blocks have no ordinary trace and use a stated square composition where appropriate.

### Short four-setting comparison

The report’s medians include:

| Setting | `Tr(A-I)/N` | Isolated fine energy change | `Tr(K-I)/M` | Two-step loop net effect |
| --- | ---: | ---: | ---: | ---: |
| L=1, forcing 4 | -0.9889 | -0.7430 | N/A | N/A |
| L=2, forcing 4 | -0.9910 | -0.7574 | -0.7790 | +0.00338 |
| L=1, forcing 5 | -0.9802 | -0.6879 | N/A | N/A |
| L=2, forcing 5 | -0.9781 | -0.6986 | -0.7762 | +0.00408 |

These are 20-frame local diagnostics on one loader trajectory per setting. Their spread is descriptive, not a confidence interval over independent trajectories. The loop-net values are positive on the sampled random directions, so the latent loop does not reduce the two-step mean-square response in this test.

## 7. Unfinished work and safe continuation

### Prediction and consistency modes

`eval/eval_stem96085_jacobian_modes.py` targets 15 leads. At the last read, each mode had complete checks for eight leads and complete trace files for four leads. Spectra and singular-value pieces covered seven or eight leads depending on mode. No stacked `traces.npz`, final data zip, or final plot zip should be expected until every requested part is present.

The active checkout has a pre-existing local edit in this file: 37 changed lines add mathematical coarse-operator labels and three-way matched trace plots. Preserve it.

Before resuming or interpreting:

1. Check the active allocation and part-file inventory again; state can change after this document.
2. Use the script’s resume semantics. Do not delete complete part files.
3. Confirm the correction gates `D u_hat^c=z_hat` and `Q u_hat^c=Q u_hat`, plus `e/eta` agreement with `series.npz`.
4. Stack only after all 15 leads are complete for both modes. Lead 77,336 legitimately has `NaN` for any quantity requiring a successor.
5. Compare the three modes only on leads present in all three saved suites.

### Worktree consolidation

Task 1 modifications in `HINE-task1-report` and the plotting modification in `hine-energy-l2` match the main checkout byte for byte. Their branch tips are ancestors of the active branch.

Three files in `worktrees/coarse-lift-l2` differ from main:

- `eval/coarse_lift_ops.py`: main has 103 additional lines;
- `eval/eval_l2_coarse_lift.py`: main has 15 additional lines and one changed line;
- `tests/test_l2_coarse_lift.py`: main has 84 additional lines.

This pattern indicates later extensions on main. Compare functions and tests before removing the worktree; do not copy the older files over main.

### Open scientific questions

- Do prediction-centered or consistency-corrected spectra change materially at band exit and re-entry relative to DNS-centered spectra?
- Does enforcing `D u_hat_n=z_hat_n` reduce non-normal gain or only move the local base?
- Why can kinetic energy return to the reference band while `Ae` and `B eta` are constructively aligned? Candidate explanations include injection and nonlinear residual terms, phase changes, energy transfer outside the selected error metric, and changing bases.
- Which result is robust across initial conditions rather than specific to stem 96085?
- How much of the apparent hierarchy advantage survives controlled L=1 versus L=2 comparisons with identical data, batching, precision, and initial conditions?
- How should the L=2 algebra generalize to two or more latent levels without conflating distinct staggered off-graph coordinates?

## 8. Reporting rules

Every reported diagnostic should carry:

- model and forcing setting;
- checkpoint and evaluation dataset;
- base point and direction;
- lead/stem selection and sample count;
- model or physical coordinates and normalization;
- direct-step or difference-quotient units;
- random-probe count and Monte Carlo uncertainty, when applicable;
- eigensolver residual and convergence flag for partial spectra;
- whether the result is verified from an artifact, reported in chat, or inferred.

For plotting, use mathematical `A/B/C/K`, `D`, `D†`, `P`, and `Q` labels. Snapshot scatter plots use one dot per snapshot after probe averaging; individual Hutchinson probes are not snapshot dots. Use explicit N/A panels for nonexistent L=1 latent quantities. Mark the first exit at 56,127 and last entry at 65,815 while explaining the intermittent crossings inside that interval.

## 9. Sources and access limits

Primary local sources inspected:

- Cursor exports in `/global/homes/d/divyam/.specstory/history`, especially the November 19, 23, and 25 sessions;
- Cursor plans in `/global/homes/d/divyam/.cursor/plans`, especially `jacobian_evaluation_modes_628e85a9.plan.md`, `energy_error_channels_fb9df3bf.plan.md`, and `fourier_channel_shells_8b6fd41c.plan.md`;
- the active repository, its local worktrees, and recent git history;
- `TASK1_L2_README.md`, `TASK35_L2_README.md`, `ENERGY_L2_README.md`, `COARSE_LIFT_L2_README.md`, and `TRACE_COMPARE_REPORT.md`;
- saved NPZ/JSON/Markdown artifacts under `/pscratch/sd/d/divyam/hine_runs`.

The Cursor exports contain duplicated sessions and agent-generated claims. This handoff deduplicated the major histories and independently checked the result counts and central numerical claims listed as verified. It did not rerun models, resume jobs, fetch missing cloud conversations, or validate every historical number. The separate `jacobian_stability/Spectral_Stability` repository was inspected only as reference context.
