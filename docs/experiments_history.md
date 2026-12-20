# Archive Summary: Tried, Failed, and Superseded Experiments

Single consolidated record of every closed, failed, or superseded line of research prior to promoting **Dual-State Phase Memory** (`tpm_no_transport`, see [dual_state_phase_memory.md](dual_state_phase_memory.md)). Raw historical commits from the `Sakshi` repository remain locally recoverable via `git log` inside `Sakshi/.git`.

---

## 1. Pre-Block-PTD Legacy Folders (Removed from Workspace)

- **Static coupling (`mccn_validation`):** Fixed static coupling matrices $W$ bound edges to coordinate slots and collapsed to ~52–53% under arbitrary entity permutations.
- **Dynamic-Coupling Cusp Network (`dccn_validation`, `ptd_core`):** Separated fast dynamic relation matrix $A_t$ from slow weights. Constrained positive parameterization (`m_0 > 0`) fixed seed inversion (5/5 seeds `94.7–98.2%` ID, `89.1%` OOD `L=6` on small graphs; smooth control collapsed to `45.9%` on 50-step blank delays; causal node-blocking `-51.4 pp` vs irrelevant `-0.3 pp`). **Closed/modified:** monolithic unpartitioned coupling accumulated lateral noise and degraded to `49.0%` (`N=48`) / `51.4%` (`N=64`); dense algorithmic closure stayed ~50–54%.
- **Hierarchical Sparse Event-Driven PTD (`hse_ptd`, `hse_ptd_v2`, `hse_ptd_v3`):** Top-$k=4$ $\ell_1$-normalized coupling resolved monolithic collapse (`94.5%` at `N=64`, `78.9%` at `N=256`, `62.5%` at `N=1024`, event ratio `C/N → 0.14%`, `10.96×` incremental single-edge speedup at `N=1024`). **Superseded:** discrete compiled mode degraded (`46.9–62.5%`), required iterative ODE/event simulation rather than a parallel sequence scan, and lacked a competitive token-sequence formulation.
- **Other exploratory folders (`ptnc_phase1`, `cusp_seq_validation`, `clrs_benchmark`, `sakshi_core`, `stage8a`–`stage10`, `paper_acl`, `paper_icml`):** Early prototypes, graph/CLRS probes, legacy Slurm outputs, and manuscript drafts superseded by the clean `Sakshi` reproduction and Block PTD / Dual-State PTD series.

---

## 2. Clean Sakshi Stage 8A–8C / LongMemEval Series (Archived in `Sakshi/.git`)

- **Stage 8A (graph/token PTD foundation):** Scoped PASS with TRAIN-only head calibration; conventional controls also succeeded, no general superiority established.
- **Stage 8B B0–B95 (DoorKey/BabyAI/Boxoban/Pendulum/CartPole/Acrobot/WikiText):**
  - Execution boundaries, interval/rollback proofs, and causal fold mechanics repeatedly passed mathematically (e.g., B12 full 96-dim triangular Jacobian, B35 interval-certified unary feedback, B66/B77 certified phase writes, B84 closed-loop support Witness).
  - **Core empirical failures:** Recurrent memory / learning / Witness governance failed to establish a consistent advantage over matched conventional controls (`GRU`, `LSTM`, `attention`, Bayesian filter, clipped fusion, ridge/monostable, or pooled lookup). On original WikiText prefix, PTD scored `3.436` bits/byte vs gated `3.373` / LSTM `3.412` / continuous clock `3.141`. On Pendulum switches, Bayesian filter beat cusp by `129–202` return.
- **Recursive learning R1–R4 & continual/KV probes (CIFAR-100, CIFAR-100-C, SmolLM2, LongMemEval-S):**
  - CIFAR-100: fixed covariance / LDA (`55.63%`) beat Sakshi (`52.85–52.90%`, 0 vetoes).
  - CIFAR-100-C: routed paired maps helped (+0.71 to +2.36 pp), but Witness added no consistent gain; nearby severity cache mis-recalled 13 conditions.
  - SmolLM2 135M KV memory: full context remained best; learned future mass beat reservoir but missed full context.
  - LongMemEval-S: phase, Schmitt, and fold block tied on every complete-evidence outcome; fixed-32 shortlist drove the CPU latency win (`−22.8%` total, `−29.0%` p95).
- **Memory Maze 9×9 (original 64 layouts):** Monostable object memory beat phase by `21.2%` lower error; phase switching hurt behind-camera error (`+13.6%` when removed); learned 6-step planning lost `−1.125` goals vs imitation.

---

## 3. Block PTD Roadmap P0 – P1.8 (Superseded by Dual-State PTD)

- **P0 & Exploratory P1 (2 seeds, `min_dwell=3 < conv_width=4`):** Exact FP32 scan parity (`0` bit mismatches, gradcheck `2.79e-9`), BF16 unsafe (`6/4,096` endpoint flips up to margin `0.1586`). Initial `90.2%` macro-OOD depended heavily on timed dwell (`100%` vs `80.5%` BMRU) which had a `conv4` shortcut; excluding dwell trailed BMRU (`85.3%` vs `89.5%`). Parity confirmed Prop 1 (`nfsm_4 75.6%` vs monotone `~49%`).
- **P1.5 (`485` runs, `n=5`, `cw=1` on dwell/clock):** Removing `conv4` collapsed 1-bit `BlockPTD` (`49.3–60.0%`). `AdaptiveMultistatePTDLayer` (`adaptive_q4`: `±1` outer + 2 learned intermediate anchors) jumped to `95.9%` on dwell and **`80.81%`** 5-task macro-OOD (beating all 6 parallel/attention baselines, Holm `p_t ≤ 0.0479`), **but trailed sequential `GRU` (`90.56%`) by `−9.75 pp`** (`clock −23.1 pp`, `role_binding −17.2 pp`).
- **P1.6 (`760` runs, fresh `n=12` seeds `101..112`):**
  - `fixed α=1.44` tied adaptive `α` (`+1.02 pp`, Holm `p=1.0`).
  - Cubic beat `learned_q4_k1` (`+6.24 pp`, `p=0.0299`), led `k4` (`+3.91 pp`, NS).
  - Multiplicative `Δt` lifted `clock_cw1` to `92.5%` (pure `mul_dt`: `92.4%` on `clock_cw4`).
  - **Negative:** 2-layer `d=12` stack regressed (`77.74%` vs `2L_gru 90.11%`); Voronoi margin regularization was non-monotone; `torch.jit.script` removed in PyTorch 2.16, `torch.compile` requires MSVC `cl`, `addcmul` slower than eager.
  - **Fresh `n=12` confirmation FAIL:** `ptd_q4_adapt_mul_dt` **`74.38%`** vs `GRU 89.02%` (`−14.64 pp`, Holm `p_t=0.0005`), `bmru_mul_dt 77.02%`, `learned_q4_mul_dt 73.84%`, driven by bimodal seed collapses (`4/12` dwell, `5/12` clock `<60%`).
- **P1.7 optimization diagnosis (`355` runs):** `init × data` cross proved collapse was 100% init-driven (`init=106`: `99.1%` dwell / `86.1%` clock vs `init=104/109`: `~51%`), with frozen outer wells (`H(M)=0.035–0.074`, `g_anc=0.000`). **Target `<10%` collapse FAIL:** best `ptd_q4` was `7/36 (19.4%)`; `slow_tau_cos` lifted `dwell_cw1` to `88.5%` (`9/12 ≥ 90%`), `warmup_c2d` cleared `combined` collapses (`0/12`), yet `clock_cw1` remained `3–6/12` collapses.
- **P1.8 sextic potential screen (`45` runs):** Certified box (`R=1.5, h≤1/38`, mono/bi/tristable) verified live; `sextic_q5` autonomously picked `93%` tristable on dwell vs `100%` bistable on bind/combined. **Closed/deprioritized:** explicit-Euler throttling (`T≤0.25, u≤0.80`) underperformed (`53.6–66.3%`, `2–4×` slower than `ptd_q4`).

---

## 4. P1.9 Failed / Open Sub-Experiments (Kept for Transparency)

- **Learned permutation routing (`tpm_full`):** Soft routing at `tau_p=0.25` acted as continuous cross-channel diffusion during training, causing `+27.6 pp` dwell and `+25.1 pp` clock soft-hard gaps (reproduced in `tpm_no_commit` at `+31.3 pp` with `non_id_perm_frac=0.000`). Pilot 5-task macro-OOD dropped to `77.42%` (`−13.61 pp` vs `tpm_no_transport`).
- **Straight-through routing (`tpm_full_ste`, 480-step `role_swap_evidence`):** Eliminated the soft-hard gap (`−0.3 pp`) and raised `role_swap_evidence` to `71.8%` OOD (`gru 60.6%`, `deltaproduct 69.8%`), **but** `swap_non_id_frac` remained `0.00` (models solved single-query 2-role swaps via a parity-flag shortcut rather than triggering sparse permutations on `SWAP`).
- **No-evidence ablation (`tpm_no_evidence`):** Crashed to `70.09%` 5-task (`−20.94 pp` vs `tpm_no_transport`).
- **No-commit ablation (`tpm_no_commit`):** Dropped `overwrite_conflict` (`80.1%` vs `91.0%`), but still had soft routing enabled; clean diagonal (`P_t = I`) ablation is queued for **P2-A**.
- **Parity check (`240` steps, `n=3`):** All 5 tested models (`tpm_full, tpm_no_transport, nfsm_4, minmax_rnc, gru`) scored `49.3–51.4%` (under-trained; P1.5 used 400 steps).
- **Initial `tpm_diag_soft L=768` profile spike:** First single pass hit `1198.29 ms` (preserved in raw JSON); 5-run warmed re-check measured `33.16 ms` median (`[31.5, 33.2, 33.5, 35.0, 31.1] ms`).
