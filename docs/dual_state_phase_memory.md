# Dual-State Phase Memory (PTD)

**Current primary architecture** for Phase Transition Dynamics inside `Sakshi/`. Supersedes explicit-Euler cubic, Adaptive Q4, and sextic PTD variants.

## 1. Architecture & Exact 5-Tuple Semigroup

Implemented in [transport_phase.py](../src/sakshi/block_ptd/transport_phase.py) (`TransportablePhaseMemoryLayer`).

Every channel maintains dual state $s_t = (e_t, m_t) \in [-1, 1] \times \{-1, +1\}$:
- **Continuous evidence** (exact constant-control exponential, zero ODE substeps):
  $$a_t = \exp(-\lambda_t \Delta t_t), \qquad e_t = a_t \odot \tilde e_t + (1 - a_t) \odot u_t$$
  with $\lambda_t \in [0, \lambda_{\max}]$, $\Delta t_t \ge 0$, $u_t \in [-1, 1]$.
- **Discrete hysteretic commitment** ($\theta_t^- < \theta_t^+$):
  $$m_t = \begin{cases} +1 & e_t \ge \theta_t^+ \\ -1 & e_t < \theta_t^- \\ \tilde m_t & \text{otherwise} \end{cases}$$
- **Optional permutation transport extension** (`use_transport=True`, experimental):
  $$\tilde e_t = P_t e_{t-1}, \qquad \tilde m_t = P_t m_{t-1}$$
  Flagship configuration uses **diagonal (`P_t = I`, `use_transport=False`)**, which exposes an exact `O(L d)` diagonal affine scan (`blelloch_exclusive_scan_affine`) during soft training (matching the dense matrix scan to `1.192e-7`, 1 FP32 ULP) and exact `O(L d)` 5-tuple semigroup evaluation in hard mode.
- **Dual-state readout:** $y_t = x_t + W_o(r_t \odot (\alpha m_t + (1 - \alpha) e_t))$, with learned per-channel $\alpha = \sigma(\text{read\_alpha})$.

### Associative 5-Tuple Segment Summary

Each segment is represented by $S = (\pi, a, b, L, H)$ per channel $i$:
- $e_S[i] = a[i] \, e_{\text{in}}[\pi[i]] + b[i]$
- $m_S[i] = +1$ iff $e_{\text{in}}[\pi[i]] \ge L[i]$ (when $m_{\text{in}} = +1$) or $\ge H[i]$ (when $m_{\text{in}} = -1$), else $-1$.
- Composition $S_2 \circ S_1$ at $j = \pi_2[i]$: $\pi_{21}[i]=\pi_1[j]$, $a_{21}[i]=a_2[i]a_1[j]$, $b_{21}[i]=a_2[i]b_1[j]+b_2[i]$, $\tilde L_2=(L_2[i]-b_1[j])/a_1[j]$, $\tilde H_2=(H_2[i]-b_1[j])/a_1[j]$, $L_{21}[i]=\mathrm{clamp}(L_1[j], \tilde L_2, \tilde H_2)$, $H_{21}[i]=\mathrm{clamp}(H_1[j], \tilde L_2, \tilde H_2)$ (exact $\pm\infty$ limits when $a_1[j]=0$).
- Identity: $(\mathrm{arange}(d), 1, 0, -\infty, +\infty)$.
- Complexity (independent-channel / single-source routing): $O(d)$ state, $O(\log L)$ scan depth, $O(L d)$ scan work, zero ODE substeps.

### Verified Unit Guarantees ([test_transport_phase.py](../tests/test_transport_phase.py), 4/4 PASS)

- **`524,288` commitment checks** (`512` seqs × `L=128` × `8` ch; `256` bijective perms + `256` arbitrary single-source maps): **`0` disagreements**, max continuous error **`3.331e-16`**.
- **FP64 affine matrix scan** (`L ∈ {1,2,7,17,32}`): `< 1e-12` vs serial reference.
- **`a = 0` exact `±∞` pullback:** zero NaNs, `< 1e-14`.
- **Subdivision caveat (tested explicitly):** continuous evidence `(a, b)` is exact under constant-control subdivision (`< 1e-15`), **but** discrete-endpoint hysteresis `m_t` can differ when an interval starts below $\theta^-$ and ends in $[\theta^-, \theta^+)$ (`e_0=-0.6, u=0.5, λ=1.0, Δt=0.6, θ^±=±0.3, m_0=+1`: single-step gives `m=+1`, two half-steps cross `e_mid=-0.3149 < -0.3` and commit `m=-1`).
- **Soft-to-hard convergence:** `tau=1e-2 → 1e-4` drops max diff `0.177 → 0.0030`; un-clamped `tau=1e-5` yields `e_diff=0.0, m_diff=0.0`.
- **Causality, right-padding, finite gradients:** verified across all 4 TPM ablation modes, `MinMaxRNCLayer`, and `DeltaProductLayer`.

---

## 2. Verified P1.9 Benchmark Results (Local CPU, `d=16, VOCAB=16`)

All models share `MatchedWrapperLM`, 240-step cosine LR (`lr=0.015`, `batch=32`, clip `1.0`), matched `tau` annealing (`0.60 → 0.12`), `cw=1` on `long_dwell_discrete` and `unseen_clock_dwell` (no conv shortcut), and exact own-generated `[ANS, EOS]` suffix evaluation. Baselines (`bmru_mul_dt`, `cmru_mul_dt`, `nfsm_4`, `minmax_rnc`, `deltaproduct`) are self-contained inspired re-implementations, not official third-party checkpoints.

### Fresh Disjoint Confirmation (`n = 12`, seeds `201..212`, `360` runs)

Raw data: [block_ptd_p19_confirm.json](../results/raw/block_ptd_p19_confirm.json), [block_ptd_p19_summary.json](../results/raw/block_ptd_p19_summary.json).

| Model | Params (`cw4`) | State (`L=768`) | `5-task` Macro-OOD | `6-task` Macro-OOD | `combined x32` (drop from `x1`) | Non-swap `<60%` |
|---|---:|---:|---:|---:|---:|---:|
| **`tpm_no_transport`** (hard 5-tuple, gap `+0.24 pp`) | `3,442` | `80` (`O(d)`) | **`88.55% ± 4.79%`** | **`83.51% ± 3.75%`** | **`77.3%`** (`−1.7 pp`) | **`0/60 (0.0%)`** |
| `gru` | `3,474` | `58` | `87.30% ± 4.77%` | `80.94% ± 4.04%` | `72.7%` (`−2.5 pp`) | `1/60` |
| `deltaproduct` | `3,282` | `112` (`O(d_s^2)`) | `85.71% ± 6.61%` | `81.50% ± 5.65%` | `51.6%` (`−34.4 pp`) | `2/60` |
| `minmax_rnc` | `3,444` | `64` | `80.82% ± 2.18%` | `75.82% ± 1.85%` | `69.0%` (`−6.6 pp`) | `0/60` |
| `bmru_mul_dt` | `3,424` | `64` | `75.54% ± 4.10%` | `72.35% ± 3.80%` | `52.3%` (`−21.1 pp`) | `5/60` |

Per-task fresh `n = 12` means (`tpm_no_transport`): `role_swap_evidence 58.3%`, `long_dwell_discrete 85.1%` (`dwell_12=94.3%, dwell_24=95.6%, dwell_48=77.8%`), `unseen_clock_dwell 93.3%` (`92.4–94.1%` across all clock rates, `10/12 ≥ 90%`), `combined_evidence 79.1%` (#1), `role_binding 95.9%` (#1, `11/12 ≥ 90%`), `overwrite_conflict 89.5%` (#1).

**Paired Holm-adjusted tests (`tpm_no_transport - other`, `n = 12`):**
- **5-task:** `bmru_mul_dt +13.01 pp [9.85, 16.18]` (`p_t=0.00001`, `p_sf=0.00195`), `minmax_rnc +7.74 pp [4.32, 11.15]` (`p_t=0.00124`, `p_sf=0.00439`), `deltaproduct +2.84 pp [−2.62, 8.31]` (`p_t=0.553`), `gru +1.25 pp [−3.15, 5.66]` (`p_t=0.553`).
- **6-task:** `bmru_mul_dt +11.16 pp [8.15, 14.18]` (`p_t=0.00002`, `p_sf=0.00195`), `minmax_rnc +7.69 pp [5.10, 10.28]` (`p_t=0.00013`, `p_sf=0.00293`), `gru +2.57 pp [−1.03, 6.18]` (`p_t=0.288`), `deltaproduct +2.01 pp [−2.22, 6.24]` (`p_t=0.318`).

### P1.9 Pilot Reference (`n = 5`, seeds `42..46`, `345` runs)

Raw data: [block_ptd_p19_runs.json](../results/raw/block_ptd_p19_runs.json).  
`tpm_no_transport` ranked #1 (`91.03%` 5-task / `84.54%` 6-task), beating `gru` (`89.46%`), `deltaproduct` (`89.14%`), `minmax_rnc` (`80.56%`), `tpm_no_commit` (`80.13%`), `tpm_full` (`77.42%`), `ptd_q4_adapt_mul_dt` (`77.06%`), `bmru_mul_dt` (`75.08%`), `nfsm_4` (`72.96%`), `tpm_no_evidence` (`70.09%`), and `cmru_mul_dt` (`65.98%`). Removing `evidence` dropped 5-task by `−20.94 pp` (Holm `p_t=0.00984`).

### Warmed Laptop CPU Profile (`B = 4, d = 16, cw = 4`)

Raw data: [block_ptd_p19_profile.json](../results/raw/block_ptd_p19_profile.json).

| Variant | Prefill `L=64 / 256 / 768` (ms) | Train step `L=64 / 256 / 768` (ms) |
|---|---:|---:|
| **`tpm_diag_hard`** (`tpm_no_transport`) | `13.79 / 15.48 /` **`29.40`** | eval-only |
| **`tpm_diag_soft`** (`tpm_no_transport`) | **`3.47 / 11.68 / 24.47`** | `22.09 / 65.56 /` **`33.16`**\* |
| `tpm_full_hard` / `tpm_full_soft` | `16.29–47.80` / `10.20–109.16` | eval-only / `43.13–444.06` |
| `bmru_mul_dt` / `cmru_mul_dt` | `4.57–13.15` / `3.56–12.87` | `18.12–25.89`\* / `15.93–47.88` |
| `nfsm_4_hard` | `5.11 / 7.15 / 18.24` | eval-only |
| `minmax_rnc` | `11.12 / 20.35 / 48.56` | `36.32 / 82.50 / 103.90`\* |
| `deltaproduct` | `11.03 / 24.10 / 91.55` | `43.09 / 99.00 / 233.46`\* |
| `gru` | `6.25 / 16.41 / 48.78` | `34.91 / 100.50 / 271.39`\* |

*\*5-run warmed median after an initial transient `1198.29 ms` OS/GC spike on `tpm_diag_soft L=768` (samples `[31.5, 33.2, 33.5, 35.0, 31.1] ms`). Original measurement preserved in raw JSON.*

At `L=768`, `tpm_no_transport` trains **`8.2×` faster than `gru`**, **`7.0×` faster than `deltaproduct`**, and **`3.1×` faster than `minmax_rnc`**.

---

## 3. Open Caveats & Authorized P2 GPU Plan (30–50 A100 Hours)

**Open caveats to resolve in P2:**
1. Learned transport (`tpm_full`, `tpm_full_ste`) never activated on `SWAP` tokens (`swap_non_id_frac = 0.00`).
2. Pilot `tpm_no_commit` still had routing enabled (`+31.3 pp` clock soft-hard gap), so the independent diagonal contribution of commitment & hysteresis must be isolated cleanly.
3. Discrete-endpoint commitment is not universally subdivision-consistent (unlike continuous evidence).
4. CPU speedups require independent GPU verification against optimized CUDA/Triton `GRU`, `DeltaProduct`, `Mamba`, and `Transformer` baselines.
5. Deeper priority audit needed against Schmitt-trigger / Preisach / two-timescale SSM literature (targeted search confirmed `BMRU arXiv:2601.09495`, `MinMax RNC`, and `DeltaProduct` are distinct; no exact 5-tuple dual-state equivalent found).

| Priority | Experiment |
|---|---|
| **P2-A** | Matched diagonal (`P_t = I`) ablations: without commitment, without continuous evidence, and without hysteresis ($\theta^- = \theta^+$) |
| **P2-B** | Compare exact 5-tuple scan vs equivalent two-pass affine-plus-hysteresis scan (GPU kernel speed & precision) |
| **P2-C** | 4–8 role transport, multiple queries, and unfinished evidence (closing the swap-parity flag shortcut) |
| **P2-D** | Real-world irregular time-series benchmarks |
| **P2-E** | Scale Dual-State Phase Memory to `100K`, `500K`, and `1M` parameters |
| **P2-F** | Optimized GPU comparisons vs `GRU`, `DeltaProduct`, `Mamba`, and `Transformers` |

Use [p19_gpu.sbatch](../scripts/p19_gpu.sbatch) as the Slurm launch template.
