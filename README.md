# Sakshi — Dual-State Phase Memory (PTD)

Clean, self-contained repository for **Dual-State Phase Memory**: a parallelizable neural recurrence combining exact continuous-time evidence accumulation (`e_t ∈ [-1, 1]`), discrete hysteretic commitment (`m_t ∈ {-1, +1}`), and a constant-size associative 5-tuple segment summary with zero ODE substeps.

- **Current flagship:** `tpm_no_transport` (`P_t = I`, diagonal `O(L d)` scan) — **#1** on fresh `n=12` confirmation (**`88.55%`** 5-task / **`83.51%`** 6-task macro-OOD, **`0/60`** non-swap collapses, **`77.3%`** at `combined ×32`, **`8.2×`** faster training than `GRU` at `L=768` CPU).
- **Documentation (2 docs):**
  1. [docs/dual_state_phase_memory.md](docs/dual_state_phase_memory.md) — working architecture, exact semigroup math, subdivision caveat, verified P1.9 results, profiling, and P2 GPU plan (`P2-A`–`P2-F`).
  2. [docs/experiments_history.md](docs/experiments_history.md) — concise summary of all tried, failed, and superseded experiments (legacy outside folders, Stage 8A–8C/9, P0–P1.8, and open P1.9 negatives).

## Layout

```text
Sakshi/
├── docs/
│   ├── dual_state_phase_memory.md
│   └── experiments_history.md
├── src/sakshi/block_ptd/
│   ├── transport_phase.py   # Dual-State Phase Memory + optional routing + 5-tuple semigroup
│   ├── layer.py             # Shared RMSNorm, causal depthwise conv, GatedFFN, diagonal scan
│   ├── baselines.py         # Finite-state Markov / Q-hard scan helpers
│   ├── p15_baselines.py     # MatchedWrapperLM, GRU, BMRU, CMRU, NFSM-4, RoPE attention
│   ├── p19_baselines.py     # MinMaxRNC- and DeltaProduct-inspired layers
│   └── tasks.py             # 6 symbolic tasks + parity + exact suffix eval + Holm paired stats
├── scripts/
│   ├── ptd_p19_suite.py     # Probe, ablations, benchmarks, swap diagnostic, confirm, profile, stats
│   └── p19_gpu.sbatch       # A100 Slurm launch template (P2)
├── tests/
│   └── test_transport_phase.py  # 524,288-check semigroup, FP64 scan, subdivision, causality tests
└── results/raw/
    └── block_ptd_p19_*.json # P1.9 pilot, swap_diag, fresh n=12 confirm, profile, summary
```

## Setup & Commands

Using the local virtual environment (`Sakshi/.venv`, Python 3.12, `torch 2.16.0+cpu`, `numpy`, `scipy`, `pytest`):

```powershell
# Run exact semigroup & layer verification tests (4/4 passing)
.venv\Scripts\python.exe -m pytest -v tests\test_transport_phase.py

# Recompute P1.9 summary & Holm-adjusted paired statistics from archived raw JSONs
.venv\Scripts\python.exe scripts\ptd_p19_suite.py --section stats

# Run individual P1.9 sections (single-threaded workers for 4-core CPU)
.venv\Scripts\python.exe scripts\ptd_p19_suite.py --section probe
.venv\Scripts\python.exe scripts\ptd_p19_suite.py --section ablate --workers 3
.venv\Scripts\python.exe scripts\ptd_p19_suite.py --section bench --workers 3
.venv\Scripts\python.exe scripts\ptd_p19_suite.py --section confirm --workers 3
.venv\Scripts\python.exe scripts\ptd_p19_suite.py --section profile
```

## Provenance Note

Local baseline layers (`BMRU`, `CMRU`, `NFSM-4`, `MinMaxRNC`, `DeltaProduct`) are clean, self-contained re-implementations capturing the core scan mechanisms (not official third-party checkpoints). Historical pre-cleanup commits of the `Sakshi` repository remain locally recoverable in `Sakshi/.git`.
