# Experiment history

## Graph and agent foundations

- **Graph PTD.** Static coupling failed under role permutations. Dynamic coupling solved small relational graphs and degraded at scale. Hierarchical sparse routing reached 94.5% at 64 nodes and 62.5% at 1,024, with an ODE simulation cost.
- **Stage 8A-8B.** Graph and token mechanisms passed scoped tests. BabyAI, control and WikiText yielded no consistent advantage over matched baselines. WikiText scored 3.436 bits/byte for PTD and 3.141 for the continuous-clock control. On Memory Maze, monostable memory reduced object error by 21.2%.
- **Stage 8C and external probes.** Witness-constrained updates and rollback worked in controlled cases. Recursive superiority stayed open. Fixed covariance led CIFAR-100, full context led SmolLM2, and a fixed shortlist supplied the LongMemEval-S CPU gain (22.8% total time). Phase and fold blocking tied on complete-evidence retrieval.

## Block PTD to Dual-State PTD

- **P0-P1.5.** The first dwell result relied on width-four convolution. Removing that shortcut exposed the one-bit memory limitation. Adaptive Q4 reached 80.81% five-task pilot OOD versus 90.56% for GRU.
- **P1.6-P1.8.** Clock-aware Q4 scored 74.38% across 12 seeds versus 89.02% for GRU. Crossed runs linked instability to initialization. The sextic prototype trained more slowly and scored lower.
- **P1.9.** Diagonal dual state led fresh confirmation at 88.55% five-task OOD. Both earlier ablations retained routing, which confounds attribution. Straight-through routing narrowed the soft-to-hard gap, with zero nonidentity activation on SWAP. Parity remained near chance. [Confirmation](dual_state_phase_memory.md#p19-confirmation) · [Swap diagnostics](../results/raw/block_ptd_p19_swap_diag.json)

## P1.9 audit

The saved summary recomputes from the archived rows. P1.9 used Python's process-dependent task hash and saved no data fingerprints. P2 uses stable seeds and checks paired train and held hashes.

The MinMax proxy uses an affine recurrence with a min/max readout. P2 corrects the DeltaProduct key axis. The P1.9 DeltaProduct scores remain archived and the comparison is superseded. P2 also fixes odd-width routing, dwell placement, rumor labels and first-pass suffix masking.

The corrected proxy matches the gradient update for $\tfrac12\|H^\top k-v\|^2$ in DeltaProduct §3.1 and reads $H^\top q$. A separate autograd fixture tests three ordered inner steps, padding, zero elapsed time and the clock cap, and rejects transposed writes. The benchmark uses the local clock-scaled gate, bounded value projection and wrapper. [Published equations](https://arxiv.org/html/2502.10297v7) · [Tests](../tests/test_p2.py)

The CPU archive contains a 1,198.29 ms diagonal training outlier at length 768. The 8.2× claim depends on a follow-up without a raw timing ledger. [Archived profile](../results/raw/block_ptd_p19_profile.json)
