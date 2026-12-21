#!/usr/bin/env bash
#SBATCH --job-name=ptd_p19_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out

# Compatibility entry point for CPU replay. Use p2_gpu.sbatch for CUDA.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Sakshi repository root}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python scripts/ptd_p19_suite.py --section all --workers 6 --output-dir "results/p19_reruns/${SLURM_JOB_ID}"
