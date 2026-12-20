#!/usr/bin/env bash
#SBATCH --job-name=ptd_p19_tpm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/ptd_p19_%j.out

# Template for optional future A100 exploration (20-40 A100-hr ceiling).
# Note: All primary P1.9 runs were executed locally on CPU (no DGX/A100 access).
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python scripts/ptd_p19_suite.py --section all --workers 6
