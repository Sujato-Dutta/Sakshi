#!/usr/bin/env bash
#SBATCH --job-name=sakshi-p2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

# On LoneStar6, select the GPU hardware through the approved partition flag.
set -euo pipefail
: "${SLURM_JOB_ID:?Run this script as a Slurm batch job}"
cd "${SLURM_SUBMIT_DIR:?Submit from the Sakshi repository root}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin="${SAKSHI_PYTHON:-python}"
output="results/p2/${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.json"
exec "$python_bin" scripts/ptd_p2.py "$@" --device cuda --output "$output"
