#!/usr/bin/env bash
#SBATCH --job-name=sakshi-p3-routing
#SBATCH --partition=vm-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --time=00:15:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project snapshot}"
: "${SAKSHI_P3_GATE_ROW:?Pass seed-1001 from the ring confirmation snapshot}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module load python/3.12.11
export SAKSHI_PYTHON="${SAKSHI_PYTHON:-$SCRATCH/sakshi/envs/p2-torch28-cpu-3698110/bin/python}"
export P3_ROUTE_OUT="results/p3/routing_$SLURM_JOB_ID"
mkdir -p "$P3_ROUTE_OUT"
printf '%s\n' 1051 1052 1053 | xargs -P "$SLURM_CPUS_PER_TASK" -n 1 bash -c '
    set -euo pipefail
    "$SAKSHI_PYTHON" scripts/ptd_p3_routing.py --seed "$1" --gate-row "$SAKSHI_P3_GATE_ROW" \
        --output "$P3_ROUTE_OUT/seed_$1.json"' p3-routing
tar -czf "$P3_ROUTE_OUT.tar.gz" -C "$P3_ROUTE_OUT" .
sha256sum "$P3_ROUTE_OUT.tar.gz"
