#!/usr/bin/env bash
#SBATCH --job-name=sakshi-p2e-support
#SBATCH --partition=vm-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --time=00:25:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project snapshot}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module load python/3.12.11
export SAKSHI_PYTHON="${SAKSHI_PYTHON:-$SCRATCH/sakshi/envs/p2-torch28-cpu-3698110/bin/python}"
"$SAKSHI_PYTHON" -c 'from importlib.metadata import version; assert tuple(map(version, ("torch", "numpy", "scipy"))) == ("2.8.0+cpu", "2.2.6", "1.15.3")'
export P2E_SUPPORT_OUT="results/p2e/support_$SLURM_JOB_ID"
mkdir -p "$P2E_SUPPORT_OUT/rows"
for seed in 901 902 903; do
    for arm in collective monostable retention recurrent_gnn deltaproduct looped_transformer; do
        printf '%s %s\n' "$seed" "$arm"
    done
done | xargs -P "$SLURM_CPUS_PER_TASK" -n 2 bash -c '
    set -euo pipefail
    "$SAKSHI_PYTHON" scripts/ptd_support.py train --seed "$1" --arm "$2" \
        --output "$P2E_SUPPORT_OUT/rows/${1}_${2}.json"' p2e-support
"$SAKSHI_PYTHON" scripts/ptd_support.py summarize --rows "$P2E_SUPPORT_OUT/rows" --output "$P2E_SUPPORT_OUT/summary.json"
tar -czf "$P2E_SUPPORT_OUT.tar.gz" -C "$P2E_SUPPORT_OUT" summary.json rows
sha256sum "$P2E_SUPPORT_OUT.tar.gz"
