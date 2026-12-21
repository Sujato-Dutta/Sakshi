#!/usr/bin/env bash
#SBATCH --job-name=sakshi-p3-nullspace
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
export P3_OUT="results/p3/cpu_$SLURM_JOB_ID"
mkdir -p "$P3_OUT/rows"
seeds=(971 972 973)
if [[ "${SAKSHI_P3_CONFIRM:-0}" == 1 ]]; then seeds=({1001..1012}); fi
"$SAKSHI_PYTHON" scripts/ptd_p3.py audit --output "$P3_OUT/audit.json"
for seed in "${seeds[@]}"; do
    for arm in equilibrium continuous null_phase recurrent_gnn; do
        printf '%s %s %s\n' "$seed" ring "$arm"
    done
    for arm in equilibrium recurrent_gnn; do
        printf '%s %s %s\n' "$seed" dag "$arm"
    done
done | xargs -P "$SLURM_CPUS_PER_TASK" -n 3 bash -c '
    set -euo pipefail
    "$SAKSHI_PYTHON" scripts/ptd_p3.py fit --seed "$1" --task "$2" --arm "$3" \
        --output "$P3_OUT/rows/${1}_${2}_${3}.json"' p3
"$SAKSHI_PYTHON" scripts/ptd_p3.py summarize --rows "$P3_OUT/rows" --output "$P3_OUT/summary.json"
"$SAKSHI_PYTHON" scripts/ptd_p3.py profile --rows "$P3_OUT/rows" --seed "${seeds[0]}" --output "$P3_OUT/profile.json"
tar -czf "$P3_OUT.tar.gz" -C "$P3_OUT" audit.json summary.json profile.json rows
sha256sum "$P3_OUT.tar.gz"
