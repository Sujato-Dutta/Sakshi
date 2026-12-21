#!/usr/bin/env bash
#SBATCH --job-name=sakshi-p2a-seed42
#SBATCH --partition=vm-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
: "${SLURM_JOB_ID:?Run on a Slurm compute node}"
: "${SCRATCH:?TACC scratch directory is required}"
cd "${SLURM_SUBMIT_DIR:?Submit from the project snapshot}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module load python/3.12.11

python_bin="${SAKSHI_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
    environment="$SCRATCH/sakshi/envs/p2-torch28-cpu-$SLURM_JOB_ID"
    python3 -m venv "$environment"
    python_bin="$environment/bin/python"
    "$python_bin" -m pip install --disable-pip-version-check --no-cache-dir --no-compile torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
    "$python_bin" -m pip install --disable-pip-version-check --no-cache-dir --no-compile numpy==2.2.6 scipy==1.15.3
fi
"$python_bin" -c 'from importlib.metadata import version; assert tuple(map(version, ("torch", "numpy", "scipy"))) == ("2.8.0+cpu", "2.2.6", "1.15.3")'
"$python_bin" -m pip check

out="results/p2/seed42_$SLURM_JOB_ID"
mkdir -p "$out"
export SAKSHI_PYTHON="$python_bin" SAKSHI_P2_OUTPUT="$out"

models=(phase no_commit no_evidence no_hysteresis gru deltaproduct bmru_mul_dt)
tasks=(long_dwell_discrete unseen_clock_dwell combined_evidence role_binding overwrite_conflict)
for task in "${tasks[@]}"; do
    for model in "${models[@]}"; do
        printf '%s %s\n' "$task" "$model"
    done
done | xargs -P "$SLURM_CPUS_PER_TASK" -n 2 bash -c '
    set -euo pipefail
    task=$1
    model=$2
    "$SAKSHI_PYTHON" scripts/ptd_p2.py ablate --device cpu --seed 42 --task "$task" --model "$model" \
        --output "$SAKSHI_P2_OUTPUT/${task}_${model}.json"' p2-ablation
