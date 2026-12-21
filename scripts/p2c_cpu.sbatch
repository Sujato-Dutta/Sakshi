#!/usr/bin/env bash
#SBATCH --job-name=sakshi-p2c-revision
#SBATCH --partition=vm-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --time=00:35:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project snapshot}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module load python/3.12.11
export SAKSHI_PYTHON="${SAKSHI_PYTHON:-$SCRATCH/sakshi/envs/p2-torch28-cpu-3698110/bin/python}"
"$SAKSHI_PYTHON" -c 'from importlib.metadata import version; assert tuple(map(version, ("torch", "numpy", "scipy"))) == ("2.8.0+cpu", "2.2.6", "1.15.3")'

out="results/p2c/pilot_$SLURM_JOB_ID"
mkdir -p "$out/rows" "$out/checkpoints"
export SAKSHI_P2C_OUTPUT="$out"
"$SAKSHI_PYTHON" scripts/ptd_p2c.py audit --output "$out/audit.json"
seeds=(601 602 603)
arms=(evidence threshold hysteresis adaptive deltaproduct)
if [[ "${SAKSHI_P2C_FOLLOWUP:-0}" == 1 ]]; then
    seeds=(621 622 623)
    arms+=(hysteresis_st adaptive_st)
fi
for seed in "${seeds[@]}"; do
    for arm in "${arms[@]}"; do
        printf '%s %s\n' "$seed" "$arm"
    done
done | xargs -P "$SLURM_CPUS_PER_TASK" -n 2 bash -c '
    set -euo pipefail
    seed=$1 arm=$2
    extra=()
    if [[ "${SAKSHI_P2C_FOLLOWUP:-0}" == 1 ]]; then extra+=(--followup); fi
    "$SAKSHI_PYTHON" scripts/ptd_p2c.py train --seed "$seed" --model "$arm" \
        "${extra[@]}" \
        --output "$SAKSHI_P2C_OUTPUT/rows/${seed}_${arm}.json" \
        --checkpoint "$SAKSHI_P2C_OUTPUT/checkpoints/${seed}_${arm}.pt"' p2c
extra=()
if [[ "${SAKSHI_P2C_FOLLOWUP:-0}" == 1 ]]; then extra+=(--followup); fi
"$SAKSHI_PYTHON" scripts/ptd_p2c.py summarize "${extra[@]}" --rows "$out/rows" --output "$out/summary.json"
tar -czf "$out.tar.gz" -C "$out" audit.json summary.json rows checkpoints
sha256sum "$out.tar.gz"
