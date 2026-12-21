#!/usr/bin/env bash
#SBATCH --job-name=sakshi-p2e1-chains
#SBATCH --partition=vm-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --time=00:35:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project snapshot}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module load python/3.12.11
export SAKSHI_PYTHON="${SAKSHI_PYTHON:-$SCRATCH/sakshi/envs/p2-torch28-cpu-3698110/bin/python}"
"$SAKSHI_PYTHON" -c 'from importlib.metadata import version; assert tuple(map(version, ("torch", "numpy", "scipy"))) == ("2.8.0+cpu", "2.2.6", "1.15.3")'

out="results/p2e/cpu_$SLURM_JOB_ID"
if [[ -n "${SAKSHI_P2E_HORIZON_CHECKPOINTS:-}" ]]; then
    extra=()
    if [[ "${SAKSHI_P2E_EQUILIBRATE:-0}" == 1 ]]; then extra+=(--equilibrate); fi
    "$SAKSHI_PYTHON" scripts/ptd_p2e.py horizon --seeds {821..828} --eval-size 32 \
        --checkpoints "$SAKSHI_P2E_HORIZON_CHECKPOINTS" --output "$out/horizon.json" "${extra[@]}"
    exit 0
fi
mkdir -p "$out/rows" "$out/checkpoints"
export SAKSHI_P2E_OUTPUT="$out"
cases=(801 802 803)
if [[ "${SAKSHI_P2E_CONFIRM:-0}" == 1 ]]; then cases=({821..828}); fi
"$SAKSHI_PYTHON" scripts/ptd_p2e.py audit --output "$out/audit.json"
for seed in "${cases[@]}"; do
    for arm in collective monostable retention recurrent_gnn deltaproduct looped_transformer; do
        printf '%s %s\n' "$seed" "$arm"
    done
done | xargs -P "$SLURM_CPUS_PER_TASK" -n 2 bash -c '
    set -euo pipefail
    seed=$1 arm=$2
    "$SAKSHI_PYTHON" scripts/ptd_p2e.py train --seed "$seed" --arm "$arm" \
        --output "$SAKSHI_P2E_OUTPUT/rows/${seed}_${arm}.json" \
        --checkpoint "$SAKSHI_P2E_OUTPUT/checkpoints/${seed}_${arm}.pt"' p2e1
"$SAKSHI_PYTHON" scripts/ptd_p2e.py summarize --seeds "${cases[@]}" --rows "$out/rows" --output "$out/summary.json"
"$SAKSHI_PYTHON" scripts/ptd_p2e.py profile --seed "${cases[0]}" --checkpoints "$out/checkpoints" --output "$out/profile.json"
tar -czf "$out.tar.gz" -C "$out" audit.json summary.json profile.json rows checkpoints
sha256sum "$out.tar.gz"
