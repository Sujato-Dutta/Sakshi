#!/usr/bin/env bash
#SBATCH --job-name=sakshi-p2b-paired
#SBATCH --partition=vm-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project snapshot}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module load python/3.12.11
export SAKSHI_PYTHON="${SAKSHI_PYTHON:-$SCRATCH/sakshi/envs/p2-torch28-cpu-3698110/bin/python}"
"$SAKSHI_PYTHON" -c 'from importlib.metadata import version; assert tuple(map(version, ("torch", "numpy", "scipy"))) == ("2.8.0+cpu", "2.2.6", "1.15.3")'

out="results/p2/paired_$SLURM_JOB_ID"
mkdir -p "$out/rows" "$out/diagnostics"
export SAKSHI_P2_OUTPUT="$out"
models=(phase no_commit no_evidence no_hysteresis gru deltaproduct bmru_mul_dt)
tasks=(long_dwell_discrete unseen_clock_dwell combined_evidence role_binding overwrite_conflict)
for seed in {301..320}; do
    for task in "${tasks[@]}"; do
        for model in "${models[@]}"; do
            printf '%s %s %s\n' "$seed" "$task" "$model"
        done
    done
done | xargs -P "$SLURM_CPUS_PER_TASK" -n 3 bash -c '
    set -euo pipefail
    seed=$1 task=$2 model=$3
    "$SAKSHI_PYTHON" scripts/ptd_p2.py ablate --extended --seed "$seed" --task "$task" --model "$model" \
        --output "$SAKSHI_P2_OUTPUT/rows/${seed}_${task}_${model}.json"' p2-paired

"$SAKSHI_PYTHON" scripts/ptd_p2.py aggregate --data-dir "$out/rows" --output "$out/summary.json"
"$SAKSHI_PYTHON" -c 'import json,sys; m=json.load(open(sys.argv[1]))["metrics"]; assert m["seeds"] == list(range(301,321)) and m["rows"] == 700' "$out/summary.json"
for length in 128 768 4096; do
    "$SAKSHI_PYTHON" scripts/ptd_p2.py scan --length "$length" --batch 4 --width 32 --warmup 5 --repeats 12 \
        --output "$out/diagnostics/scan_$length.json"
done
for length in 128 768; do
    for model in "${models[@]}"; do
        "$SAKSHI_PYTHON" scripts/ptd_p2.py cpu_profile --model "$model" --length "$length" --batch 4 \
            --warmup 5 --repeats 12 --output "$out/diagnostics/profile_${length}_${model}.json"
    done
done
tar -czf "$out.tar.gz" -C "$out" .
sha256sum "$out.tar.gz"
