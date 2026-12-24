#!/usr/bin/env bash
#SBATCH --job-name=sakshi-final-score
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:16:00

set -euo pipefail
umask 077
root="${1:?campaign directory required}"
runtime="${2:?CPU runtime required}"
gpu_python="${3:?CUDA Python required}"
z3_wheel="${4:?CPU evaluator wheel required}"
seed=$((24101 + ${SLURM_ARRAY_TASK_ID:?one array task per seed}))
(( seed >= 24101 && seed <= 24108 ))
output="$root/qualification/seed-$seed"
mkdir -p "$output"
cd "$root"
test -s qualification_ready.json
sha256sum -c evaluator_inputs.sha256
module load python3/3.9.7
cpu_python=/opt/apps/python/3.12.11/bin/python3.12
work=$(mktemp -d /tmp/sakshi-final-score.XXXXXX)
trap '[[ $work == /tmp/sakshi-final-score.* ]] && rm -rf -- "$work"' EXIT
mkdir -p "$work/deps_benchmark"
tar -xf "$runtime" -C "$work"
tar -xzf input.tar.gz -C "$work"
tar -xzf training.tar.gz -C "$work"
tar -xzf evaluation.tar.gz -C "$work" --wildcards 'Sakshi/scripts/stage1_general_*.py' "data/ada_$seed.jsonl" "data/clrs_$seed.npz" \
    "data/clutrr_$seed.json" data/minigrid_manifest.json
test "$(sha256sum "$z3_wheel" | cut -d ' ' -f1)" = 7e103a6f203f505b8b8b8e5c931cc407c95b61556512d4921c1ddc0b3f41b08e
"$cpu_python" -m zipfile -e "$z3_wheel" "$work/deps_benchmark"
for wheel in "$work"/wheels/*.whl; do
    "$cpu_python" -m zipfile -e "$wheel" "$work/deps_benchmark"
done
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export SAKSHI_BROKER_PYTHONPATH="$work/deps_benchmark:$work/deps:$work/Sakshi/src"
export PYTHONPATH="$work/Sakshi/src"
export SAKSHI_PROFILE_DEADLINE=$(( ${SLURM_JOB_END_TIME:?} - 20 ))
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader > "$output/devices.csv"
[[ $(wc -l < "$output/devices.csv") -eq 3 && $(grep -c A100 "$output/devices.csv") -eq 3 ]]
cd "$work"
arms=(full no_revision observation_only transformer looped gru)
evaluate_device() {
    local lane=$1 begin=$2 arm
    arm=${arms[$((lane + begin))]}
    CUDA_VISIBLE_DEVICES="$lane" "$gpu_python" Sakshi/scripts/stage1_general_eval.py \
        --arm "$arm" --seed "$seed" --cpu-python "$cpu_python" --data data --upstream upstream \
        --ready "$root/qualification_ready.json" --checkpoints "$root/seed-$seed/$arm" \
        --out "$output/$arm" > "$output/$arm.log" 2>&1
}

for begin in 0 3; do
    pids=()
    for lane in 0 1 2; do
        evaluate_device "$lane" "$begin" &
        pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do
        wait "$pid" || status=1
    done
    (( status == 0 )) || exit 1
done
cd "$output"
sha256sum */*.json */*.pt > qualification.sha256
