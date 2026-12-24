#!/usr/bin/env bash
#SBATCH --job-name=sakshi-neural-profile
#SBATCH --partition=gpu-a100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:24:00

set -euo pipefail
umask 077
root="${1:?profile directory required}"
runtime="${2:?existing CPU runtime required}"
gpu_python="${3:?existing CUDA Python required}"
z3_wheel="${4:?verified S12 CPU evaluator wheel required}"
retry_arm="${5:-}"
cd "$root"
module load python3/3.9.7
cpu_python=/opt/apps/python/3.12.11/bin/python3.12
work=$(mktemp -d /tmp/sakshi-neural-profile.XXXXXX)
trap '[[ $work == /tmp/sakshi-neural-profile.* ]] && rm -rf -- "$work"' EXIT
mkdir -p "$root/results" "$work/deps_benchmark"
sha256sum -c inputs.sha256
tar -xf "$runtime" -C "$work"
tar -xzf input.tar.gz -C "$work"
if [[ -n $retry_arm ]]; then
    cp stage1_general_profile.py "$work/Sakshi/scripts/stage1_general_profile.py"
fi
test "$(sha256sum "$z3_wheel" | cut -d ' ' -f1)" = 7e103a6f203f505b8b8b8e5c931cc407c95b61556512d4921c1ddc0b3f41b08e
"$cpu_python" -m zipfile -e "$z3_wheel" "$work/deps_benchmark"
for wheel in "$work"/wheels/*.whl; do
    "$cpu_python" -m zipfile -e "$wheel" "$work/deps_benchmark"
done
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export SAKSHI_BROKER_PYTHONPATH="$work/deps_benchmark:$work/deps:$work/Sakshi/src"
export PYTHONPATH="$work/Sakshi/src"
export SAKSHI_PROFILE_DEADLINE=$(( $(date +%s) + 1190 ))
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | tee "$root/results/devices.csv"
device_count=$(wc -l < "$root/results/devices.csv")
[[ $device_count -ge 1 && $device_count -le 3 ]]
[[ $(grep -c 'A100' "$root/results/devices.csv") -eq $device_count ]]
cd "$work"
arms=(full observation_only no_revision transformer looped gru)
if [[ -n $retry_arm ]]; then
    arms=("$retry_arm")
fi
profile_group() {
    local index=$1
    for ((arm=index; arm<${#arms[@]}; arm+=device_count)); do
        model=${arms[$arm]}
        CUDA_VISIBLE_DEVICES="$index" "$gpu_python" Sakshi/scripts/stage1_general_profile.py \
            --arm "$model" --device cuda --cpu-python "$cpu_python" --data data \
            --upstream upstream --ada-source data/ada_profile_train.jsonl --out "$root/results/$model.json"
    done
}
pids=()
for ((index=0; index<device_count; index++)); do
    profile_group "$index" > "$root/results/device-$index.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
cd "$root"
sha256sum results/* > results.sha256
tar -czf profile_results.tar.gz.tmp results results.sha256
mv -T profile_results.tar.gz.tmp profile_results.tar.gz
sha256sum profile_results.tar.gz > profile_results.tar.gz.sha256
exit "$status"
