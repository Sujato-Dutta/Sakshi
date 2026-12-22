#!/usr/bin/env bash
#SBATCH --job-name=sakshi-s9
#SBATCH --partition=vm-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:57:00

set -euo pipefail
root="${1:?Specify the remote S9 campaign directory}"
seed=$((17001 + SLURM_ARRAY_TASK_ID))
cd "$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
python="${S9_PYTHON:-/opt/apps/python/3.12.11/bin/python3.12}"
node_dir=$(mktemp -d /tmp/sakshi-s9.seed.XXXXXX)
trap '[[ $node_dir == /tmp/sakshi-s9.seed.* ]] && rm -rf -- "$node_dir"' EXIT
tar -xf "$root/runtime.tar" -C "$node_dir"
export TMPDIR="$node_dir" PYTHONNOUSERSITE=1
export PYTHONPATH="$node_dir/deps:$root/Sakshi/src"
"$python" Sakshi/scripts/sakshi_s9.py --seed "$seed" --output "$root/development" --cpu-seconds 3380
