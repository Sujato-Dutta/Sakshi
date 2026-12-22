#!/usr/bin/env bash
#SBATCH --job-name=sakshi-s10
#SBATCH --partition=vm-small
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --time=00:39:00

set -euo pipefail
root="${1:?Campaign directory required}"
previous="${2:?Completed S9 directory required}"
cd "$root"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
node_dir=$(mktemp -d /tmp/sakshi-s10.XXXXXX)
trap '[[ $node_dir == /tmp/sakshi-s10.* ]] && rm -rf -- "$node_dir"' EXIT
tar -xf "$previous/runtime.tar" -C "$node_dir"
# Check the 12 exact source checkpoints against the completed S9 checksum manifest.
(
  cd "$previous"
  grep -E '  development/seed170(0[1-9]|1[0-2])_optimizers\.pt$' tacc_sha256.txt > "$node_dir/s9.sha"
  test "$(wc -l < "$node_dir/s9.sha")" -eq 12
  sha256sum -c "$node_dir/s9.sha"
)
export TMPDIR="$node_dir"
export PYTHONPATH="$node_dir/deps:$root/Sakshi/src"
python=/opt/apps/python/3.12.11/bin/python3.12
"$python" -c 'import numpy,scipy,torch; assert torch.version.cuda is None; print(torch.__version__,numpy.__version__,scipy.__version__)'
mkdir -p results logs
srun --nodes=1 --ntasks=12 --cpus-per-task=1 --cpu-bind=cores --kill-on-bad-exit=1 \
  --output="$root/logs/seed-%t.log" --error="$root/logs/seed-%t.err" bash -c '
    set -euo pipefail
    ulimit -t 2150
    seed=$((17001+SLURM_PROCID))
    exec "$1" Sakshi/scripts/sakshi_s10.py --seed "$seed" --s9 "$2/development" --output results --cpu-seconds 2100
  ' worker "$python" "$previous"
"$python" Sakshi/scripts/s10_results.py results
sha256sum results/seed?????.json results/seed?????_checkpoints.pt results/seed?????_gradients.npz results/verification.json > result.sha256
tar -cf - results/seed?????.json results/seed?????_checkpoints.pt results/seed?????_gradients.npz results/verification.json logs result.sha256 | gzip -1 > s10_results.tar.gz.tmp
mv -T s10_results.tar.gz.tmp s10_results.tar.gz
sha256sum s10_results.tar.gz > s10_results.tar.gz.sha256
