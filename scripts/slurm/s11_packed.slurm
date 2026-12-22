#!/usr/bin/env bash
#SBATCH --job-name=sakshi-s11
#SBATCH --partition=vm-small
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --time=00:29:00

set -euo pipefail
root="${1:?Campaign directory required}"
s9="${2:?S9 archive directory required}"
s10="${3:?S10 archive directory required}"
cd "$root"
export CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
node_dir=$(mktemp -d /tmp/sakshi-s11.XXXXXX)
trap '[[ $node_dir == /tmp/sakshi-s11.* ]] && rm -rf -- "$node_dir"' EXIT
tar -xf "$s9/runtime.tar" -C "$node_dir"
export TMPDIR="$node_dir" PYTHONPATH="$node_dir/deps:$root/Sakshi/src"
python=/opt/apps/python/3.12.11/bin/python3.12
(
    cd "$s9"
    grep -E '  development/seed170(0[1-9]|1[0-2])_optimizers\.pt$' tacc_sha256.txt > "$node_dir/s9.sha"
    test "$(wc -l < "$node_dir/s9.sha")" -eq 12
    sha256sum -c "$node_dir/s9.sha"
)
(
    cd "$s10"
    grep -E '  results/seed170(0[1-9]|1[0-2])_(gradients\.npz|checkpoints\.pt)$' result.sha256 > "$node_dir/s10.sha"
    test "$(wc -l < "$node_dir/s10.sha")" -eq 24
    sha256sum -c "$node_dir/s10.sha"
)
mkdir -p results logs
"$python" Sakshi/scripts/s11_crossfit.py "$s10/results" "$node_dir/fits"
srun --nodes=1 --ntasks=12 --cpus-per-task=1 --cpu-bind=cores --kill-on-bad-exit=1 \
    --output="$root/logs/seed-%t.log" --error="$root/logs/seed-%t.err" bash -c '
    set -euo pipefail
    ulimit -t 1650
    seed=$((17001+SLURM_PROCID))
    exec "$1" Sakshi/scripts/sakshi_s11.py --seed "$seed" --s9 "$2/development" --s10 "$3/results" --fit "$4/fits" --output results --cpu-seconds 1610
' worker "$python" "$s9" "$s10" "$node_dir"
"$python" Sakshi/scripts/s11_results.py results
sha256sum results/seed?????.json results/seed?????_checkpoints.pt results/verification.json results/report.md > result.sha256
tar -cf - results/seed?????.json results/seed?????_checkpoints.pt results/verification.json results/report.md logs result.sha256 | gzip -1 > s11_results.tar.gz.tmp
mv -T s11_results.tar.gz.tmp s11_results.tar.gz
sha256sum s11_results.tar.gz > s11_results.tar.gz.sha256
