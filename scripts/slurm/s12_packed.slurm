#!/usr/bin/env bash
#SBATCH --job-name=sakshi-s12
#SBATCH --partition=vm-small
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --time=00:38:00

set -euo pipefail
root="${1:?Campaign directory required}"
s9="${2:?S9 runtime directory required}"
s11="${3:?S11 archive directory required}"
cd "$root"
export CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
node_dir=$(mktemp -d /tmp/sakshi-s12.XXXXXX)
trap '[[ $node_dir == /tmp/sakshi-s12.* ]] && rm -rf -- "$node_dir"' EXIT
tar -xf "$s9/runtime.tar" -C "$node_dir"
export TMPDIR="$node_dir" PYTHONPATH="$node_dir/deps:$root/Sakshi/src"
python=/opt/apps/python/3.12.11/bin/python3.12
(
    cd "$s11"
    grep -E '  results/seed170(0[1-9]|1[0-2])(\.json|_checkpoints\.pt)$' result.sha256 > "$node_dir/s11.sha"
    test "$(wc -l < "$node_dir/s11.sha")" -eq 24
    sha256sum -c "$node_dir/s11.sha"
)
mkdir -p results logs
srun --nodes=1 --ntasks=12 --cpus-per-task=1 --cpu-bind=cores --kill-on-bad-exit=1 \
    --output="$root/logs/seed-%t.log" --error="$root/logs/seed-%t.err" bash -c '
    set -euo pipefail
    ulimit -t 2170
    seed=$((17001+SLURM_PROCID))
    exec "$1" Sakshi/scripts/sakshi_s12.py --seed "$seed" --archive "$2/results" --output results --cpu-limit 2130
' worker "$python" "$s11"
"$python" Sakshi/scripts/s12_results.py results
sha256sum results/seed?????.json results/seed?????_procedures.json results/verification.json results/report.md > result.sha256
tar -cf - results/seed?????.json results/seed?????_procedures.json results/verification.json results/report.md logs result.sha256 | gzip -1 > s12_results.tar.gz.tmp
mv -T s12_results.tar.gz.tmp s12_results.tar.gz
sha256sum s12_results.tar.gz > s12_results.tar.gz.sha256
