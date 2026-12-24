#!/usr/bin/env bash
#SBATCH --job-name=sakshi-stage1
#SBATCH --partition=vm-small
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --time=00:28:00

set -euo pipefail
root="${1:?stage directory required}"
runtime="${2:?CPU runtime tar required}"
cd "$root"
export CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
node_dir=$(mktemp -d /tmp/sakshi-stage1.XXXXXX)
trap '[[ $node_dir == /tmp/sakshi-stage1.* ]] && rm -rf -- "$node_dir"' EXIT
mkdir -p "$node_dir" logs
tar -xf "$runtime" -C "$node_dir"
export TMPDIR="$node_dir"
export PYTHONPATH="$node_dir/deps:$node_dir/z3:$node_dir/Sakshi/src"
python=/opt/apps/python/3.12.11/bin/python3.12
"$python" -m zipfile -e "$root/z3_cpu.whl" "$node_dir/z3"
tar -xzf "$root/input.tar.gz" -C "$node_dir"
cd "$node_dir"
export STAGE1_PYTHON="$python" STAGE1_OUTPUT="$root/results"
"$python" -c 'import numpy, scipy, torch, z3; assert not torch.cuda.is_available(); print(numpy.__version__, scipy.__version__, torch.__version__, z3.get_version_string())'
"$python" Sakshi/scripts/sakshi_stage1.py split --train train.jsonl --upstream upstream --out "$root/results"
for phase in develop freeze qualify summarize; do
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$phase" | tee -a "$root/phase.log"
    case "$phase" in
        develop|qualify)
            srun --nodes=1 --ntasks=12 --cpus-per-task=1 --cpu-bind=cores --kill-on-bad-exit=1 \
                --output="$root/logs/$phase-%t.out" --error="$root/logs/$phase-%t.err" \
                bash -c 'exec "$STAGE1_PYTHON" Sakshi/scripts/sakshi_stage1.py "$1" --train train.jsonl --upstream upstream --out "$STAGE1_OUTPUT" --seed "$((21601 + SLURM_PROCID))"' worker "$phase"
            ;;
        *)
            "$python" Sakshi/scripts/sakshi_stage1.py "$phase" --train train.jsonl --upstream upstream --out "$root/results"
            ;;
    esac
done
cd "$root"
sha256sum results/split.json results/freeze.json results/summary.json results/develop/*.json results/qualify/*.json > result.sha256
tar -cf - results logs phase.log result.sha256 | gzip -1 > stage1_results.tar.gz.tmp
mv -T stage1_results.tar.gz.tmp stage1_results.tar.gz
sha256sum stage1_results.tar.gz > stage1_results.tar.gz.sha256
