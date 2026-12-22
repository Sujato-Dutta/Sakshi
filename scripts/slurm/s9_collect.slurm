#!/usr/bin/env bash
#SBATCH --job-name=sakshi-s9-collect
#SBATCH --partition=vm-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:05:00

set -euo pipefail
root="${1:?Specify the S9 campaign directory}"
cd "$root"
python="/opt/apps/python/3.12.11/bin/python3.12"
node_dir=$(mktemp -d /tmp/sakshi-s9.collect.XXXXXX)
trap '[[ $node_dir == /tmp/sakshi-s9.collect.* ]] && rm -rf -- "$node_dir"' EXIT
tar -xf runtime.tar -C "$node_dir"
export TMPDIR="$node_dir" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$node_dir/deps:$root/Sakshi/src"
"$python" Sakshi/scripts/s9_results.py development
"$python" -c 'import json; assert len(json.load(open("development/verification.json"))["complete_50_generation_seeds"]) == 12'
sha256sum development/seed?????.json development/seed?????_optimizers.pt > tacc_sha256.txt
tar -cf - development/seed?????.json development/seed?????_optimizers.pt development/verification.json logs/seed-*.log tacc_sha256.txt | gzip -1 > development.tar.gz.tmp
mv -T -- development.tar.gz.tmp development.tar.gz
sha256sum development.tar.gz > development.tar.gz.sha256
