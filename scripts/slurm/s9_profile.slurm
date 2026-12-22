#!/usr/bin/env bash
#SBATCH --job-name=sakshi-s9-profile
#SBATCH --partition=vm-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00

set -euo pipefail
root="${1:?Specify the remote S9 campaign directory}"
cd "$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
python="${S9_PYTHON:-/opt/apps/python/3.12.11/bin/python3.12}"
if [[ -n "${S9_PYTHON_MODULE:-}" ]]; then
    module load "$S9_PYTHON_MODULE"
fi
"$python" -c 'import sys; assert sys.version_info >= (3,10), sys.version'
node_dir=$(mktemp -d /tmp/sakshi-s9.profile.XXXXXX)
trap '[[ $node_dir == /tmp/sakshi-s9.profile.* ]] && rm -rf -- "$node_dir"' EXIT
export TMPDIR="$node_dir" PYTHONNOUSERSITE=1
export PYTHONPATH="$node_dir/deps:$root/Sakshi/src"
"$python" -m venv "$node_dir/bootstrap"
"$node_dir/bootstrap/bin/python" -m pip --disable-pip-version-check install --no-compile --target "$node_dir/deps" --index-url https://download.pytorch.org/whl/cpu torch
"$node_dir/bootstrap/bin/python" -m pip --disable-pip-version-check install --no-compile --target "$node_dir/deps" numpy==2.2.6 scipy==1.15.3
"$python" -c 'import numpy, scipy, torch; print(torch.__version__, numpy.__version__, scipy.__version__); assert torch.version.cuda is None'
"$python" Sakshi/scripts/sakshi_s9.py --seed 17001 --smoke --output "$root/profile" --cpu-seconds 1000
"$python" Sakshi/scripts/s9_results.py "$root/profile"
"$python" - "$root/profile/seed17001.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    row = json.load(f)
assert row["complete"] and row["smoke"]
estimate = 20*row["cpu_seconds"]
print(f"Smoke CPU {row['cpu_seconds']:.2f}s. Conservative seed envelope {estimate:.2f}s.")
if estimate >= 3420:
    raise SystemExit("Profile exceeded the development seed envelope.")
PY
tar -cf "$root/runtime.tar.tmp" -C "$node_dir" deps
mv -T -- "$root/runtime.tar.tmp" "$root/runtime.tar"
