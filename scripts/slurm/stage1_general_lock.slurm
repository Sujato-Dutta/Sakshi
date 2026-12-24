#!/usr/bin/env bash
#SBATCH --job-name=sakshi-final-lock
#SBATCH --partition=vm-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:08:00

set -euo pipefail
umask 077
root="${1:?campaign directory required}"
cd "$root"
sha256sum -c evaluator_inputs.sha256
exec /opt/apps/python/3.12.11/bin/python3.12 stage1_general_lock.py "$root" --out "$root/qualification_ready.json"
