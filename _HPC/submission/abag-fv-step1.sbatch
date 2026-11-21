#!/bin/bash
#SBATCH --job-name=abag-fv-structures
#SBATCH --partition=amd96
#SBATCH --cpus-per-task=24
#SBATCH --mem-per-cpu=2G
#SBATCH --time=02:00:00
set -euo pipefail
repo="${FV_REPO:-/home/coulson/oc/lina4225/jax-Ka-fv}"
runtime="${FV_RUNTIME:-/home/coulson/oc/lina4225/_runtime/jax-Ka/pkabench}"
v5="${FV_V5:-/home/coulson/oc/lina4225/_runtime/abdata-v5}"
output="${1:?new empty whole-Fv output directory}"
python="${FV_PYTHON:-/home/coulson/oc/lina4225/_runtime/jax-Ka/anm-pilot-v1/env/bin/python}"
anarci="${FV_ANARCI_PYTHON:-/home/coulson/oc/lina4225/_runtime/envs/anarci-v1/bin/python}"
if [[ -e "$output" ]];then echo 'Output exists; step 1 requires a new directory' >&2;exit 1;fi
mkdir -p "$output/build" "$output/entries"
export PYTHONPATH="$output/build/deps:$repo/src:$repo/benchmarks" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
"$python" -m pip install --no-cache-dir --no-deps --target "$output/build/deps" gemmi==0.7.4
for phase in audit pinder fetch;do
 "$python" "$repo/benchmarks/masif_partner_units.py" "$phase" --runtime "$runtime" --v5 "$v5" --output "$output" --workers 12
done
export PATH="$(dirname "$anarci"):$PATH"
"$anarci" "$repo/benchmarks/masif_partner_units.py" number --runtime "$runtime" --v5 "$v5" --output "$output" --workers 12
for phase in rcsb finalize verify;do
 "$python" "$repo/benchmarks/masif_partner_units.py" "$phase" --runtime "$runtime" --v5 "$v5" --output "$output" --workers 12
done
# Stop here: no teacher labels, graph-mask changes, pool-v6, PeSTo or training.
