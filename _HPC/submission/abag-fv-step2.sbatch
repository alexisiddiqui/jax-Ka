#!/bin/bash
#SBATCH --job-name=abag-fv-labels
#SBATCH --partition=amd96
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=2G
#SBATCH --time=03:00:00
set -euo pipefail
repo="${FV_REPO:-/home/coulson/oc/lina4225/jax-Ka-fv}"
runtime="${FV_RUNTIME:-/home/coulson/oc/lina4225/_runtime/jax-Ka/pkabench}"
structures="${FV_STRUCTURES:-$runtime/pretraining/pinder-pkai-fv-v1}"
output="${FV_LABELS:-$structures/labels-v3}"
export PYTHONPATH="$repo/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
python="$runtime/envs/solver/bin/python"
action="${1:?register, pilot, work, summarize-pilot, summarize or verify}"
case "$action" in
 register) "$python" -m pkabench.fv_labels register --runtime "$runtime" --structures "$structures" --output "$output" --shards "${FV_LABEL_SHARDS:-16}" ;;
 pilot) "$python" -m pkabench.fv_labels work --output "$output" --pilot ;;
 work) "$python" -m pkabench.fv_labels work --output "$output" --index "${SLURM_ARRAY_TASK_ID:?array index}" ;;
 summarize-pilot) "$python" -m pkabench.fv_labels summarize --output "$output" --pilot ;;
 summarize) "$python" -m pkabench.fv_labels summarize --output "$output" ;;
 verify) "$python" "$repo/benchmarks/fv_label_verify.py" --output "$output" ;;
 *) echo "Unknown phase: $action" >&2; exit 1 ;;
esac
# Deliberately stops before graph changes, pool-v6, PeSTo or training.
