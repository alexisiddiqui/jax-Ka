#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem-per-cpu=2G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/u6xq/hussain.u6xq/_logs/%x_%j.out
#SBATCH --error=/scratch/u6xq/hussain.u6xq/_logs/%x_%j.err
set -euo pipefail
source /scratch/u6xq/hussain.u6xq/_submission/jaxka_env.sh
BUNDLE=${BUNDLE:-$S/_submission/v7-quartet}
CODE=$BUNDLE/code
export V7_COMMON=$BUNDLE/common V7_SABDAB=${V7_SABDAB:-$BUNDLE/sabdab}
export V7_PINDER_BASE=$S/_runtime/abdata-v6c/runtime/training/gqt-production-v2/pinder
export V7_PKPDB_BASE=$S/_runtime/jax-Ka/pkabench/training/gqt-production-v2/pkpdb
export V7_PINDER_AUX=$S/_runtime/abdata-v6c/runtime V7_PKPDB_AUX=$S/_runtime/jax-Ka/pkabench
export V7_PINDER_HOTSPOT=$S/_runtime/jax-Ka/pkabench/training/gqt-production-v2/pinder/store-hotspot-v2
export V7_EXTRA_HOTSPOT=$S/_runtime/jax-Ka/pkabench/training/gqt-production-v2/pinder/store-hotspot-v5abag
export PKATRAIN_GQT_VERSION=gqt-production-v2
export PYTHONPATH=$CODE/src GQT_PARAMETER_SCALING=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PKATRAIN_LOADER_WORKERS=15 PKATRAIN_PREFETCH_DEPTH=4
export XLA_PYTHON_CLIENT_PREALLOCATE=false
POOL_CONFIG=${POOL_CONFIG:-$BUNDLE/config/pool-v7-native-v1.json}
ARM=${ARM:?Set ARM to control, nodrsa, q03, qc, or conly};SEED=${SEED:?Set SEED to 17, 29, or 43}
"$JAXKA_REPO/.venv/bin/python" "$CODE/experiments/4_backbone/scripts/v7-quartet/preflight.py" --pool-config "$POOL_CONFIG" --reuse-inventory "$BUNDLE/isambard-reuse-inventory.json"
POOL_NAME=$("$JAXKA_REPO/.venv/bin/python" -c 'import json,sys;print(json.load(open(sys.argv[1]))["name"])' "$POOL_CONFIG")
RUN=$POOL_NAME-50-asym50-$ARM-w064-s$SEED
ulimit -c 0
# Same startup bus-error retry/requeue convention as the existing quartet jobs.
for attempt in 1 2 3; do
 t0=$SECONDS;rc=0
 "$JAXKA_REPO/.venv/bin/python" -m pkatrain.production_v7 --pool-config "$POOL_CONFIG" --arm "$ARM" --seed "$SEED" --output "$S/_runtime/jax-Ka/pkabench/training/gqt-production-v2/runs/$RUN" || rc=$?
 if [ "$rc" -ne 135 ] || [ "$((SECONDS-t0))" -ge 120 ]; then exit "$rc"; fi
 sleep 20
done
if [ "${SLURM_RESTART_COUNT:-0}" -lt 4 ]; then
 scontrol update job="$SLURM_JOB_ID" ExcNodeList="$SLURMD_NODENAME"
 scontrol requeue "$SLURM_JOB_ID"
fi
exit 135
