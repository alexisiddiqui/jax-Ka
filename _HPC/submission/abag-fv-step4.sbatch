#!/bin/bash
#SBATCH --job-name=abag-fv-pool6
#SBATCH --partition=amd96
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2G
#SBATCH --time=04:00:00
set -euo pipefail
repo="${FV_REPO:-/home/coulson/oc/lina4225/jax-Ka-fv}"
runtime=/home/coulson/oc/lina4225/_runtime/jax-Ka/pkabench
out="${FV_V6:-/home/coulson/oc/lina4225/_runtime/abdata-v6c}"
export PYTHONPATH="$repo/src:$repo/benchmarks" PYTHONDONTWRITEBYTECODE=1
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PKABENCH_RUNTIME="$runtime"
python="$runtime/envs/train-shared-v1/bin/python"
if [[ "$1" == tests || "$1" == tests-release ]];then
 export PYTHONPATH="$PYTHONPATH:/home/coulson/oc/lina4225/_runtime/jax-Ka/fv-step3-tests-v1/test-deps"
 export FV_MAIN_SRC=/home/coulson/oc/lina4225/_runtime/jax-Ka/fv-step3-tests-v1/base/src
 export GQT_PARAMETER_SCALING=1 GQT_ATTENTION=jax
 cd "$repo"
 if [[ "$1" == tests-release ]];then exec "$python" -m pytest -q tests/test_fv_pool.py;fi
 exec "$python" -m pytest -q tests/test_fv_pool.py tests/test_fv_training_sides.py tests/test_fv_labels.py
elif [[ "$1" == audit-v6c ]];then
 python=/home/coulson/oc/lina4225/_runtime/jax-Ka/anm-pilot-v1/env/bin/python
 export PYTHONPATH="$runtime/pretraining/pinder-pkai-fv-v1/build/deps:$PYTHONPATH"
elif [[ "$1" == number ]];then
 python=/home/coulson/oc/lina4225/_runtime/envs/anarci-v1/bin/python
 export PATH="$(dirname "$python"):$PATH"
elif [[ "$1" != register && "$1" != screen ]];then
 python="$runtime/envs/ogqt-main-7c3e3e9/bin/python"
fi
"$python" -m pkabench.fv_pool "$1" --out "$out" --workers "${SLURM_CPUS_PER_TASK}"
