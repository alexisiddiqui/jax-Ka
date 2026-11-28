#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem-per-cpu=2G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/u6xq/hussain.u6xq/_logs/%x_%j.out
#SBATCH --error=/scratch/u6xq/hussain.u6xq/_logs/%x_%j.err
# Same PeSTo inference, model asset, torch environment and resources as pool-v5.
# This computes an oracle store only. It never submits or enables training.
set -euo pipefail
source /scratch/u6xq/hussain.u6xq/_submission/jaxka_env.sh
BUNDLE=${BUNDLE:-$S/_submission/v7-quartet}
CODE=$BUNDLE/sabdab-pesto
PSRC=$S/_submission/hotspot-oracle-v1
STORE=$BUNDLE/sabdab/store-hotspot-v7sabdab
PY=$JAXKA_REPO/.venv/bin/python
TORCHPY=$S/_install/jax-Ka-venvs/pkai/bin/python
export PYTHONFAULTHANDLER=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$BUNDLE/code/src
ulimit -c 0
cd "$CODE"
sha256sum -c SHA256SUMS
sha256sum "$PSRC/pesto-ba651aa-min.tgz" "$PSRC"/gemmi-0.7.5-*.whl
[ ! -e "$STORE" ] || { echo "Refusing to overwrite $STORE" >&2; exit 3; }
# Validate the exact already-transferred native graph and auxiliary receipts.
"$PY" - "$BUNDLE" <<'PYEOF'
import hashlib,json,pathlib,sys
b=pathlib.Path(sys.argv[1]); a=json.loads((b/'sabdab-pesto/export-verification.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert a['passed'] and a['graph_order_assertions']==3414
assert sha(b/'config/sabdab.json')==a['manifest_sha256']
assert sha(b/'sabdab/graphs/store-v2/verification.json')==a['graph_verification_sha256']
assert sha(b/'sabdab/aux/manifest.json')==a['auxiliary_manifest_sha256']
for k,v in a['payload_pins'].items():assert sha(b/'sabdab'/k/'manifest.json')==v
PYEOF
L=$(mktemp -d /tmp/v7sabpesto-XXXX)
trap 'rm -rf "$L"' EXIT
tar xzf "$PSRC/pesto-ba651aa-min.tgz" -C "$L"
"$TORCHPY" -m zipfile -e "$PSRC"/gemmi-0.7.5-*.whl "$L/site"
mkdir -p "$CODE/results"
# run_pesto_gpu.py is byte-identical to jax-Ka main pool-v5.
PYTHONPATH=$L/site PESTO_LOCAL=$L PESTO_WORKERS=64 \
 "$TORCHPY" "$CODE/run_pesto_gpu.py" "$CODE/chains-sabdab.zip" "$L/pesto-ba651aa" "$CODE/results/pesto-sabdab"
JAX_PLATFORMS=cpu "$PY" "$CODE/build_hotspot.py" --bundle "$BUNDLE" \
 --pesto-prefix "$CODE/results/pesto-sabdab" --output "$STORE"
sha256sum "$STORE"/* > "$CODE/results/store-hotspot-v7sabdab.sha256"
printf '%s\n' 'Oracle computed. Leave POOL_CONFIG unchanged and training on hold.' \
 'Next: SIFTS UniProt guards and coverage/candidate-pair audit, then new-config four-arm smokes and preflight.' \
 'The final v7-quartet-sabdab-addon.tar has not been made by this input handoff.'
