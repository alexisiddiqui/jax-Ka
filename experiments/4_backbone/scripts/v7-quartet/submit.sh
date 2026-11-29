#!/bin/bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
for arm in control q03 qc conly; do
 for seed in 17 29 43; do
  sbatch -J "v7q_${arm}_s${seed}" --export="ALL,ARM=$arm,SEED=$seed" "$HERE/train.sbatch"
 done
done
