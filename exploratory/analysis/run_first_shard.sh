#!/usr/bin/env bash
set -euo pipefail
pipeline_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${CIS6280_DATA_ROOT:?Set CIS6280_DATA_ROOT to your data directory first}"
cd "$pipeline_root"
exec "${PYTHON:-python}" -u analysis/build_shard_cache.py \
  --shard "$CIS6280_DATA_ROOT/bc-noise-4cube-20k/episodes-00000-of-00040.tar" \
  --out "$CIS6280_DATA_ROOT/processed/physical-readout-v1/shard-00000" \
  --selection-plan metadata/readout-five-shard-selection.json \
  --model "$CIS6280_DATA_ROOT/models/jepa/smwm-c3/model.pt" \
  --device auto --batch 8 --threads 4
