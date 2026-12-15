#!/usr/bin/env bash
set -euo pipefail
pipeline_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${CIS6280_DATA_ROOT:?Set CIS6280_DATA_ROOT to your data directory first}"
cd "$pipeline_root"
exec "${PYTHON:-python}" -u analysis/run_five_shard_pipeline.py \
  --data-root "$CIS6280_DATA_ROOT" \
  --model "$CIS6280_DATA_ROOT/models/jepa/smwm-c3/model.pt"
