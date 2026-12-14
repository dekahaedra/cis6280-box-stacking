#!/usr/bin/env bash
# Settings table: time of one rollout step of the world model with 256 candidates.
set -eu
cd "$(dirname "$0")/.."
uv run python dev/bench.py --model wm_stage2 --batch 256
