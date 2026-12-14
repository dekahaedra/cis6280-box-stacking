#!/usr/bin/env bash
# Experiment B table: the same planner with each source of the state estimate, 30 held-out dataset scenes.
# One line of results per row, in the table's order.
set -eu
cd "$(dirname "$0")/.."
export MUJOCO_GL=egl

for state in vision model filter true; do
    uv run python dev/run.py --config replan_h80_k20_i1_ft3 --state $state
done
