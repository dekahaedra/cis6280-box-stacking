#!/usr/bin/env bash
# Experiment A table: ground-truth poses, held-out dataset scenes. One line of results per row, in the table's order.
set -eu
cd "$(dirname "$0")/.."
export MUJOCO_GL=egl

uv run python dev/run.py --config oneshot_script --scenes 20           # open loop: script
uv run python dev/run.py --config oneshot_cem                          # open loop: + CEM
for config in replan_none replan_explore replan_h20_k10_i1 replan_h80_k20_i1 replan_h80_k20_i1_s1 replan_h80_k20_i1_ft3; do
    uv run python dev/run.py --config $config                          # closed loop: the six rows
done
