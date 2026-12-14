#!/usr/bin/env bash
# Official results table: the course's evaluate.py on the 300 validation scenes with sampler seeds 0, 2 and 3,
# then the two agent-time runs behind the compute ratio (ours and the course's baseline planner; one worker, idle GPU).
# Reports go to results/run/. The table of the report is printed from the shipped reports by results/summarize.py.
set -eu
cd "$(dirname "$0")/.."
export MUJOCO_GL=egl
EVAL="uv run python eval_course.py course/replan_h80_k20_i1_ft3.agent --kind df --target-count 4 --horizon 1795 --gpus 0"

$EVAL --scenes 300 --sample-seeds 0 2 3 --workers 3 --out-dir results/run/benchmark
$EVAL --scenes 20 --sample-seeds 0 --workers 1 --out-dir results/run/timing20

# The baseline planner's agent time, with the course's checkpoints and goal images (253 MB)
cd third_party/cis6280
uv run --project ../.. hf download YongYong/cis6280-stack-world-models-v2 \
    policy/df-smwm-c1-sigma04/policy.pt jepa/smwm-c3/model.pt --local-dir checkpoints
uv run --project ../.. hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset --local-dir dataset \
    --include "goals/scripted-val100-every80/*"
uv run --project ../.. python -m assignment.training.planning.evaluate \
    checkpoints/policy/df-smwm-c1-sigma04/policy.pt --world-model checkpoints/jepa/smwm-c3/model.pt \
    --kind goal --goals dataset/goals/scripted-val100-every80/goals.npz --scenes 5 --target-count 4 \
    --horizon 1795 --sample-seeds 0 --workers 1 --gpus 0 \
    --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' --out-dir ../../results/run/baseline_timing
cd ../..

uv run python results/summarize.py
