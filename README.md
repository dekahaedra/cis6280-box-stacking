# Four-box stacking from two camera views

CIS 6280 final project. The agent stacks the four boxes of the course's `VariedBoxEnv` task from the two 128 px
camera images alone. It tracks the box poses from the images, predicts how a box moves under candidate hand
trajectories with a learned world model, and replans a scripted pick-and-place with CEM every 20 control steps.

It does not use the course's policy, world model or goal images, so it is a Training-track submission.

## Setup

Linux with an NVIDIA GPU, [`uv`](https://docs.astral.sh/uv/) and `git`:

```bash
bash setup.sh
```

This clones the course repository at commit `9540172` into `third_party/cis6280`, downloads the hand meshes with the
course's own script, and creates `.venv` from `uv.lock`. The three world-model checkpoints are in `checkpoints/`.

## Running the evaluation

`eval_course.py` calls the course's unmodified `evaluate.py` and replaces only the function that builds the agent.
It takes the evaluator's own arguments.

Official results (300 validation scenes, sampler seeds 0, 2 and 3):

```bash
MUJOCO_GL=egl uv run python eval_course.py course/replan_h80_k20_i1_ft3.agent --kind df \
    --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 --workers 4 --gpus 0 --out-dir results/run
```

Agent time (one worker, idle GPU):

```bash
MUJOCO_GL=egl uv run python eval_course.py course/replan_h80_k20_i1_ft3.agent --kind df \
    --scenes 20 --target-count 4 --horizon 1795 --sample-seeds 0 --workers 1 --gpus 0 --out-dir results/run_timing
```

Held-out scenes: put `eval_course.py` in place of `evaluate.py` in the posted command and keep every argument.

```bash
MUJOCO_GL=egl uv run python eval_course.py <the posted arguments>
```

The agent needs no policy checkpoint, no course world model and no goal images. The positional checkpoint argument
only names the report file, `--world-model` and `--goals` are accepted and unused, `--kind df` and `--kind goal` both
work, and `--configs` keys that belong to the baseline planner are ignored.

## Tables of the report

One script per table, run from the repository root after `bash setup.sh`. Each prints the numbers of its table.

| Script | Table | Runs |
|---|---|---|
| `scripts/table_official.sh` | Official results, compute ratio | `evaluate.py` on the 300 validation scenes with sampler seeds 0, 2 and 3; the two agent-time runs (ours on 20 scenes, the course's baseline planner on 5); `results/summarize.py` |
| `scripts/table_experiment_a.sh` | Experiment A | `dev/run.py` with ground-truth poses, one line per row |
| `scripts/table_experiment_b.sh` | Experiment B | `dev/run.py` with each source of the state estimate, one line per row |
| `scripts/table_settings.sh` | Settings | `dev/bench.py`: time of one rollout step of the world model |

`dev/` is the development harness. It scores episodes from simulator state and can give the planner ground-truth
poses; the agent under `stack/` never imports it.

## Results

`results/official/` holds the JSON reports that `evaluate.py` wrote. `uv run python results/summarize.py` prints the
table from them.

| Folder | Content |
|---|---|
| `benchmark_s0` | Sampler seed 0, the 300 validation scenes in one call |
| `benchmark_s2_chunk*`, `benchmark_s3_chunk*` | Sampler seeds 2 and 3, the same scenes in consecutive chunks (`--start-seed S --scenes 10 --sample-seeds 2`) |
| `timing20` | The first 20 scenes, one worker on an idle GPU |
| `baseline_timing` | The course's baseline planner on the same GPU, one worker, 5 scenes |

Three things to know when reading them:

- **Seeds 2 and 3 were run in chunks**, because the GPU was shared. Each chunk is one unmodified `evaluate.py` call;
  the mean over chunks is computed by `results/summarize.py`.
- **`agent_s` in the benchmark reports is about 120 s**, because several workers shared a GPU that other jobs were
  also using. The figure that counts is `timing20`: 29.5 s per episode against 13.8 s for the baseline planner on the
  same GPU, a ratio of 2.13.
- **The reports were produced before the code was reorganised into this repository.** The reorganisation moved files,
  removed development code and renamed modules.
  The agent here was checked against the code that produced them: on two benchmark episodes (scene 100000 with sampler
  seed 0, scene 100007 with sampler seed 2; 294 and 296 action blocks) every action is bit-identical on the same machine.

## Layout

| Path | Content |
|---|---|
| `eval_course.py` | The course evaluator on our agent |
| `stack/agent.py` | The agent class the evaluator calls: `reset(seed)`, `step(frame) -> (5, 25)` actions |
| `stack/tracker.py` | Box poses from the two images: a Kalman filter per box, silhouette fits as measurements |
| `stack/replan.py` | The method: receding-horizon CEM over offsets to the scripted pick-and-place |
| `stack/primitive.py` | The scripted pick-and-place and the rule for which box goes where |
| `stack/predictor.py`, `stack/world_model/` | The learned world model, inference only |
| `stack/configs.py` | Planner settings by name |
| `checkpoints/` | The world model after training stages 1, 2 and 3 (`wm_stage3` is the submitted one) |
| `dev/` | Development harness for Experiments A and B: reads simulator state, not part of the agent |
| `scripts/` | One script per table of the report |
| `tests/test_separation.py` | Checks that nothing under `stack/` reads simulator state or steps physics |
| `_writeup/` | The report |

## What the agent uses at test time

- **Given by the evaluator:** the camera frames and the episode seed. The seed only seeds random number generators.
- **Not used:** the goal images, the course's policy and world model, any simulator state, any physics stepping, any
  scene rebuilt from the seed.
- **Constants, the same for every scene:** the goal-zone centre (0.16, 0), the four start places of the boxes, the
  set of box sizes, the camera calibration, the action scale and actuator limits, and the course's calibrated
  open and closed finger poses (`assets/sharpa-size-grasps.json`).
- **The robot's MuJoCo model:** compiled once from the course's XML of scene 0 and never stepped. It is used for
  forward kinematics of the hand (`mj_kinematics`, `mj_forward`) and to draw the hand's silhouette, so that hand
  pixels are not mistaken for boxes. The boxes of that scene are hidden.

## What went into training

- **Data:** shards 0 to 15 of the course dataset `bc-noise-4cube-20k`, and about 3,000 episodes we collected in the
  course simulator on training-split scenes with a random-grasp version of the script. No benchmark scene is in
  either.
- **Privileged labels:** the world model was trained on true box poses from the simulator and on hand points
  computed from the recorded joint targets.
- **Validation:** training recipes were compared on validation-split scenes of the dataset, and planner settings
  were tuned on other validation-split scenes of the dataset. The benchmark scenes were also run during development.

The code that trains the world model and collects its data is not part of this repository. It is available to the
course staff on request.
