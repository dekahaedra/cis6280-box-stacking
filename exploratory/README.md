# Exploratory physical prediction head

This is Owen Jiang's exploratory method for the CIS 6280 four-box stacking project, alongside the team's main object-centric controller. The main controller remains at the repository root. Run this pipeline from **this `exploratory/` directory**; its dependency environment is separate from the root project's environment.

We freeze the released image encoder, latent world model, and diffusion-forcing policy. A 229,179-parameter causal readout maps three 192-D visual latents to 59 selected physical outputs. At planning time, the readout decodes imagined futures and a geometric support/progress score reranks the policy's candidate actions. Structured ground truth supervises training; it is not an evaluation-time input. This is head-only training plus planning, not a replacement world model or an extra policy input.

The five-shard hybrid obtained **1.13556 mean peak boxes over 900 validation episodes**. The 32-candidate run completed **200 of 300 planned episodes**; both scoring ablations completed **100 episodes each**. These are exploratory/negative results, not a claim of improvement over the course planner. No missing episodes are imputed. The final report describes the results; this branch provides the implementation and reproducible run configuration.

## What is included

- `cis6280-final-project-main/assignment/` and `cube_pick/`: course scaffold and simulator, with our physical planner and resumable evaluator.
- `cis6280-final-project-main/experiments/physical_readout/`: readout architecture, loss, normalization, training, validation, imagined-state diagnostics and tests.
- `cis6280-final-project-main/experiments/physical_planning/`: fixed validation plans, comparisons, full evaluation, GPU-change resume and 32-candidate scoring variants.
- `analysis/`: raw-data inspection, selected target extraction, frozen-encoder preprocessing, source-backed checks and Colab data packaging.
- `structured-feature-schema.json` and `metadata/readout-five-shard-selection.json`: target definitions, exact shards `[0,2,8,17,22]`, episode splits and source checksums.
- Eight prepared notebooks and four small immutable code/head bundles. The bundles contain the exact reviewed runtime snapshots, trained heads and compact historical control records required by the notebooks' hash checks. They are **inputs**, not exports of new experiments. `trained-readout.pt` is the same five-shard head, also supplied for source-based use.

Raw demonstrations, large released checkpoints, processed data caches, result ZIPs, executed notebooks, videos, download caches and credentials are excluded. Public models/data download at pinned revisions. Existing notebooks and runtime bundles are byte-for-byte preserved; only copied preprocessing paths/launchers, package discovery, and publication documentation are adjusted for portability. Historical source READMEs retain the original operator-specific paths; use this guide for a fresh checkout.

## 1. Local environment and data location

Python 3.10+ on macOS/Linux is supported by the course scaffold. Preprocessing uses `fcntl`, so use Linux/WSL rather than native Windows. Evaluation requires the course simulator/assets; our Colab notebooks install these and use a CUDA GPU with EGL rendering.

```bash
git clone --branch exploratory-prediction-head --single-branch \
  https://github.com/dekahaedra/cis6280-box-stacking.git
cd cis6280-box-stacking/exploratory
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ./cis6280-final-project-main
```

Choose a data directory on a volume with sufficient space. It must be an **absolute path**. All raw shards, model downloads, aligned samples, processed caches and upload archives below stay under this directory. These commands do not automatically download all forty shards.

```bash
# Example on the original Mac; replace this on another machine.
export CIS6280_DATA_ROOT=/Volumes/FriendlyPum/cis6280-data
mkdir -p "$CIS6280_DATA_ROOT"
export HF_HOME="$CIS6280_DATA_ROOT/.huggingface"
export TMPDIR="$CIS6280_DATA_ROOT/.tmp"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HF_HOME" "$TMPDIR"
```

Use a fresh processed-cache location when reproducing on another machine/software version. Resumption checks original code, device and numerical provenance; changing the preprocessing code or moving an existing cache's source/model paths is not a valid way to resume that cache.

## 2. Download and verify the required raw data

For the first-shard workflow:

```bash
python analysis/download_pipeline_inputs.py --shards 0
```

For the five-shard workflow (the first shard is reused):

```bash
python analysis/download_pipeline_inputs.py --shards 0 2 8 17 22
```

The downloader verifies each raw TAR's size and SHA-256, the release manifest, and the frozen encoder. Each raw shard is approximately 4.6 GB; five need roughly 23 GB before caches. Reserve additional room for processed files and upload ZIPs. Raw archives remain compressed.

Pinned releases:

- Dataset: `YongYong/cis6280-stack-datasets-v2`, revision `3709e87e9e00838b96e7854c8db463025fd38b7a`.
- World model/policy: `YongYong/cis6280-stack-world-models-v2`, revision `4719eb832d8aea448aae9e4eb79f219ca73452f4`.
- Sharpa assets: downloaded by the provided setup/fetch script at its pinned upstream commit; licenses/notices are preserved. See `cis6280-final-project-main/THIRD_PARTY.md`.

## 3. Validate alignment, then preprocess

Inspect all 500 episode metadata records and validate the feature schema:

```bash
python analysis/inspect_shard_metadata.py \
  --shard "$CIS6280_DATA_ROOT/bc-noise-4cube-20k/episodes-00000-of-00040.tar" \
  --out "$CIS6280_DATA_ROOT/audits/data-inspection"
python analysis/validate_feature_schema.py \
  --shard "$CIS6280_DATA_ROOT/bc-noise-4cube-20k/episodes-00000-of-00040.tar"
```

Create and independently check the two-episode indexing/alignment sample. This uses the real frozen encoder, not a substitute model:

```bash
python analysis/build_aligned_sample.py prepare
python analysis/build_aligned_sample.py encode
python analysis/build_aligned_sample.py verify
```

Then encode all 500 episodes and audit them against raw labels/actions/masks:

```bash
bash analysis/run_first_shard.sh
python analysis/verify_shard_cache.py \
  --selection-plan metadata/readout-five-shard-selection.json
```

The encoder is frozen. No RGB copies are stored in the processed cache. The variable `agent_action_mask` excludes automatic finalization from the policy-controlled training domain. Statistics use training scenes only, and joint object/support-graph assignment preserves permutation symmetry. CPU/MPS preprocessing retains its device and software provenance; this publication did not rerun the dataset.

Package the first shard for Drive:

```bash
python analysis/prepare_colab_readout.py
```

For the five-shard version, ensure all five selected raw archives have downloaded, then run:

```bash
bash analysis/run_five_shards.sh
```

This reuses the sealed first cache, preprocesses only the four additions, checks them against their source records, and packages all five. It does not train/evaluate either head. The fixed selection is already supplied; optionally rerun `python analysis/select_readout_shards.py` to audit that selection from the downloaded metadata.

Caches: `$CIS6280_DATA_ROOT/processed/physical-readout-v1/shard-NNNNN/`.
Upload files: `$CIS6280_DATA_ROOT/colab/physical-readout-first-shard.zip` or `physical-readout-five-shards.zip`, **plus its `.sha256.json` sidecar**. Packaging verifies contents and avoids silently replacing an existing archive. A completed, matching five-shard archive can be reused.

## 4. Train in Google Colab

1. Upload the chosen processed ZIP **and checksum sidecar** to `My Drive/CIS6280/data/`, without extracting them.
2. Upload the corresponding notebook from `cis6280-final-project-main/` to Colab:
   - First shard: `train_physical_readout_colab.ipynb`.
   - Five shards: `train_physical_readout_five_shards_colab.ipynb`.
3. Select a CUDA GPU. Use the same Google account for Drive and Colab. Run sections 1–8 in order and authorize Drive access interactively.
4. Preserve the exported training-results ZIP and executed notebook. They are outputs for your run and are not committed here.

Both notebooks embed their runtime source. They train one head with a 40-epoch maximum; the five-shard run trains from scratch on the combined training split. The original runs selected epoch 40, so do not describe the limit as proven convergence. Resuming training requires identical code/configuration. These notebooks report prediction diagnostics, not official stacking scores.

## 5. Planning/evaluation in Colab

To reproduce the reviewed agents, use the supplied exact bundles. They already include the corresponding trained head; no training-data upload is needed for evaluation. Copy the applicable bundle to `My Drive/CIS6280/planning/`, keep it compressed, and upload the notebook to Colab.

| Notebook | Required bundle | Evaluation |
| --- | --- | --- |
| `evaluate_physical_planning_colab.ipynb` | `physical-planning-colab-bundle.zip` | Original development pilot |
| `evaluate_physical_planning_validation12_colab.ipynb` | `physical-planning-colab-bundle.zip` | 12 scenes × 3 seeds × 3 methods |
| `evaluate_physical_planning_five_shards_colab.ipynb` | `physical-planning-five-shards-colab-bundle.zip` | Five-shard head; saved controls reused |
| `evaluate_physical_planning_full300_colab.ipynb` | `physical-planning-full300-five-shards-colab-bundle.zip` | Five-shard hybrid16; 300 scenes × seeds 0,2,3 |
| `evaluate_physical_planning_hybrid32_colab.ipynb` | `physical-planning-candidates32-colab-bundle.zip` | Fixed 300 sampled scene/seed pairs |
| `evaluate_physical_planning_ablation32_colab.ipynb` | `physical-planning-candidates32-colab-bundle.zip` | Physical-only and trajectory-only, 100 identical pairs each |

The notebooks fetch the frozen policy/world-model/goals and robot assets at pinned revisions and verify them. Run setup/preflight before any long evaluation. Reuse the original run name/settings to resume the same experiment; completed episode journals are skipped. Do not run concurrent writers to the same run folder. After an actual runtime termination, rerun setup cells before the execution cell.

The full300 and candidate-study notebooks support GPU changes while preserving per-episode device records; older pilot notebooks retain their original stricter contracts. Full300 defaults to one sampler-seed batch per call; repeat section 6 until 900/900. Hybrid32 defaults to one 100-episode batch per call; repeat to 300/300 if completing a new run. Each ablation variant needs 100 completed pairs. Analysis intersects actual completed controls; a missing batch is not a zero score.

A fresh run may take many GPU hours. Preparing this branch does not launch one. Actual GPU/software changes can affect outcomes and timings; historical assumed-A100 ratios are not new same-GPU measurements.

### Evaluating a newly trained head

The supplied notebooks pin the **original reviewed heads and bundles**, deliberately preventing accidental weight/code changes during resume. A new head is a new experiment, not a continuation of those journals. To test new weights, use the source CLI below with a new output/run location; do not bypass a notebook's checksum checks.

From `cis6280-final-project-main/`, use `python -m experiments.physical_planning.benchmark --help` and `python -m assignment.training.planning.evaluate --help`. The benchmark CLI accepts `--head /absolute/path/to/your/best.pt`. The head must use the same schema/frozen-encoder contract. Inputs are prepared by `experiments.physical_planning.inputs.prepare(local, persistent)`; its three files are `world-model.pt`, `policy.pt`, and `goals.npz`. Fetch assets once with `python scripts/fetch_assets.py`, and set `MUJOCO_GL=egl` on a headless CUDA Linux host. The same source modules are used inside the frozen Colab bundles.

Example for a **new** head on a CUDA Linux host, from `cis6280-final-project-main/` (these commands start a new pilot when you run them):

```bash
export MUJOCO_GL=egl
export READOUT_HEAD=/absolute/path/to/new/training/best.pt
python scripts/fetch_assets.py
python - <<'PYINPUTS'
import os
from pathlib import Path
from experiments.physical_planning.inputs import prepare
root = Path(os.environ['CIS6280_DATA_ROOT'])
prepare(root/'runtime-inputs', root/'pinned-inputs')
PYINPUTS
python -m experiments.physical_planning.benchmark doctor \
  --inputs "$CIS6280_DATA_ROOT/runtime-inputs" --head "$READOUT_HEAD" \
  --out "$CIS6280_DATA_ROOT/new-head-preflight"
python -m experiments.physical_planning.benchmark run \
  --inputs "$CIS6280_DATA_ROOT/runtime-inputs" --head "$READOUT_HEAD" \
  --out "$CIS6280_DATA_ROOT/new-head-pilot" \
  --scenes 3 --sample-seeds 0 --methods latent16 hybrid16 --workers 3 --videos 0
```

Here `latent16` is the unchanged visual planner used for a fresh same-GPU compute/control comparison; no earlier structured head is loaded. The general benchmark requires that baseline for its comparison report. Use a distinct output directory for changed weights/settings. Full300 and sampled-study orchestration additionally pin the original five-shard head, so use the general benchmark for newly trained weights rather than changing their contracts.

## 6. Verification

The publication validator checks bundle/member checksums, notebook pinning, fixed data selection and source/embedded-code consistency:

```bash
python analysis/verify_publication.py
```

Focused CPU tests (synthetic fixtures; no training run or full simulator benchmark):

```bash
python -m pip install -r cis6280-final-project-main/requirements-test.txt
cd cis6280-final-project-main
PYTHONPATH="$PWD:$PWD/experiments/physical_readout" python -m unittest \
  experiments.physical_readout.test_readout \
  experiments.physical_planning.test_physical \
  experiments.physical_planning.test_gpu_resume \
  experiments.physical_planning.test_head_comparison \
  experiments.physical_planning.test_full_validation \
  experiments.physical_planning.test_candidate_study
```

The target schema is a selected 59-D readout, not a complete physical state. The policy still consumes 192-D visual latents. Physical-only maximizes terminal physical quality; trajectory-only maximizes the hybrid's temporal progress term. Both remove visual distance and visual eligibility. We do not claim that their comparison isolates independent physical mechanisms.
