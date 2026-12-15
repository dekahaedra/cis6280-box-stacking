# First shard physical readout

## Five-shard follow-up experiment

**Preparation completed and verified on December 9, 2026.** The existing upload
ZIP is 1,535,462,422 bytes (about 1.54 GB), SHA256
`23b8c8eabebb8820409b7a0d9bf50bd5e9b771fafa8c36b2a9aa9cd8056291e3`.
All four new source audits and the final 2,500-cache/2,516-archive-member audit
passed. For this completed run, **skip the terminal command in step 1 below**
and upload the existing ZIP/sidecar in step 2. The full audit is recorded in
`Project/outputs/five-shard-preparation/full-preparation-verification.json`.

The first-shard experiment below is preserved. The next experiment uses shards
**00000, 00002, 00008, 00017, 00022**, selected with a fixed random seed (6280)
before training or inspecting outcomes to choose shards. Metadata auditing found
2,500 unique scenes: **2,033 train, 242 validation, 225 test**. These are separate
reset episodes with the same teacher/noise recipe, not successive portions of a
continuous simulation. Sampling does not establish full-dataset coverage.

The five-shard notebook trains **one new head from scratch** with the unchanged
architecture/loss/optimizer and 40 maximum epochs. It fits normalization and class
weights on the combined training split only. The old head is neither loaded nor
evaluated; its saved results remain the conceptual reference. Prediction errors
on the expanded validation set are not a matched numerical comparison against
the old head's 53-scene validation errors. Later planning uses mean peak boxes.

1. Connect FriendlyPum. From any VS Code terminal folder, run:

   ```bash
   bash "/Users/owenjiang/Desktop/Penn Engineering/Fall 2026/CIS-6280-World-Models/Project/analysis/run_five_shards.sh"
   ```

   This session cannot write the external volume, so the user must launch this
   command. It reuses the original first cache, processes only the four selected
   additions, verifies their pinned raw hashes and source-backed alignment/targets,
   then packages all five caches. Existing completed caches can be reused;
   interrupted caches resume committed episodes with matching provenance. Do not
   run competing instances or change processing code while it runs. Allow roughly
   2.5–3 hours, extrapolated from the first-shard Mac run, not a guarantee. It
   prevents idle sleep but keep the laptop awake and the drive connected.
2. Wait for **`READY`** and `stage="verified_complete"`. The output files are:

   ```text
   /Volumes/FriendlyPum/cis6280-data/colab/
     physical-readout-five-shards.zip
     physical-readout-five-shards.zip.sha256.json
   ```

   Expect roughly 1.5 GB; exact size/checksum is printed. Upload **both** files
   to **My Drive/CIS6280/data/** without extracting the ZIP. No raw TARs, old
   head, model ZIP or existing training-results ZIP need uploading.
3. Upload `cis6280-final-project-main/train_physical_readout_five_shards_colab.ipynb`
   to Colab. Choose A100 or H100, use the same Google account as Drive, and run
   **sections 1–8** in order. Embedded source needs no additional code upload.
   Keep `RUN_NAME='readout-v1-five-shards-seed6280'`. Section 4 verifies/loads all
   five caches from temporary runtime storage; Section 5 trains only the new
   head. Section 6 reports its validation errors. Section 7 diagnoses its
   imagined-latent transfer using the frozen world model, with no simulator or
   closed-loop benchmark. The model download/optional Drive copy works as below.
4. Allow provisionally 5–15 minutes for training alone, based on five times the
   measured 67-second first-shard run. Upload, setup, extraction and diagnostics
   are separate. The first epoch gives a measured estimate. Early stopping may
   finish before epoch 40; the two-hour training budget remains in place.
5. Section 8 writes
   `My Drive/CIS6280/results/readout-v1-five-shards-seed6280/readout-v1-five-shards-seed6280-results.zip`.
   Download that ZIP and the executed notebook with outputs. Preserve all
   earlier experiment files.

All new caches, temporary preprocessing files and preparation logs stay under
`/Volumes/FriendlyPum/cis6280-data/`. Progress/log/completion files are under
`processed/physical-readout-v1/five-shard-run/`; individual caches use
`processed/physical-readout-v1/shard-00002/` and the corresponding other IDs.
The selection/audit is recorded locally at
`Project/outputs/data-inspection/readout-five-shard-selection.json`. Verification
reports for the implementation are under `Project/outputs/five-shard-preparation/`.
Preparing scripts or a passing small smoke does not mean all four new shards
have finished; confirm the external pipeline's completion record before uploading.

## Preserved first-shard experiment

This is the initial head-only experiment within our narrower approach. It trains
a small causal model to predict the agreed 59 physical quantities from cached
192-D visual latents. The existing encoder, projector, policy, action encoder,
and world-model predictor are unchanged. Additional candidate collection and
predictor adaptation are not prerequisites for this experiment.

The main deliverable is `../../train_physical_readout_colab.ipynb`. It embeds all
runtime source, so upload the notebook itself rather than a repository/code ZIP.
The intended execution environment is one Colab H100; local verification uses
CPU. Actual H100 runtime has not been measured. Training has a two-hour budget
and prints a measured estimate after its first epoch.

## Prepare the upload on your Mac

Keep FriendlyPum mounted. In your VS Code terminal, run this command from any
directory:

```bash
/opt/anaconda3/bin/python "/Users/owenjiang/Desktop/Penn Engineering/Fall 2026/CIS-6280-World-Models/Project/analysis/prepare_colab_readout.py"
```

The script verifies the 500 processed episode files and writes these two files:

```text
/Volumes/FriendlyPum/cis6280-data/colab/
  physical-readout-first-shard.zip
  physical-readout-first-shard.zip.sha256.json
```

The ZIP contains `shard-00000/manifest.json`, `config.json`,
`train-statistics.json`, and the 500 episode NPZ files. It is approximately
307 MB; the script prints its exact size and SHA256. No raw images, original
archives, or download caches are included. It preserves the processed cache and
refuses to overwrite an existing upload archive. If the files already exist from
a successful packaging run, reuse them. This assistant session cannot write to
the external volume, so packaging is the one local preparation command for you
to run.

In Google Drive, create `My Drive/CIS6280/data/` and upload **both files**, with
the filenames above. Do not extract the ZIP in Drive. No 4.6 GB raw shard or
200 GB complete dataset upload is needed.

## Run training in Colab

1. In Colab choose **File → Upload notebook** and select the local file
   `cis6280-final-project-main/train_physical_readout_colab.ipynb`.
2. Under **Runtime → Change runtime type**, choose Python 3 and an H100 GPU
   when available. An alternative CUDA GPU can run the code, but throughput and
   precision may differ. The notebook checks the actual device.
3. Run notebook sections 1–4 in order. Authorize Drive mounting when prompted.
   Keep the default paths if you used `My Drive/CIS6280/data/`. These cells copy
   the archive into temporary Colab storage, verify its SHA256, extract it, and
   validate cache hashes and splits. Expected loaded populations are 136,360
   training frames and 18,435 validation frames.
4. Run section 5 to train. Defaults are seed 6280, hidden width 256, sequence
   length 8, batch 128, 40 maximum epochs, AdamW learning rate 0.0003, weight
   decay 0.0001, patience 7, and a two-hour training budget. On supporting GPUs,
   MLP layers use bfloat16; matching and losses remain float32. The first epoch
   prints a runtime estimate. No full training run was performed locally.
5. Run section 6 for validation metrics and the learning curve. Run section 7
   for the imagined-future diagnostic. It downloads the released world model at
   a pinned revision and checks its SHA256 automatically. **You do not need to
   upload this model by default.** If the download fails, upload the existing
   local `checkpoints/jepa/smwm-c3/model.pt` to
   `My Drive/CIS6280/models/smwm-c3-model.pt`, then rerun section 7. Readout
   training can finish independently of this download.
6. Run section 8 to bundle the results. Save the executed notebook with outputs
   in Colab/Drive as well. Download the result ZIP from Drive for our next local
   analysis; no manual uploading of output files from the runtime is needed.

Default persistent result directory:

```text
My Drive/CIS6280/results/readout-v1-seed6280/
  training/
    best.pt                 # inference checkpoint selected on validation
    latest.pt               # complete-epoch resume state, including best weights
    run-config.json
    history.json
    training-summary.json
    constant-baseline.json
  source-bundle.zip
  source-hashes.json
  data-provenance.json
  validation-comparison.json
  learning-curve.png
  imagined-diagnostic.json
  diagnostic-model-provenance.json
  readout-v1-seed6280-results.zip
```

For an interrupted runtime, reconnect to a GPU and run the notebook from the
top with the same run name and settings. It reconstructs temporary data and
resumes from the last completed epoch, replaying any partial epoch. Latest is
the atomic commit point and carries both current and best weights; a missing
best export/history file can be reconstructed. Changed data, code, configuration,
or effective precision are rejected for an existing run. Use a new `RUN_NAME`
for a different experiment. A CUDA/library/hardware change need not be bitwise
reproducible even when settings are identical.

## Model and supervision choices

At each time, normalize the last three raw latents with training-only mean/std
(std floor 0.05). Feed the current normalized latent and two consecutive latent
differences into `Linear(576,256) → LayerNorm → GELU → Linear(256,256) → GELU`.
Separate linear heads produce 35 continuous values and 24 binary logits, placed
back into the schema's object-major 59-D layout. Extents and encoded speed
magnitudes pass through softplus. The model has **229,179 trainable parameters**.
The original 192-D policy input is unchanged; physical labels are outputs and
supervision rather than additional deployment inputs.

All 394 training scenes are retained, regardless of noise or outcome. Use only
policy-domain observations, including the observation at the control boundary
when recorded. Exclude post-control finalization observations for this initial
experiment. Supervised chunks contain eight consecutive target observations,
with two earlier latent frames providing causal context. Episode startup repeats
the first frame; the final short chunk is masked. Each training observation is
a target exactly once per epoch. No chunks cross episodes or splits.

Use Smooth L1 with beta 0.1 in the schema's fixed physical-scaled units for hand
position, box centers, extents, log linear speed, and log angular speed. Use
binary cross entropy for table support, hand contact, ground contact, and box
support. Average dimensions within each group and give each of these nine
groups equal loss weight. Positive class weights use the square root of the
training negative/positive ratio, clamped to [1,10], pooled over exchangeable
object/edge slots. Subtract log(weight) from binary logits at inference as an
analytic correction for weighting; report actual calibration rather than
assuming the corrected probabilities are calibrated.

Stored labels retain simulator object order. To avoid demanding invisible IDs,
evaluate all 24 joint object permutations. Move every object field and both
support-graph axes together, selecting one assignment for all supervised times
in a chunk. Training selects by the complete group-balanced objective. Reported
prediction metrics instead select by center/extent geometry alone, so support
or contact labels cannot determine their own favorable assignment. Slot identity
across separate chunks is not enforced; eventual planning scores must be
invariant to joint object permutations.

The constant comparator uses training means and pooled binary class priors. It
is a feature-prediction comparator, not the rubric's policy/planning baselines.
Report coordinate errors in mm, speed errors in m/s or rad/s, binary
precision/recall/F1 at probability 0.5, positive counts, Brier score, and 10-bin
calibration error. These are frame-weighted metrics on temporally correlated
examples, not independent-scene confidence intervals. Validation selects the
best checkpoint; the first shard's 53 test scenes are not loaded by default.

## Imagined-future diagnostic and interpretation

For four evenly spaced valid windows in each of 53 validation scenes, use the
first three real latents and 18 normalized action blocks from the cache to
produce 16 future latents with the unchanged released world model. Apply the
readout separately to true versus imagined trajectories, retaining causal
history. Compare horizons 1, 4, and 16 blocks (0.5, 2, 8 seconds), plus latent
MSE. Geometry-based object matching is shared over all 16 future steps. Check
the world model's complete parameter/buffer digest before and after inference.

This measures transfer on recorded demonstration actions. It does not measure
counterfactual policy-candidate accuracy, candidate-ranking quality, closed-loop
stacking, or the official stable-height score. AABBs omit exact orientation,
contacts are uncertain, and sparse speed estimates cannot certify the dense
three-second stability verifier. Ground-truth structured data are training and
diagnostic targets only; no privileged physical state enters the readout input.

The next project work is to inspect the results, integrate predicted-physics
candidate scoring, and evaluate controlled stacking comparisons, including the
rubric's required with/without world-model ranking experiment. Predictor
adaptation and fresh candidate labels remain available if the head-only results
warrant them. Other shards remain unprocessed until scaling is justified.

## Local verification and notebook maintenance

From `Project/`:

```bash
/opt/anaconda3/bin/python cis6280-final-project-main/experiments/physical_readout/test_readout.py
/opt/anaconda3/bin/python analysis/build_readout_notebook.py
/opt/anaconda3/bin/python analysis/smoke_readout_notebook.py
```

Regenerate the notebook after editing its runtime sources. The CPU smoke test
uses four small copies of actual episode caches in a temporary directory,
two short training epochs, and one real-world-model validation rollout. It
substitutes CPU/temp paths and fixture counts for the notebook's GPU/Drive/500
episode settings, leaving its remaining cell logic intact. It removes its
temporary data when finished. This does not validate live Drive authorization,
network checkpoint downloading, CUDA execution, or H100 throughput.

Small verification reports are saved under
`Project/outputs/readout-implementation/`. Large data and the user-created
upload archive remain on FriendlyPum; cloud training artifacts live in Drive.
The training notebook follows the archive-to-runtime storage approach in the
[official Colab FAQ](https://research.google.com/colaboratory/faq.html).
