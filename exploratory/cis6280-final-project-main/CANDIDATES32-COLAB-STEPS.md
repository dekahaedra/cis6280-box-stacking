# Run the two 32-candidate studies

These are separate evaluation notebooks using the existing five-shard head.
No training or raw-data upload is required. Keep previous evaluations/results.

## Upload once

Upload `physical-planning-candidates32-colab-bundle.zip` from this repository to
**My Drive/CIS6280/planning/**. Keep the ZIP compressed. Both notebooks use it.
The frozen policy/world-model/goals files already in `planning/inputs/` are reused.

## First: 32-candidate hybrid, 300 episodes

1. Upload `evaluate_physical_planning_hybrid32_colab.ipynb` to Google Colab.
2. Choose **Runtime → Change runtime type → any available CUDA GPU**. A100,
   H100, L4, T4 or another compatible CUDA GPU can be used. Hardware affects time.
3. In Section 1, keep `WORKERS=3`, `BATCHES_PER_CALL=1` and
   `RUN_NAME='physical-v1-five-shards-hybrid32-random300-w3'`.
4. Run **Sections 1–6** in order. Section 6 runs one sampler batch of 100 episodes.
5. Repeat **Section 6** until it prints **300/300 saved episodes**. Normally this
   takes three invocations. Already completed batches are skipped.
6. Run **Sections 7–8**. Download the completed ZIP and the executed notebook
   with outputs. The ZIP is:

   `My Drive/CIS6280/planning/results/physical-v1-five-shards-hybrid32-random300-w3/physical-v1-five-shards-hybrid32-random300-w3-results.zip`

The hybrid score is unchanged; only candidate count changes from 16 to 32.
Prediction horizon remains 16 action blocks and execution remains one block.
The fixed 300 episode pairs are sampled before evaluation: 100 from each sampler
seed 0,2,3, using seed 628032. They are drawn from the existing 900 validation pairs.
The notebook also compares against saved hybrid16 outcomes on the same 300 pairs,
without executing the old planner again.

## Second: two scoring variants, 100 episodes each

1. Upload `evaluate_physical_planning_ablation32_colab.ipynb` to Colab.
2. Select any available CUDA GPU. In Section 1 retain `WORKERS=3`,
   `BATCHES_PER_CALL=3` and
   `RUN_NAME='physical-v1-five-shards-ablation32-random100-w3'`.
3. Run **Sections 1–6**. By default this evaluates physical-quality-only on
   100 episodes across three sampler batches (34/33/33).
4. Run **Section 6** again for trajectory-quality-only on the same 100 pairs.
   Continue until **200/200 saved episodes**; completed rows are reused.
5. Run **Sections 7–8**. The analysis automatically reads the first notebook's
   saved hybrid32 control on these same 100 pairs. No control is rerun. Download
   the completed ZIP and the executed notebook with outputs. The ZIP is:

   `My Drive/CIS6280/planning/results/physical-v1-five-shards-ablation32-random100-w3/physical-v1-five-shards-ablation32-random100-w3-results.zip`

Both variants use 32 candidates and the existing physical-quality function:

- **physical32:** maximize final predicted physical quality. No trajectory
  averaging, preservation penalty, visual cost or visual eligibility filter.
- **trajectory32:** maximize the existing trajectory progress (0.6 final-four
  mean + 0.4 whole-trajectory mean − current quality − 0.25 early preservation
  loss). No visual cost or visual eligibility filter. Physical quality is evaluated
  across time; this is not a separate learned trajectory head.

These share a fixed 100-pair subset of the first notebook's 300, using nested
selection seed 628033. They compare final-state and trajectory-level objectives.
The notebook does not run the old planner, an all-elements-removed variant,
another training job or another full 900-episode evaluation.

## Resume and inspect

- Each completed episode is atomically saved to Drive with its outcome and hash.
  Section 7 counts saved episodes even in an unfinished batch. It performs no GPU
  simulation. Section 8 can create an explicitly named partial backup.
- After runtime termination, reconnect to any CUDA GPU and rerun **Sections 1–6**
  with the same run name, workers and code. Only unfinished/unsaved episodes run.
  Scientific/code/input/software checks remain; GPU model changes are allowed.
- A browser disconnect can leave the runtime running. Check before starting
  another copy. Use one active runtime per result directory.
- To run all remaining batches continuously, set `BATCHES_PER_CALL=6` before
  rerunning Section 6. Default batching allows shorter sessions; total counts stay
  300 for the hybrid notebook and 200 for the ablation notebook.
- The sampling lists and per-episode sampler seeds are fixed. Different GPUs can
  still produce different numerical trajectories; selection is reproducible.
- Ratios follow the requested A100 convention: actual mean agent seconds divided
  by the saved A100 visual baseline, 64.7639 seconds. Actual GPU contexts and raw
  times remain available; no device-time conversion is applied.
- These are exploratory validation subsets. The reports never label them as a
  completed full900 official result or an actual staff-held-out Performance grade.

Return **two completed result ZIPs and two executed notebooks**. No large processed
training shard needs to be uploaded.
