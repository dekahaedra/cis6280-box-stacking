# Structured planning pilot

This implementation uses our trained 59-D readout to rerank the course policy's
imagined action candidates. It leaves the encoder, projector, action encoder,
predictor, policy, goal archive, task, and official metric unchanged. It does not
train another model or process more demonstration shards. Improved stacking is
a hypothesis to test, not an established result.

## Files to upload and run

The following two files are generated directly inside
`cis6280-final-project-main/`:

```text
evaluate_physical_planning_colab.ipynb
physical-planning-colab-bundle.zip
```

The approximately 1 MB bundle contains code, the trained best readout checkpoint,
small configuration assets, training provenance, and checksums. It includes no
raw demonstrations, processed shard, large released model, or goal archive.
Keep the original training notebook/result ZIP unchanged; neither needs to be
uploaded again for this stage.

1. In the same Google account used for Colab, create
   `My Drive/CIS6280/planning/` and upload `physical-planning-colab-bundle.zip`
   **without extracting it**. Use the matching notebook/bundle pair; the notebook
   verifies the complete bundle SHA256.
2. Upload `evaluate_physical_planning_colab.ipynb` to Colab manually using
   **File → Upload notebook**. Select a CUDA GPU runtime. L4 and A100 are suitable
   starting devices; actual integration/performance is checked in the notebook.
3. Run sections 1–4 in order. Authorize all permissions requested by the Colab
   Drive mount flow. Keep the default paths and `RUN_NAME='physical-v1-pilot'`.
   The notebook restores code, installs small simulator/rendering dependencies,
   fetches the pinned hand assets, runs CPU contract tests, and downloads the
   released model/policy/300-scene goals at pinned revisions. Colab's installed
   PyTorch/CUDA and NumPy are preserved. MuJoCo is pinned to 3.13.0 from the
   course lockfile. Input copies/checksums persist under
   `My Drive/CIS6280/planning/inputs/` for reuse across runtimes.
4. Run section 5, the live CUDA/EGL preflight. It checks rendering, both agents,
   bounded finite actions, and unchanged model states. These short trajectories
   are not benchmark scores. If installation/rendering/checkpoint access fails,
   stop and retain the error rather than skipping this check.
5. Run section 6: three official validation scenes, sampler seed zero, all four
   main methods, full horizon 1795, target count 4, resolution 128, one worker.
   Episodes can take minutes: this is substantially more work than readout
   training. The original evaluator writes results and per-episode resume
   records, plus one preview video per method for failure analysis. Actual
   runtime is measured rather than promised.
6. Run section 7 to inspect paired scores and same-device-model compute ratios.
   This pilot is too small to establish a reliable improvement. Check whether
   `auxiliary_changes` is nonzero: it records whether structured scores changed
   visual-baseline choices. The first pilot informs broader comparisons and any
   tuning. No method is silently selected as the final answer.
7. Leave optional sections 8 and 9 disabled for the first run. Run section 10 to
   create `physical-v1-pilot-results.zip` in
   `My Drive/CIS6280/planning/results/physical-v1-pilot/`. Download this ZIP and
   the executed notebook with outputs, preserving their original files locally.
   These are the artifacts to review before the next experiment.

The notebook may be run in order with its defaults: optional large runs remain
disabled. It never launches a full benchmark merely because setup succeeded.

## Broader validation after the completed pilot

Use the separate `evaluate_physical_planning_validation12_colab.ipynb` for the
next experiment. The completed pilot and its executed notebook remain preserved.
This notebook reuses the existing code/head bundle byte-for-byte: upload only
the new notebook to Colab; keep the bundle and cached inputs already in Drive.

1. Select an A100 runtime and run sections **1–5** in order, including preflight.
   Keep `RUN_NAME='physical-v1-validation12-w3'` and `WORKERS=3`.
2. Run section **6**: twelve supplied validation scenes, sampler seeds 0,2,3,
   and `unranked16`, `latent16`, `hybrid16`. This is 108 full episodes, with
   36 per method and three workers. The head, score, candidates and horizon
   remain fixed. No weight sweep or additional training is performed.
3. Run section **7** for mean peak boxes, paired scene-bootstrap intervals,
   same-device compute ratios and per-scene comparisons. Final counts and
   videos are diagnostic. Videos include the first two scenes for each
   method/seed, including scene 100038 from the pilot.
4. Run section **8** to export
   `My Drive/CIS6280/planning/results/physical-v1-validation12-w3/physical-v1-validation12-w3-results.zip`.
   Download that ZIP and the executed notebook with outputs for review.

Allow roughly **2–3 hours** for evaluation, extrapolated from the observed
three-worker A100 pilot; actual scene mix, setup and GPU load can change this.
Resume after an actual runtime termination by rerunning from the top with the
same settings and GPU model. Check whether a disconnected runtime is still
working before launching another copy. Existing episode journals are reused.

This remains development validation, not the full 300-scene or separate held-out
evaluation. Its primary question is whether the fixed hybrid improves mean peak
boxes beyond the initial three scenes while remaining within the compute cap.
The runtime helper's "Development pilot only" label still applies to this phase.

## Five-shard head: 36 new episodes with saved references

Use `evaluate_physical_planning_five_shards_colab.ipynb` and the separate
`physical-planning-five-shards-colab-bundle.zip` for the trained five-shard head.
The bundle is approximately 1.1 MB and contains the new checkpoint plus the
saved twelve-scene reference reports. Original notebooks, bundles, checkpoints
and result archives stay preserved. No old structured head is executed.

1. Upload **`physical-planning-five-shards-colab-bundle.zip`** to
   **My Drive/CIS6280/planning/** without extracting it. No training data or
   training result ZIP needs uploading again. Cached policy/world-model/goals
   in the existing Drive `planning/inputs/` directory are reused.
2. Upload **`evaluate_physical_planning_five_shards_colab.ipynb`** to Colab,
   choose A100 if available, and run **Sections 1–8** in order. Keep
   `RUN_NAME='physical-v1-five-shards-validation12-w3'` and `WORKERS=3`.
3. Section 5 exercises CUDA/EGL and the actual new head in a short integration
   preflight; this does not run full baseline episodes. Section 6 runs only
   **12 scenes × sampler seeds 0,2,3 = 36 new hybrid episodes**, with the
   previous policy, predictor, proposals, scoring weights and task unchanged.
   Allow roughly **45–60 minutes for evaluation**, extrapolated from the prior
   A100 run, plus setup. Six preview videos cover the first two scenes per seed.
4. Section 7 performs no further simulation. It compares mean peak boxes and
   paired scene-bootstrap differences against the saved one-shard hybrid,
   visual planner and unranked results. Cross-runtime differences are listed.
   The formal compute ratio and 3x eligibility remain **unclaimed** when
   recorded software/GPU/workers differ. Saved scores remain historical
   development comparisons; runtime differences may confound outcomes. A fresh
   matched visual baseline would be a separate later experiment.
5. Section 8 writes
   `My Drive/CIS6280/planning/results/physical-v1-five-shards-validation12-w3/physical-v1-five-shards-validation12-w3-results.zip`.
   Download this ZIP and the executed notebook with outputs for review.

After an actual runtime termination, rerun setup with the same run name and
bundle. If all three reports (36 episodes) are complete, Section 6 analyzes them
without launching evaluation, including after a software-version change.
**Partial runs still use the original strict journal resume contract**; do not
bypass a rejection. A browser disconnect may leave the original job running, so
check before launching another copy. One runtime per result folder remains
required. The original `benchmark.py` strict comparator is unchanged.

Builder: `Project/analysis/build_five_shard_planning_notebook.py`. Verification:
`Project/analysis/verify_five_shard_planning_notebook.py`, with its report under
`Project/outputs/planning-implementation/five-shard-notebook-verification.json`.
Local checks use temporary report fixtures and a small untrained CPU policy for
the actual new-head/world-model interface test. They are not GPU stacking scores.

## Full 300-scene validation with the five-shard head

Use the separate `evaluate_physical_planning_full300_colab.ipynb` and
`physical-planning-full300-five-shards-colab-bundle.zip` (approximately 1.1 MB).
This is **900 new hybrid episodes**, all 300 validation scenes and sampler seeds
0,2,3, with the same head, proposals, score and official task/metric. Previous
pilot episodes remain separate; no old head or full baseline is rerun.

1. Upload `physical-planning-full300-five-shards-colab-bundle.zip` to
   **My Drive/CIS6280/planning/**, without extracting it. The existing frozen
   policy/world-model/goals cache is reused. No training-data upload is needed.
2. Upload `evaluate_physical_planning_full300_colab.ipynb` to Colab. Select
   **any CUDA GPU**, keep `WORKERS=3`,
   `RUN_NAME='physical-v1-five-shards-full300-w3'`, and
   `SEED_BATCHES_PER_CALL=1`. Run **Sections 1–6**.
3. Each Section 6 invocation runs the next unfinished sampler-seed batch of
   **300 episodes**, provisionally **6–7 A100-hours**. Run Section 6 again after
   each batch until it reports **900/900 complete** (three batches in total).
   Total evaluation is provisionally **about 20 hours**, based on measured
   36-episode throughput, plus setup. To deliberately run all remaining batches
   continuously, set `SEED_BATCHES_PER_CALL=3`; the planned population is identical.
4. After a browser disconnect, check whether the original job still runs before
   launching another copy. After an actual runtime termination, select any CUDA GPU and
   rerun Sections 1–6 with the same run name and settings. Completed seed batches
   are reused without invoking their evaluator/journal again. An unfinished batch
   accepts a changed GPU model/device ID while still enforcing the original
   scenes, configuration, code, weights, goals, software and workers. Committed
   episodes resume without replay. Actual devices are recorded per episode;
   original headers and completed records are not rewritten.
5. Section 7 can show progress after any batch. Its 0/300/600/900 count covers
   completed seed reports only; interrupted-batch journal episodes remain saved
   and resume in Section 6. Full results/points projection are gated on all 900.
   Section 8 exports a clearly named `...-partial-300-results.zip` or
   `...-partial-600-results.zip` backup if incomplete. These are not final results.
6. Once complete, run Sections 7–8 and download
   `physical-v1-five-shards-full300-w3-results.zip` plus the executed notebook.
   The final ZIP is under
   `My Drive/CIS6280/planning/results/physical-v1-five-shards-full300-w3/`.

The summary includes the published 1.27/1.41 validation baselines and computes
the user's requested historical-reference time ratio using saved A100 visual
planner mean agent_s=64.7639 (36 earlier episodes on twelve scenes). Actual
per-episode runtime metadata and the subset denominator are disclosed. Per user
instruction, the ratio/3x check use an **A100 assumption regardless of the actual
GPU**, treating software differences as negligible. The numerator remains actual
recorded agent_s; other-GPU times are not calibrated to A100 times. Actual GPU
differences are informational; the three-worker setting remains fixed. No new
matched full baseline is claimed. The Training points illustration
uses round/clip of `10 + 10*(validation_mean-1.41)` and is explicitly conditional
and hypothetical. **Actual Performance points remain unknown** until the staff's
separate held-out command, goals and baseline are used. This notebook fulfills
the full validation experiment for Official results, not the held-out run.

To update an already-started full300 run, replace the same-named bundle in
**My Drive/CIS6280/planning/** and open the updated notebook. Stop the previous
runtime, choose your GPU, then run Sections 1–6 with the **same run name**.
Section 2 accepts only the known original full300 bundle as an upgrade source,
archives that bundle and writes an upgrade receipt. It leaves all original
journal headers and completed episode files intact. Do not delete the results
folder or change the run name to solve this GPU rejection.

Core evaluator/controller/journal/scoring files remain unchanged. The driver
uses `gpu_resume.py` to install a Journal adapter only inside its full-validation
subprocess, then calls the original evaluator separately for each sampler seed with `--scenes 300`;
the union is exactly the original 300 scenes × seeds 0,2,3. Every report is checked
against its original journal contract, including resolution, task, head and scene
membership. No filtered/partial subset can become a completed official summary.
Local verification covers 57 CPU tests and temporary notebook I/O/report fixtures,
including legacy partial A100→L4→H100 resume, byte-preserved old records, original
evaluator dispatch, actual episode devices, and the in-place bundle upgrade;
it does not generate actual full-validation outcomes. Evidence is in
`Project/outputs/planning-implementation/full300-notebook-verification.json`.

## Planning method

### New 32-candidate subset studies

The separate `evaluate_physical_planning_hybrid32_colab.ipynb` evaluates the
unchanged hybrid objective with 32 candidate sequences on 300 fixed sampled
scene/sampler pairs. `evaluate_physical_planning_ablation32_colab.ipynb` evaluates
final-state physical quality only and existing trajectory progress only, each
on the same nested 100 pairs. Both use the shared
`physical-planning-candidates32-colab-bundle.zip` and retain the five-shard head.
See [CANDIDATES32-COLAB-STEPS.md](../../CANDIDATES32-COLAB-STEPS.md) for upload,
batching, result filenames, resume and GPU instructions. These notebooks have
distinct Drive run directories and per-episode GPU-flexible journals. The new
code is `candidate_study.py` and `candidates32.py`; original evaluator/controller
and physical-quality source files are unchanged. No earlier baseline is rerun.

The fixed hybrid selection seed is 628032 (100 pairs per sampler seed); the
nested ablation seed is 628033 (34/33/33 pairs). The shared selection manifest is
bundled and hashed. Analysis uses paired comparisons on identical episode pairs,
with scene-cluster intervals for repeated sampler seeds. Saved hybrid16 outcomes
and the first notebook's saved hybrid32 control are reused without GPU work.
These sampled results are exploratory, not full900 official or held-out grades.

Local verification passes 77 packaged CPU tests, both notebook restore/CLI/
analysis/plot/export workflows, changed-GPU partial resume, and an actual released
world-model/five-shard-head CPU smoke at 32 × 16. That smoke uses a tiny untrained
policy; the live CUDA/EGL preflight in each notebook checks the released policy
and simulator before evaluation. Evidence is in
`outputs/planning-implementation/candidates32-notebook-verification.json` and
`candidates32-model-smoke.json` under the Project directory.

Implementation: `assignment/training/planning/physical.py`.

The original policy proposes 16 candidates of 16 five-action blocks, and the
unchanged world model predicts their 16 future latents. Original visual subgoal
switching, proposal generation, normalized actions, action clipping at execution,
and execution of one block before replanning are preserved. This isolates the
main experimental change to candidate scoring. The baseline's possible mismatch
between unclipped imagined actions and clipped executed actions is deliberately
not changed in this scoring-only comparison.

Apply the readout to the imagined latent sequence with two preceding real
latents as causal history. At startup repeat the first latent as needed. Current
quality uses only actual observation history. No true future image/state, scene
seed reconstruction, object identity, simulator query, or scripted controller
is available inside the planner. Simulator state remains exclusively in the
provided environment and evaluator for stepping and measuring outcomes.

Decode AABB centers/extents in metres and corrected binary probabilities. A
table root needs predicted table support, hands-free release, soft full-AABB
goal-zone containment, and proximity to the known table plane. Goal containment
is required for roots, not separately for every upper box, matching the task
convention. Use learned directed support, optional overlap/surface-gap gates,
and strictly increasing center height to reject directed cycles. Four-node
max-product path closure estimates rooted membership. Undirected closure over
rooted members estimates the largest connected component, including multiple
lower supporters; separate side-by-side table roots are not summed into a tower.
These confidence values are not a calibrated joint distribution or exact box
counts. The calculation is invariant to simultaneous object/graph permutations.

Per-time quality is soft connected count plus a bounded height bonus, minus a
weak bounded motion penalty on connected members. It does not penalize motion
of a transported non-member. Hand-contact probabilities downweight held members.
Ground-contact output is excluded because the first readout detected none of its
55 validation positives. Predicted hand-anchor position is also not given a
separate heuristic term: visual guidance handles reaching/transport, while the
initial physical score focuses on support/release. All 59 head outputs remain
unchanged; only their scoring use is selective.

Defaults: geometry tolerance 0.03 m, zone tolerance 0.01 m, height weight 0.15
per 0.1 m with height clipped to [0,0.4] m, motion weight 0.05, and release
gating enabled. Motion uses each log speed divided through a bounded transform
whose value at the schema's reference threshold is 0.5; it is not a certified
stability detector. The 0.03 m tolerance is an initial uncertainty allowance,
not a fitted confidence interval or proven optimum.

Aggregate future quality as 0.6 times the last four predictions' average plus
0.4 times the whole-trajectory average. Subtract 0.25 times the maximum quality
drop during the first four predictions to discourage losing an existing tower.
This is a sparse persistence/preservation proxy, not the dense three-second
stability verifier. Compare against current predicted quality to express progress.

Normalize visual final-latent squared distance by the active subgoal's latent
gap (floor 0.001), subtracting the best candidate distance. Allow reranking only
within 0.5 normalized distance of the visual best. Minimize normalized visual
cost minus 0.5 times physical progress. The visual best is always eligible.
Nonfinite physical costs fall back to valid visual candidates; zero physical
weight follows the original visual selection exactly and skips head inference.
The defaults must be tested; no claim of optimal weights or improved stacking
is made before evaluation.

The physical calculations are batched on the same device as the imagined
latents, with fixed four-object tensor operations and no per-candidate simulator
calls, object assignment search, or iterative policy refinement. The small
readout uses the agent's CUDA mixed-precision context; score arithmetic is
float32. This keeps additional cost bounded, but the actual rubric ratio is
measured using full-episode `agent_s`, not inferred from model parameter counts.

## Controls and bounded development

| Preset | Purpose |
|---|---|
| `policy1` | Original released one-sample policy baseline |
| `unranked16` | Sample sixteen candidates, choose candidate zero, skip world-model ranking |
| `latent16` | Original released 16-candidate visual planner |
| `hybrid16` | Same proposals/dynamics with structured reranking |
| `zero_physics` | Zero-weight implementation control; baseline equivalence is tested locally |
| `weight025`, `weight100` | Bounded physical-weight screen around default 0.5 |
| `no_edge_geometry`, `no_release`, `no_motion`, `terminal_only` | Component ablations |
| `candidates8`, `horizon8` | Planning-compute tradeoffs |

For optional development, the notebook provides 12 scenes with sampler seeds
0,2,3 comparing baseline and weights 0.25/0.5/1.0. Run additional ablations only
as needed, recording every configuration and actual population. Lower counts or
horizons are explicit experimental presets, not hidden changes to the official
environment horizon or metric. Original policy1 and unranked16 use different
proposal batch sizes; the latter is the matched-size ranking control. Shared
scene/sampler seeds do not imply identical later observations/actions after two
controllers choose different actions.

Reject performance-ineligible configurations above 3x baseline mean agent_s on
the same GPU model/software/workers/shared inputs. The analysis reports an
observed eligible winner without altering the agent automatically. Keep baseline
behavior if modifications do not help. A noisy small development winner is not
an optimum or a held-out improvement.

## Evaluation and interruption handling

`experiments/physical_planning/benchmark.py` invokes the official module
`assignment.training.planning.evaluate` in a fresh subprocess. Changes to that
evaluator are limited to factory dispatch, optional per-episode journaling and
provenance, compact filenames, and two diagnostic counters. Scene selection,
task defaults, action/environment loop, termination, `summarize`, peak-placement
metric and original `agent_s` timing remain the course implementation. This
metric is peak connected placements; it is not the separate dense stable-height
verification score. Goal files are never edited.

The notebook's optional official phase requires all 300 supplied validation
scenes (start seed 100000, fixed val split) and sampler seeds 0,2,3. Each method
has 900 episodes. Reports include the actual evaluator JSONs and exact argv
behind each result. Published 1.27/1.41 values remain labeled as references;
small-pilot scores cannot replace official results. Training-track evidence
includes the earlier readout validation plus the new scoring/ranking comparisons.
Performance points require the separately announced held-out scenes/command,
not this validation phase or the repository's test split. The held-out command
must be followed when supplied; no held-out run is invented here.

The original benchmark journals store each completed official episode atomically with a content hash.
Resume rejects changed scenes, sampler seed, config, code, input weights/goals,
software versions, GPU model/topology, or worker count. Finished episode timing
and outcomes are preserved; partial episodes repeat. Parent/subprocess cleanup
terminates spawned workers when a run is interrupted. A local OS lock prevents
two evaluators writing the same run in one runtime. It does not coordinate
separate Colab VMs: use one active runtime per Drive run directory.

A browser disconnect can leave the job running. Reconnect and check its cell
before starting another copy. After an actual runtime termination, rerun from
the top with the same paths/settings/GPU model. Completed methods/episodes are
reused. A new GPU type or worker count needs a new `RUN_NAME` and a fresh matched
baseline. **The full300 notebook has the explicit GPU-flexible adapter and A100
reporting convention described above; it can keep its run name when GPU types
change.** Physical GPU identity/load may differ across same-model resumed VMs;
record and recheck timing if performance changes. Do not claim bitwise GPU
reproducibility across hardware/library changes.

Paired score intervals bootstrap scenes, averaging sampler seeds within each
scene. Raw journals, reports, configuration argv, model/source hashes and GPU
provenance remain available for auditing. Resumed `wall_s` covers only the latest
invocation; use original per-episode seconds/agent_s for throughput/compute.

## Local checks and boundaries

From `Project/`:

```bash
/opt/anaconda3/bin/python cis6280-final-project-main/experiments/physical_planning/test_physical.py
/opt/anaconda3/bin/python analysis/smoke_physical_planner.py
/opt/anaconda3/bin/python analysis/build_planning_notebook.py
```

The CPU smoke uses the actual released world model and trained head, but a small
untrained diffusion-forcing policy to test the interface, not the released
policy's performance. It verifies frozen model hashes, causal context, finite
actions, and structured score production. The local Mac environment lacks
MuJoCo/CUDA and cannot perform the live official evaluation. The notebook's
preflight is therefore required before measuring outcomes. Verification reports
are under `Project/outputs/planning-implementation/`.

Regenerate the bundle and notebook together after any runtime-source change.
The builder verifies the trained readout source against its returned Colab run.
It packages about 1 MB locally; large inputs are downloaded only by the user's
Colab execution, with persistent copies in Drive. No other raw shards are
processed as part of this work.
