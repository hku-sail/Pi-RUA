# Evaluation Setting

This page defines **Pi-RUA's standard evaluation setting**—independent of individual simulator installation guides—covering the primary benchmark matrix, observation and control constraints, paired-seed discipline, reporting metrics, and the full 294-task catalog auto-generated from `configs/tasksets/`.

---

<a id="1-evaluation-principles"></a>

## Evaluation Principles

Pi-RUA evaluates vision-language robot-use agents under a realistic, reproducible, cost-conscious protocol:

- **Zero Privileged Inputs**: Agents receive only calibrated RGB camera observations (monocular `ego` RGB on Habitat R2R-CE), measured robot proprioception (end-effector pose / joint state / gripper state), and natural-language task instructions. Ground-truth depth, simulator object poses, CAD assets, and task-verifier feedback are disabled.
- **Unified 1-Seed / 1-Init Paired Protocol (294 Episodes)**: To maximize task breadth while keeping frontier VLM API cost and wall-clock iteration time practical, the primary evaluation matrix runs **1 fixed seed or initial state per task** across five orthogonal benchmark sets (**294 episodes total**). Every compared model and harness ablation runs on the exact same `(task, seed/init)` pairs.
- **Recorded Evaluation Configuration**: `./exp plan` previews the resolved harness fingerprint. Launch freezes `resolved_harness.json` and selected prompt/skill assets; `effective_harness.json` records observed capabilities after session startup. The complete experiment configuration and package evidence are recorded separately. See [Reproducibility](reproducibility.md) for the hash boundary.
- **Reporting Standards**:
  - **Primary metrics**: Binary Success Rate (`SR`, %) per benchmark and per suite; for Habitat R2R-CE, also report `SPL` (Success weighted by Path Length) and `NE` (Navigation Error).
  - **Uncertainty**: State the sampling unit and method for any confidence interval. The current comparison command does not compute confidence intervals or paired significance tests; do not describe its shared-task macro score as such a test.
  - **Efficiency**: Report mean LLM calls, input/cached/output tokens, and wall-clock time per episode from `./exp traj` / `./exp compare`.
- **Scope Boundary**: Additional integrations (**LIBERO-Plus**, **CALVIN**, **ManiSkill 3**, **RoboDojo**, **RoboLab**) remain supported by `./exp env` and `pi_rua`, but are excluded from the primary 294-episode evaluation suite.

---

<a id="2-primary-evaluation-matrix-294-episodes"></a>

## Primary Evaluation Matrix (294 Episodes)

| Benchmark | Core capability | Taskset | Episodes |
| --- | --- | --- | ---: |
| **LIBERO** | Single-arm tabletop manipulation | `libero/all_40` | **40** |
| **LIBERO-PRO** | Instruction and layout generalization | `libero_pro/task_swap_80` | **80** |
| **RoboTwin 2.0** | Coordinated dual-arm manipulation | `robotwin/clean_50` | **50** |
| **RoboCasa** | Kitchen manipulation | `robocasa/atomic_24` | **24** |
| **Habitat R2R-CE** | Continuous indoor navigation | `r2r_ce/open_nav_100` | **100** |
| **Total** | | **5 primary tasksets** | **294** |

!!! tip "Fast development vs. full evaluation"
    For rapid prompt/harness iteration before running the full 294-episode matrix, use the stratified dev tasksets (`libero/baseline_12`, `libero_pro/perturbations_core`, `robotwin/clean_10`, `robocasa/atomic_core`, `r2r_ce/open_nav_10`).

---

<a id="5-metric-definitions-and-incomplete-runs"></a>

## Metric Definitions and Incomplete Runs

The current report implementation distinguishes planned jobs, valid outcomes, and invalid attempts. A job is one configured task/seed/repeat evaluation; retries do not create additional planned jobs.

| Output | Definition | Interpretation |
| --- | --- | --- |
| `success_rate_valid` in `./exp report` | `success / valid`, where valid means classification `success` or `task_failure` | Success conditional on an accepted evaluation outcome |
| `success_rate_planned` in `./exp report` | `success / planned` | Includes invalid and unresolved jobs in the denominator; may still change while a run is active |
| Overall and suite `success_rate` in `./exp compare` | `success / valid` within the selected records | Episode-weighted; tasks with more valid repeats contribute more |
| Shared-task `macro_success_rate` in `./exp compare` | Unweighted mean of per-task valid success rates, restricted to tasks with at least one valid outcome in every compared run | Task-weighted; neither benchmark-weighted nor a guarantee of identical seed/repeat coverage |

A zero denominator produces an unavailable rate, not zero success. Publish the numerator, denominator, invalid count, and unresolved count alongside each rate. Do not label an active or partially invalid run as a complete 294-episode evaluation merely because its recipe planned 294 jobs.

### Invalid Outcomes and Retries

Use recorded outcome classifications rather than inferring task failure from an exception or a timeout. A valid unsuccessful evaluation counts as `task_failure`; infrastructure failures can instead become invalid, blocked, interrupted, or require review. A timeout's treatment depends on its structured outcome. Explain exclusions and report both planned and valid rates when coverage differs.

For the dynamic scheduler, valid outcomes are terminal and are not automatically replayed. Eligible invalid attempts may be retried according to the configured retry policy and replay permission; the selected valid attempt supplies the job outcome. Conflicting valid outcomes require review. Retain the earlier attempts and disclose the retry policy, invalid-attempt count, and cost. This is not a best-of-N success protocol. Historical runs using the legacy scheduler can have different recovery behavior.

### Paired Comparisons

For exact paired comparisons, inspect the exported task/seed/repeat records and establish an identical accepted episode set explicitly. The comparison command's shared-task filter only checks task coverage. Document any remaining missing pairs instead of silently changing the evaluation set for each model.

<a id="6-scope-of-conclusions"></a>

## Scope of Conclusions

The primary one-seed tasksets prioritize coverage and iteration cost. They measure performance on the pinned episodes, not variation across initial states, simulator seeds, or repeated model samples. Repeating the same seed probes a different source of variability from sampling new initial states. Keep development tasksets separate from the final evaluation set when tuning prompts and policies.

For published comparisons, report per-benchmark results first. If combining benchmarks, declare whether the aggregate weights episodes, tasks, or benchmarks equally; the different taskset sizes make these different quantities. The CLI does not automatically construct a five-benchmark macro score.

Confidence intervals and paired inference are separate analysis work. Do not apply a binomial proportion interval directly to a mean of benchmark or task rates and present it as that mean's uncertainty. Record the analysis method, sampling unit, pairing, exclusions, and code with the results. See [Reproducibility and Sharing Results](reproducibility.md) for the supporting artifacts.

---

<a id="3-benchmark-settings-full-task-catalogs"></a>

## Benchmark Settings & Full Task Catalogs

All tables below are auto-generated directly from `configs/tasksets/*.yaml` at build time so the documentation never drifts from the runnable evaluation definitions.

<a id="31-libero-liberoall_40-40-episodes"></a>

### LIBERO (`libero/all_40` — 40 Episodes)

- **Design**: Four suites of 10 tasks each—**Spatial** (spatial relation disambiguation for a black bowl), **Object** (fine-grained object recognition into a basket), **Goal** (distinct manipulation goals in a shared scene), and **LIBERO-10 / Long** (two-subgoal long-horizon tasks).
- **Execution**: 7-DoF OSC pose control, dual `320×320` calibrated RGB cameras (`agentview`, `robot0_eye_in_hand`), `seed=0`, step limits `280` (Spatial/Object), `300` (Goal), and `520` (LIBERO-10).
- **Setup**: See [LIBERO Guide](benchmarks/libero.md).

??? info "Show all 40 LIBERO tasks (`configs/tasksets/libero/all_40.yaml`)"
    <!-- AUTO-GEN:TASKSET:libero/all_40 -->

---

<a id="32-libero-pro-libero_protask_swap_80-80-episodes"></a>

### LIBERO-PRO (`libero_pro/task_swap_80` — 80 Episodes)

- **Design**: Plug-in perturbation benchmark designed to separate genuine instruction grounding from trajectory memorization. Pi-RUA evaluates the two highest-signal perturbation axes across all four LIBERO suites:
  - **`Task` (`_task`)**: Same scene and initial layout, redirected to a different goal instruction.
  - **`Swap` (`_swap`)**: Same instruction, swapped object positions requiring a different physical motion.
- **Execution**: Fixed `init_state_index=0`, `seed=0`, `settle_steps=10`, step limits `220` (Spatial), `280` (Object), `300` (Goal), and `520` (LIBERO-10).
- **Setup**: See [LIBERO Guide](benchmarks/libero.md).

??? info "Show all 80 LIBERO-PRO Task & Swap variants (`configs/tasksets/libero_pro/task_swap_80.yaml`)"
    <!-- AUTO-GEN:TASKSET:libero_pro/task_swap_80 -->

---

<a id="33-robotwin-20-robotwinclean_50-50-episodes"></a>

### RoboTwin 2.0 (`robotwin/clean_50` — 50 Episodes)

- **Design**: All 50 dual-arm Aloha-AgileX tabletop tasks under `demo_clean` (`seen` instructions), spanning bimanual handover (`handover_*`), block/bowl stacking (`stack_*`), attribute ranking (`blocks_ranking_*`), tool use (`beat_block_hammer`, `press_stapler`, `stamp_seal`, `scan_object`), and articulated appliances (`open_laptop`, `open_microwave`).
- **Execution**: Three `320×240` RGB cameras (`head`, `left_wrist`, `right_wrist`), `max_steps=250`, 1 paired seed per task.
- **Seed Admissibility (`>= 100000`)**: Upstream RoboTwin 2.0 evaluation starts at `st_seed = 100000 * (1 + seed)` (separated from training seeds) and skips seeds rejected by the scripted expert check (`play_once()`). `configs/tasksets/robotwin/clean_50.yaml` pins every task to its first upstream-expert-admissible official seed (`>= 100000`) so all 50 tasks launch cleanly and all compared models share identical valid scenes.
- **Setup**: See [RoboTwin 2.0 Guide](benchmarks/robotwin.md).

??? info "Show all 50 RoboTwin 2.0 tasks (`configs/tasksets/robotwin/clean_50.yaml`)"
    <!-- AUTO-GEN:TASKSET:robotwin/clean_50 -->

---

<a id="34-robocasa-robocasaatomic_24-24-episodes"></a>

### RoboCasa (`robocasa/atomic_24` — 24 Episodes)

- **Design**: All 24 bundled deterministic RoboCasa atomic kitchen manipulation tasks spanning 10 kitchen layouts/styles and four skill groups: **Articulation** (`CloseDrawer`, `CloseElectricKettleLid`), **Pick & Place** (`PickPlaceCounterToCabinet`, `PickPlaceCounterToSink`), **Appliances** (`TurnOffSinkFaucet`, `TurnOnToaster`), and **Stove** (`TurnOffStove`, `TurnOnStove`).
- **Execution**: Native single-process `PandaOmron` arm-only `OSC_POSE` control (`full_6dof` default; optional `translation_only`), three MuJoCo EGL RGB views (`robot0_agentview_left`, `robot0_agentview_right`, `robot0_eye_in_hand`), 1 verified seed per task, step limits `300`–`800`.
- **Setup**: See [RoboCasa & CALVIN Guide](benchmarks/robocasa-calvin.md).

??? info "Show all 24 RoboCasa atomic tasks (`configs/tasksets/robocasa/atomic_24.yaml`)"
    <!-- AUTO-GEN:TASKSET:robocasa/atomic_24 -->

---

<a id="35-habitat-vln-r2r-ce-r2r_ceopen_nav_100-100-episodes"></a>

### Habitat VLN · R2R-CE (`r2r_ce/open_nav_100` — 100 Episodes)

- **Design**: Fixed `OpenNav-100` (`rand100`) manifest of 100 official episodes from `R2R-CE val_unseen` across 10 completely unseen Matterport3D indoor houses.
- **Execution**: Headless Habitat-Sim with monocular `ego` RGB and discrete `NavigationTools` (`observe`, `step`). An episode succeeds when the agent stops within 3 m of the goal; report `SR`, `SPL`, and `NE`.
- **Setup**: See [Habitat VLN Guide](benchmarks/habitat.md).

??? info "Show all 100 Habitat R2R-CE episode IDs (`configs/tasksets/r2r_ce/open_nav_100.yaml`)"
    <!-- AUTO-GEN:TASKSET:r2r_ce/open_nav_100 -->

---

<a id="4-running-comparing-evaluations"></a>

## Running & Comparing Evaluations

Select any primary taskset in an experiment YAML under `configs/experiments/` (see [Batch Experiments & Scheduling](experiments.md)), validate offline, and launch:

```bash
# Dry-run plan (validates taskset expansion, harness schema, and harness_sha256)
./exp plan configs/experiments/<benchmark>/<recipe>.yaml

# Launch in background with dynamic GPU scheduling
./exp launch configs/experiments/<benchmark>/<recipe>.yaml --bg

# Compare paired runs and inspect trajectories
./exp compare <run_a> <run_b>
./exp dashboard --port 8768
```
