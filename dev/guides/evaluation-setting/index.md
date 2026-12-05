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
    **Taskset**: `libero/all_40` · **Benchmark**: `libero` · **Tasks**: `40`

    _All 40 official LIBERO tasks across Spatial, Object, Goal, and LIBERO-10 (1 init state / seed per task, 40 episodes total)_

    | # | Task ID | Suite | Task Name | Seed / Init | Max Steps |
    | --- | --- | --- | --- | --- | --- |
    | 1 | `libero-spatial-0` | `libero_spatial` | `pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate` | `0` | `280` |
    | 2 | `libero-spatial-1` | `libero_spatial` | `pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate` | `0` | `280` |
    | 3 | `libero-spatial-2` | `libero_spatial` | `pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate` | `0` | `280` |
    | 4 | `libero-spatial-3` | `libero_spatial` | `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate` | `0` | `280` |
    | 5 | `libero-spatial-4` | `libero_spatial` | `pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate` | `0` | `280` |
    | 6 | `libero-spatial-5` | `libero_spatial` | `pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate` | `0` | `280` |
    | 7 | `libero-spatial-6` | `libero_spatial` | `pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate` | `0` | `280` |
    | 8 | `libero-spatial-7` | `libero_spatial` | `pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate` | `0` | `280` |
    | 9 | `libero-spatial-8` | `libero_spatial` | `pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate` | `0` | `280` |
    | 10 | `libero-spatial-9` | `libero_spatial` | `pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate` | `0` | `280` |
    | 11 | `libero-object-0` | `libero_object` | `pick_up_the_alphabet_soup_and_place_it_in_the_basket` | `0` | `280` |
    | 12 | `libero-object-1` | `libero_object` | `pick_up_the_cream_cheese_and_place_it_in_the_basket` | `0` | `280` |
    | 13 | `libero-object-2` | `libero_object` | `pick_up_the_salad_dressing_and_place_it_in_the_basket` | `0` | `280` |
    | 14 | `libero-object-3` | `libero_object` | `pick_up_the_bbq_sauce_and_place_it_in_the_basket` | `0` | `280` |
    | 15 | `libero-object-4` | `libero_object` | `pick_up_the_ketchup_and_place_it_in_the_basket` | `0` | `280` |
    | 16 | `libero-object-5` | `libero_object` | `pick_up_the_tomato_sauce_and_place_it_in_the_basket` | `0` | `280` |
    | 17 | `libero-object-6` | `libero_object` | `pick_up_the_butter_and_place_it_in_the_basket` | `0` | `280` |
    | 18 | `libero-object-7` | `libero_object` | `pick_up_the_milk_and_place_it_in_the_basket` | `0` | `280` |
    | 19 | `libero-object-8` | `libero_object` | `pick_up_the_chocolate_pudding_and_place_it_in_the_basket` | `0` | `280` |
    | 20 | `libero-object-9` | `libero_object` | `pick_up_the_orange_juice_and_place_it_in_the_basket` | `0` | `280` |
    | 21 | `libero-goal-0` | `libero_goal` | `open_the_middle_drawer_of_the_cabinet` | `0` | `300` |
    | 22 | `libero-goal-1` | `libero_goal` | `put_the_bowl_on_the_stove` | `0` | `300` |
    | 23 | `libero-goal-2` | `libero_goal` | `put_the_wine_bottle_on_top_of_the_cabinet` | `0` | `300` |
    | 24 | `libero-goal-3` | `libero_goal` | `open_the_top_drawer_and_put_the_bowl_inside` | `0` | `300` |
    | 25 | `libero-goal-4` | `libero_goal` | `put_the_bowl_on_top_of_the_cabinet` | `0` | `300` |
    | 26 | `libero-goal-5` | `libero_goal` | `push_the_plate_to_the_front_of_the_stove` | `0` | `300` |
    | 27 | `libero-goal-6` | `libero_goal` | `put_the_cream_cheese_in_the_bowl` | `0` | `300` |
    | 28 | `libero-goal-7` | `libero_goal` | `turn_on_the_stove` | `0` | `300` |
    | 29 | `libero-goal-8` | `libero_goal` | `put_the_bowl_on_the_plate` | `0` | `300` |
    | 30 | `libero-goal-9` | `libero_goal` | `put_the_wine_bottle_on_the_rack` | `0` | `300` |
    | 31 | `libero-10-0` | `libero_10` | `LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket` | `0` | `520` |
    | 32 | `libero-10-1` | `libero_10` | `LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket` | `0` | `520` |
    | 33 | `libero-10-2` | `libero_10` | `KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it` | `0` | `520` |
    | 34 | `libero-10-3` | `libero_10` | `KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it` | `0` | `520` |
    | 35 | `libero-10-4` | `libero_10` | `LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate` | `0` | `520` |
    | 36 | `libero-10-5` | `libero_10` | `STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy` | `0` | `520` |
    | 37 | `libero-10-6` | `libero_10` | `LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate` | `0` | `520` |
    | 38 | `libero-10-7` | `libero_10` | `LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket` | `0` | `520` |
    | 39 | `libero-10-8` | `libero_10` | `KITCHEN_SCENE8_put_both_moka_pots_on_the_stove` | `0` | `520` |
    | 40 | `libero-10-9` | `libero_10` | `KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it` | `0` | `520` |

---

<a id="32-libero-pro-libero_protask_swap_80-80-episodes"></a>

### LIBERO-PRO (`libero_pro/task_swap_80` — 80 Episodes)

- **Design**: Plug-in perturbation benchmark designed to separate genuine instruction grounding from trajectory memorization. Pi-RUA evaluates the two highest-signal perturbation axes across all four LIBERO suites:
  - **`Task` (`_task`)**: Same scene and initial layout, redirected to a different goal instruction.
  - **`Swap` (`_swap`)**: Same instruction, swapped object positions requiring a different physical motion.
- **Execution**: Fixed `init_state_index=0`, `seed=0`, `settle_steps=10`, step limits `220` (Spatial), `280` (Object), `300` (Goal), and `520` (LIBERO-10).
- **Setup**: See [LIBERO Guide](benchmarks/libero.md).

??? info "Show all 80 LIBERO-PRO Task & Swap variants (`configs/tasksets/libero_pro/task_swap_80.yaml`)"
    **Taskset**: `libero_pro/task_swap_80` · **Benchmark**: `libero_pro` · **Tasks**: `80`

    _All 80 LIBERO-PRO Task (_task) and Swap (_swap) perturbation variants across Spatial, Object, Goal, and LIBERO-10 (1 init state per variant)_

    | # | Task ID | Suite | Axis | Task Name | Seed / Init | Max Steps |
    | --- | --- | --- | --- | --- | --- | --- |
    | 1 | `lpro_spatial_task_0` | `libero_spatial_task` | `task` | `pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 2 | `lpro_spatial_task_1` | `libero_spatial_task` | `task` | `pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 3 | `lpro_spatial_task_2` | `libero_spatial_task` | `task` | `pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 4 | `lpro_spatial_task_3` | `libero_spatial_task` | `task` | `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 5 | `lpro_spatial_task_4` | `libero_spatial_task` | `task` | `pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 6 | `lpro_spatial_task_5` | `libero_spatial_task` | `task` | `pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 7 | `lpro_spatial_task_6` | `libero_spatial_task` | `task` | `pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 8 | `lpro_spatial_task_7` | `libero_spatial_task` | `task` | `pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 9 | `lpro_spatial_task_8` | `libero_spatial_task` | `task` | `pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 10 | `lpro_spatial_task_9` | `libero_spatial_task` | `task` | `pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 11 | `lpro_spatial_swap_0` | `libero_spatial_swap` | `swap` | `pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 12 | `lpro_spatial_swap_1` | `libero_spatial_swap` | `swap` | `pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 13 | `lpro_spatial_swap_2` | `libero_spatial_swap` | `swap` | `pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 14 | `lpro_spatial_swap_3` | `libero_spatial_swap` | `swap` | `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 15 | `lpro_spatial_swap_4` | `libero_spatial_swap` | `swap` | `pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 16 | `lpro_spatial_swap_5` | `libero_spatial_swap` | `swap` | `pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 17 | `lpro_spatial_swap_6` | `libero_spatial_swap` | `swap` | `pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 18 | `lpro_spatial_swap_7` | `libero_spatial_swap` | `swap` | `pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 19 | `lpro_spatial_swap_8` | `libero_spatial_swap` | `swap` | `pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 20 | `lpro_spatial_swap_9` | `libero_spatial_swap` | `swap` | `pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate` | `init=0, seed=0` | `220` |
    | 21 | `lpro_object_task_0` | `libero_object_task` | `task` | `pick_up_the_alphabet_soup_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 22 | `lpro_object_task_1` | `libero_object_task` | `task` | `pick_up_the_cream_cheese_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 23 | `lpro_object_task_2` | `libero_object_task` | `task` | `pick_up_the_salad_dressing_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 24 | `lpro_object_task_3` | `libero_object_task` | `task` | `pick_up_the_bbq_sauce_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 25 | `lpro_object_task_4` | `libero_object_task` | `task` | `pick_up_the_ketchup_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 26 | `lpro_object_task_5` | `libero_object_task` | `task` | `pick_up_the_tomato_sauce_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 27 | `lpro_object_task_6` | `libero_object_task` | `task` | `pick_up_the_butter_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 28 | `lpro_object_task_7` | `libero_object_task` | `task` | `pick_up_the_milk_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 29 | `lpro_object_task_8` | `libero_object_task` | `task` | `pick_up_the_chocolate_pudding_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 30 | `lpro_object_task_9` | `libero_object_task` | `task` | `pick_up_the_orange_juice_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 31 | `lpro_object_swap_0` | `libero_object_swap` | `swap` | `pick_up_the_alphabet_soup_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 32 | `lpro_object_swap_1` | `libero_object_swap` | `swap` | `pick_up_the_cream_cheese_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 33 | `lpro_object_swap_2` | `libero_object_swap` | `swap` | `pick_up_the_salad_dressing_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 34 | `lpro_object_swap_3` | `libero_object_swap` | `swap` | `pick_up_the_bbq_sauce_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 35 | `lpro_object_swap_4` | `libero_object_swap` | `swap` | `pick_up_the_ketchup_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 36 | `lpro_object_swap_5` | `libero_object_swap` | `swap` | `pick_up_the_tomato_sauce_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 37 | `lpro_object_swap_6` | `libero_object_swap` | `swap` | `pick_up_the_butter_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 38 | `lpro_object_swap_7` | `libero_object_swap` | `swap` | `pick_up_the_milk_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 39 | `lpro_object_swap_8` | `libero_object_swap` | `swap` | `pick_up_the_chocolate_pudding_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 40 | `lpro_object_swap_9` | `libero_object_swap` | `swap` | `pick_up_the_orange_juice_and_place_it_in_the_basket` | `init=0, seed=0` | `280` |
    | 41 | `lpro_goal_task_0` | `libero_goal_task` | `task` | `open_the_middle_drawer_of_the_cabinet` | `init=0, seed=0` | `300` |
    | 42 | `lpro_goal_task_1` | `libero_goal_task` | `task` | `put_the_bowl_on_the_stove` | `init=0, seed=0` | `300` |
    | 43 | `lpro_goal_task_2` | `libero_goal_task` | `task` | `put_the_wine_bottle_on_top_of_the_cabinet` | `init=0, seed=0` | `300` |
    | 44 | `lpro_goal_task_3` | `libero_goal_task` | `task` | `open_the_top_drawer_and_put_the_bowl_inside` | `init=0, seed=0` | `300` |
    | 45 | `lpro_goal_task_4` | `libero_goal_task` | `task` | `put_the_bowl_on_top_of_the_cabinet` | `init=0, seed=0` | `300` |
    | 46 | `lpro_goal_task_5` | `libero_goal_task` | `task` | `push_the_plate_to_the_front_of_the_stove` | `init=0, seed=0` | `300` |
    | 47 | `lpro_goal_task_6` | `libero_goal_task` | `task` | `put_the_cream_cheese_in_the_bowl` | `init=0, seed=0` | `300` |
    | 48 | `lpro_goal_task_7` | `libero_goal_task` | `task` | `turn_on_the_stove` | `init=0, seed=0` | `300` |
    | 49 | `lpro_goal_task_8` | `libero_goal_task` | `task` | `put_the_bowl_on_the_plate` | `init=0, seed=0` | `300` |
    | 50 | `lpro_goal_task_9` | `libero_goal_task` | `task` | `put_the_wine_bottle_on_the_rack` | `init=0, seed=0` | `300` |
    | 51 | `lpro_goal_swap_0` | `libero_goal_swap` | `swap` | `open_the_middle_drawer_of_the_cabinet` | `init=0, seed=0` | `300` |
    | 52 | `lpro_goal_swap_1` | `libero_goal_swap` | `swap` | `put_the_bowl_on_the_stove` | `init=0, seed=0` | `300` |
    | 53 | `lpro_goal_swap_2` | `libero_goal_swap` | `swap` | `put_the_wine_bottle_on_top_of_the_cabinet` | `init=0, seed=0` | `300` |
    | 54 | `lpro_goal_swap_3` | `libero_goal_swap` | `swap` | `open_the_top_drawer_and_put_the_bowl_inside` | `init=0, seed=0` | `300` |
    | 55 | `lpro_goal_swap_4` | `libero_goal_swap` | `swap` | `put_the_bowl_on_top_of_the_cabinet` | `init=0, seed=0` | `300` |
    | 56 | `lpro_goal_swap_5` | `libero_goal_swap` | `swap` | `push_the_plate_to_the_front_of_the_stove` | `init=0, seed=0` | `300` |
    | 57 | `lpro_goal_swap_6` | `libero_goal_swap` | `swap` | `put_the_cream_cheese_in_the_bowl` | `init=0, seed=0` | `300` |
    | 58 | `lpro_goal_swap_7` | `libero_goal_swap` | `swap` | `turn_on_the_stove` | `init=0, seed=0` | `300` |
    | 59 | `lpro_goal_swap_8` | `libero_goal_swap` | `swap` | `put_the_bowl_on_the_plate` | `init=0, seed=0` | `300` |
    | 60 | `lpro_goal_swap_9` | `libero_goal_swap` | `swap` | `put_the_wine_bottle_on_the_rack` | `init=0, seed=0` | `300` |
    | 61 | `lpro_10_task_0` | `libero_10_task` | `task` | `LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket` | `init=0, seed=0` | `520` |
    | 62 | `lpro_10_task_1` | `libero_10_task` | `task` | `LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket` | `init=0, seed=0` | `520` |
    | 63 | `lpro_10_task_2` | `libero_10_task` | `task` | `KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it` | `init=0, seed=0` | `520` |
    | 64 | `lpro_10_task_3` | `libero_10_task` | `task` | `KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it` | `init=0, seed=0` | `520` |
    | 65 | `lpro_10_task_4` | `libero_10_task` | `task` | `LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate` | `init=0, seed=0` | `520` |
    | 66 | `lpro_10_task_5` | `libero_10_task` | `task` | `STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy` | `init=0, seed=0` | `520` |
    | 67 | `lpro_10_task_6` | `libero_10_task` | `task` | `LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate` | `init=0, seed=0` | `520` |
    | 68 | `lpro_10_task_7` | `libero_10_task` | `task` | `LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket` | `init=0, seed=0` | `520` |
    | 69 | `lpro_10_task_8` | `libero_10_task` | `task` | `KITCHEN_SCENE8_put_both_moka_pots_on_the_stove` | `init=0, seed=0` | `520` |
    | 70 | `lpro_10_task_9` | `libero_10_task` | `task` | `KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it` | `init=0, seed=0` | `520` |
    | 71 | `lpro_10_swap_0` | `libero_10_swap` | `swap` | `LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket` | `init=0, seed=0` | `520` |
    | 72 | `lpro_10_swap_1` | `libero_10_swap` | `swap` | `LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket` | `init=0, seed=0` | `520` |
    | 73 | `lpro_10_swap_2` | `libero_10_swap` | `swap` | `KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it` | `init=0, seed=0` | `520` |
    | 74 | `lpro_10_swap_3` | `libero_10_swap` | `swap` | `KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it` | `init=0, seed=0` | `520` |
    | 75 | `lpro_10_swap_4` | `libero_10_swap` | `swap` | `LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate` | `init=0, seed=0` | `520` |
    | 76 | `lpro_10_swap_5` | `libero_10_swap` | `swap` | `STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy` | `init=0, seed=0` | `520` |
    | 77 | `lpro_10_swap_6` | `libero_10_swap` | `swap` | `LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate` | `init=0, seed=0` | `520` |
    | 78 | `lpro_10_swap_7` | `libero_10_swap` | `swap` | `LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket` | `init=0, seed=0` | `520` |
    | 79 | `lpro_10_swap_8` | `libero_10_swap` | `swap` | `KITCHEN_SCENE8_put_both_moka_pots_on_the_stove` | `init=0, seed=0` | `520` |
    | 80 | `lpro_10_swap_9` | `libero_10_swap` | `swap` | `KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it` | `init=0, seed=0` | `520` |

---

<a id="33-robotwin-20-robotwinclean_50-50-episodes"></a>

### RoboTwin 2.0 (`robotwin/clean_50` — 50 Episodes)

- **Design**: All 50 dual-arm Aloha-AgileX tabletop tasks under `demo_clean` (`seen` instructions), spanning bimanual handover (`handover_*`), block/bowl stacking (`stack_*`), attribute ranking (`blocks_ranking_*`), tool use (`beat_block_hammer`, `press_stapler`, `stamp_seal`, `scan_object`), and articulated appliances (`open_laptop`, `open_microwave`).
- **Execution**: Three `320×240` RGB cameras (`head`, `left_wrist`, `right_wrist`), `max_steps=250`, 1 paired seed per task.
- **Seed Admissibility (`>= 100000`)**: Upstream RoboTwin 2.0 evaluation starts at `st_seed = 100000 * (1 + seed)` (separated from training seeds) and skips seeds rejected by the scripted expert check (`play_once()`). `configs/tasksets/robotwin/clean_50.yaml` pins every task to its first upstream-expert-admissible official seed (`>= 100000`) so all 50 tasks launch cleanly and all compared models share identical valid scenes.
- **Setup**: See [RoboTwin 2.0 Guide](benchmarks/robotwin.md).

??? info "Show all 50 RoboTwin 2.0 tasks (`configs/tasksets/robotwin/clean_50.yaml`)"
    **Taskset**: `robotwin/clean_50` · **Benchmark**: `robotwin` · **Tasks**: `50`

    _All 50 RoboTwin 2.0 demo_clean dual-arm tasks, 1 verified official eval seed (>=100000) per task_

    | # | Task ID | Suite | Seed / Init | Max Steps |
    | --- | --- | --- | --- | --- |
    | 1 | `adjust_bottle` | `dual_arm_clean` | `100001` | `250` |
    | 2 | `beat_block_hammer` | `dual_arm_clean` | `100000` | `250` |
    | 3 | `blocks_ranking_rgb` | `dual_arm_clean` | `100000` | `250` |
    | 4 | `blocks_ranking_size` | `dual_arm_clean` | `100000` | `250` |
    | 5 | `click_alarmclock` | `dual_arm_clean` | `100000` | `250` |
    | 6 | `click_bell` | `dual_arm_clean` | `100000` | `250` |
    | 7 | `dump_bin_bigbin` | `dual_arm_clean` | `100001` | `250` |
    | 8 | `grab_roller` | `dual_arm_clean` | `100000` | `250` |
    | 9 | `handover_block` | `dual_arm_clean` | `100000` | `250` |
    | 10 | `handover_mic` | `dual_arm_clean` | `100000` | `250` |
    | 11 | `hanging_mug` | `dual_arm_clean` | `100000` | `250` |
    | 12 | `lift_pot` | `dual_arm_clean` | `100000` | `250` |
    | 13 | `move_can_pot` | `dual_arm_clean` | `100000` | `250` |
    | 14 | `move_pillbottle_pad` | `dual_arm_clean` | `100002` | `250` |
    | 15 | `move_playingcard_away` | `dual_arm_clean` | `100000` | `250` |
    | 16 | `move_stapler_pad` | `dual_arm_clean` | `100000` | `250` |
    | 17 | `open_laptop` | `dual_arm_clean` | `100000` | `250` |
    | 18 | `open_microwave` | `dual_arm_clean` | `100000` | `250` |
    | 19 | `pick_diverse_bottles` | `dual_arm_clean` | `100000` | `250` |
    | 20 | `pick_dual_bottles` | `dual_arm_clean` | `100000` | `250` |
    | 21 | `place_a2b_left` | `dual_arm_clean` | `100000` | `250` |
    | 22 | `place_a2b_right` | `dual_arm_clean` | `100000` | `250` |
    | 23 | `place_bread_basket` | `dual_arm_clean` | `100000` | `250` |
    | 24 | `place_bread_skillet` | `dual_arm_clean` | `100004` | `250` |
    | 25 | `place_burger_fries` | `dual_arm_clean` | `100000` | `250` |
    | 26 | `place_can_basket` | `dual_arm_clean` | `100000` | `250` |
    | 27 | `place_cans_plasticbox` | `dual_arm_clean` | `100000` | `250` |
    | 28 | `place_container_plate` | `dual_arm_clean` | `100000` | `250` |
    | 29 | `place_dual_shoes` | `dual_arm_clean` | `100001` | `250` |
    | 30 | `place_empty_cup` | `dual_arm_clean` | `100000` | `250` |
    | 31 | `place_fan` | `dual_arm_clean` | `100002` | `250` |
    | 32 | `place_mouse_pad` | `dual_arm_clean` | `100000` | `250` |
    | 33 | `place_object_basket` | `dual_arm_clean` | `100000` | `250` |
    | 34 | `place_object_scale` | `dual_arm_clean` | `100000` | `250` |
    | 35 | `place_object_stand` | `dual_arm_clean` | `100000` | `250` |
    | 36 | `place_phone_stand` | `dual_arm_clean` | `100000` | `250` |
    | 37 | `place_shoe` | `dual_arm_clean` | `100000` | `250` |
    | 38 | `press_stapler` | `dual_arm_clean` | `100000` | `250` |
    | 39 | `put_bottles_dustbin` | `dual_arm_clean` | `100000` | `250` |
    | 40 | `put_object_cabinet` | `dual_arm_clean` | `100044` | `250` |
    | 41 | `rotate_qrcode` | `dual_arm_clean` | `100000` | `250` |
    | 42 | `scan_object` | `dual_arm_clean` | `100006` | `250` |
    | 43 | `shake_bottle` | `dual_arm_clean` | `100000` | `250` |
    | 44 | `shake_bottle_horizontally` | `dual_arm_clean` | `100000` | `250` |
    | 45 | `stack_blocks_three` | `dual_arm_clean` | `100000` | `250` |
    | 46 | `stack_blocks_two` | `dual_arm_clean` | `100000` | `250` |
    | 47 | `stack_bowls_three` | `dual_arm_clean` | `100000` | `250` |
    | 48 | `stack_bowls_two` | `dual_arm_clean` | `100000` | `250` |
    | 49 | `stamp_seal` | `dual_arm_clean` | `100000` | `250` |
    | 50 | `turn_switch` | `dual_arm_clean` | `100000` | `250` |

---

<a id="34-robocasa-robocasaatomic_24-24-episodes"></a>

### RoboCasa (`robocasa/atomic_24` — 24 Episodes)

- **Design**: All 24 bundled deterministic RoboCasa atomic kitchen manipulation tasks spanning 10 kitchen layouts/styles and four skill groups: **Articulation** (`CloseDrawer`, `CloseElectricKettleLid`), **Pick & Place** (`PickPlaceCounterToCabinet`, `PickPlaceCounterToSink`), **Appliances** (`TurnOffSinkFaucet`, `TurnOnToaster`), and **Stove** (`TurnOffStove`, `TurnOnStove`).
- **Execution**: Native single-process `PandaOmron` arm-only `OSC_POSE` control (`full_6dof` default; optional `translation_only`), three MuJoCo EGL RGB views (`robot0_agentview_left`, `robot0_agentview_right`, `robot0_eye_in_hand`), 1 verified seed per task, step limits `300`–`800`.
- **Setup**: See [RoboCasa & CALVIN Guide](benchmarks/robocasa-calvin.md).

??? info "Show all 24 RoboCasa atomic tasks (`configs/tasksets/robocasa/atomic_24.yaml`)"
    **Taskset**: `robocasa/atomic_24` · **Benchmark**: `robocasa` · **Tasks**: `24`

    _All 24 RoboUse-bundled RoboCasa atomic kitchen manipulation tasks (1 verified seed per task, 24 episodes total)_

    | # | Task ID | Suite | Task Name | Seed / Init | Max Steps |
    | --- | --- | --- | --- | --- | --- |
    | 1 | `robocasa-close-drawer-kitchen2` | `robocasa_articulation` | `CloseDrawer (kitchen 2)` | `0` | `400` |
    | 2 | `robocasa-close-drawer-kitchen7` | `robocasa_articulation` | `CloseDrawer (kitchen 7)` | `1` | `400` |
    | 3 | `robocasa-close-drawer-kitchen10` | `robocasa_articulation` | `CloseDrawer (kitchen 10)` | `4` | `400` |
    | 4 | `robocasa-close-kettle-lid-kitchen1` | `robocasa_articulation` | `CloseElectricKettleLid (kitchen 1)` | `0` | `400` |
    | 5 | `robocasa-close-kettle-lid-kitchen6` | `robocasa_articulation` | `CloseElectricKettleLid (kitchen 6)` | `0` | `400` |
    | 6 | `robocasa-close-kettle-lid-kitchen10` | `robocasa_articulation` | `CloseElectricKettleLid (kitchen 10)` | `0` | `400` |
    | 7 | `robocasa-pick-place-counter-to-cabinet-kitchen3` | `robocasa_pnp` | `PickPlaceCounterToCabinet (kitchen 3)` | `1` | `800` |
    | 8 | `robocasa-pick-place-counter-to-cabinet-kitchen8` | `robocasa_pnp` | `PickPlaceCounterToCabinet (kitchen 8)` | `1` | `800` |
    | 9 | `robocasa-pick-place-counter-to-cabinet-kitchen9` | `robocasa_pnp` | `PickPlaceCounterToCabinet (kitchen 9)` | `0` | `800` |
    | 10 | `robocasa-pick-place-counter-to-sink` | `robocasa_pnp` | `PickPlaceCounterToSink (kitchen 1)` | `2` | `800` |
    | 11 | `robocasa-pick-place-counter-to-sink-kitchen2` | `robocasa_pnp` | `PickPlaceCounterToSink (kitchen 2)` | `0` | `800` |
    | 12 | `robocasa-pick-place-counter-to-sink-kitchen2b` | `robocasa_pnp` | `PickPlaceCounterToSink (kitchen 2b)` | `2` | `800` |
    | 13 | `robocasa-pick-place-counter-to-sink-kitchen3` | `robocasa_pnp` | `PickPlaceCounterToSink (kitchen 3)` | `6` | `800` |
    | 14 | `robocasa-pick-place-counter-to-sink-kitchen4` | `robocasa_pnp` | `PickPlaceCounterToSink (kitchen 4)` | `0` | `800` |
    | 15 | `robocasa-pick-place-counter-to-sink-kitchen5` | `robocasa_pnp` | `PickPlaceCounterToSink (kitchen 5)` | `0` | `800` |
    | 16 | `robocasa-pick-place-counter-to-sink-kitchen6` | `robocasa_pnp` | `PickPlaceCounterToSink (kitchen 6)` | `0` | `800` |
    | 17 | `robocasa-turn-off-faucet-kitchen2` | `robocasa_appliance` | `TurnOffSinkFaucet (kitchen 2)` | `0` | `400` |
    | 18 | `robocasa-turn-off-faucet-kitchen9` | `robocasa_appliance` | `TurnOffSinkFaucet (kitchen 9)` | `0` | `400` |
    | 19 | `robocasa-turn-on-toaster-kitchen7` | `robocasa_appliance` | `TurnOnToaster (kitchen 7)` | `0` | `300` |
    | 20 | `robocasa-turn-on-toaster-kitchen8` | `robocasa_appliance` | `TurnOnToaster (kitchen 8)` | `0` | `300` |
    | 21 | `robocasa-turn-off-stove-kitchen2` | `robocasa_stove` | `TurnOffStove (kitchen 2)` | `0` | `500` |
    | 22 | `robocasa-turn-off-stove-kitchen9` | `robocasa_stove` | `TurnOffStove (kitchen 9)` | `0` | `500` |
    | 23 | `robocasa-turn-on-stove-kitchen2` | `robocasa_stove` | `TurnOnStove (kitchen 2)` | `1` | `500` |
    | 24 | `robocasa-turn-on-stove-kitchen7` | `robocasa_stove` | `TurnOnStove (kitchen 7)` | `1` | `500` |

---

<a id="35-habitat-vln-r2r-ce-r2r_ceopen_nav_100-100-episodes"></a>

### Habitat VLN · R2R-CE (`r2r_ce/open_nav_100` — 100 Episodes)

- **Design**: Fixed `OpenNav-100` (`rand100`) manifest of 100 official episodes from `R2R-CE val_unseen` across 10 completely unseen Matterport3D indoor houses.
- **Execution**: Headless Habitat-Sim with monocular `ego` RGB and discrete `NavigationTools` (`observe`, `step`). An episode succeeds when the agent stops within 3 m of the goal; report `SR`, `SPL`, and `NE`.
- **Setup**: See [Habitat VLN Guide](benchmarks/habitat.md).

??? info "Show all 100 Habitat R2R-CE episode IDs (`configs/tasksets/r2r_ce/open_nav_100.yaml`)"
    **Taskset**: `r2r_ce/open_nav_100` · **Benchmark**: `r2r_ce` · **Tasks**: `100`

    _Full 100 official episode IDs in the fixed OpenNav-100 (rand100) manifest across 10 MP3D val_unseen scenes_

    | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | `7` | `11` | `13` | `40` | `42` | `52` | `70` | `94` | `116` | `140` |
    | `150` | `156` | `166` | `171` | `176` | `181` | `187` | `190` | `191` | `207` |
    | `218` | `226` | `232` | `244` | `247` | `259` | `265` | `275` | `308` | `312` |
    | `321` | `330` | `338` | `348` | `362` | `371` | `377` | `387` | `403` | `411` |
    | `423` | `432` | `439` | `447` | `454` | `461` | `469` | `479` | `513` | `516` |
    | `526` | `531` | `546` | `550` | `559` | `568` | `576` | `586` | `602` | `609` |
    | `620` | `643` | `655` | `670` | `677` | `698` | `705` | `715` | `721` | `739` |
    | `743` | `748` | `755` | `765` | `781` | `787` | `804` | `810` | `821` | `824` |
    | `842` | `1051` | `1056` | `1061` | `1071` | `1077` | `1084` | `1085` | `1087` | `1092` |
    | `1106` | `1117` | `1133` | `1139` | `1142` | `1148` | `1284` | `1301` | `1307` | `1406` |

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
