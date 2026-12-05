# i2rt Troubleshooting & Validation

Locate the failure layer first: model request, tool arguments, geometry, execution or media. Preserve the run ID, complete error, request/tool arguments and control receipt. The final page message alone cannot establish whether an arm moved.

## Symptoms and evidence

| Symptom | Inspect | Response |
| --- | --- | --- |
| Missing private configuration paths | Panel JSON and wrapper variables | Fill station values from [setup](station-setup.md); do not let empty paths resolve to the working directory |
| TCP/controller, model/hash or contract mismatch | URDF, TCP, native configuration and service/bridge contract pins | Restore matching assets or deliberately re-export and validate; retain consistency checks |
| Missing camera or changed USB/CAN mapping | Camera serials, USB link and CAN adapter serials/interfaces | Recheck serial mappings instead of assuming stable interface numbers |
| Model treats calibration as unavailable for motion | Run Environment, capture metadata and operational_validation | An archive may retain a candidate filename; operational permission follows validation bound to its hash. Fix publication metadata, not prompts claiming validation |
| Multiview locate disagreement | Same physical feature, [row,col], snapshot, resolution/intrinsics and capture-time wrist joints/extrinsics | Separate point-selection errors from geometry; low reprojection residual alone does not prove correspondence |
| Preview passes but move fails | Same move arguments, state_version, measured start, failed waypoint and contract | Preview assumes ideal tracking; execution replans from feedback. Inspect the failing segment |
| Slow movement | Published rates, shared move segmentation/profile, joint_chunks duration and settling window | 0.5 rad/s is a cap, not constant speed. Separate IK computation, motion time and settling |
| Motors still enabled after task end | Task and hardware state separately | Normal finish requests stop-to-hold without Home. Operator decides Home or disable |
| Pause not immediate | Pausing state, pending response or bounded action | Wait for accepted work to drain; Pause is not an immediate stop |
| 502/503 or no new tokens | Request status, wait time, upstream response body | Provider errors are unrelated to IK; use explicit retry/linked continuation without replaying unknown actions |
| HTTP 413 | Actual image MIME, accumulated history and image_format | New sessions use JPEG; old history and many images can still exceed request limits |
| H.264 preparation never completes | Originals, transcode errors, free space, ffmpeg and frame index | Inspect playback status; conversation and video load independently |
| points.findLastIndex is not a function | Deployed browser assets | Current replay avoids that API. Refresh correct assets; episode size does not explain a missing method |
| Trace/conversation fails after upstream update | Static-resource responses and module imports | Serve current `/static/trace` and `/static/shared` before the panel's generic `/static` mount; use canonical imports |
| Only high-level summaries visible | Conversation, request details and original exchanges | Different views have different granularity; raw persisted requests are authoritative |

## IK classifications

These codes describe local search and constraint checks, not proof of global unreachability. Speed parameters time-parameterize solved trajectories; they do not fix geometry residuals or joint boundaries.

| Error | Meaning | Evidence |
| --- | --- | --- |
| `IK_STEP_LIMIT` | A residual-valid candidate exceeds this waypoint's joint-change bound | required_joint_delta_rad, max_joint_delta_rad, exceeded_joints |
| `IK_JOINT_BOUNDARY` | No valid solution; the best normalized-residual candidate touches a boundary, without the higher-priority all-searches-exhausted condition | joints_at_boundary, boundary_joints, position/orientation residuals |
| `IK_POSE_RESIDUAL` | No valid solution, outside boundary or all-searches-exhausted classifications | position_error_mm, orientation_error_rad, best_candidate_joints_rad |
| `IK_SEARCH_EXHAUSTED` | All candidate searches exhaust iteration budgets without an acceptable solution | Residuals, candidate joints, failure_stage |
| `MOVE_PREVIEW_INCOMPLETE` | Shared move preview does not meet arrival conditions | stop_reason, max_steps, target/profile and initial state |

High-level preview also reports failed waypoint index, position and quaternion. `position_only_in_bounds` is a supplementary position fit, not proof that the full requested pose is reachable. Diagnostics distinguish causes; the agent remains responsible for planning, and the controller does not supply object-specific orientation strategies.

A failure after dispatch requires checking results and feedback. Only a clearly unexecuted planning rejection implies no motion. A failed later waypoint does not erase earlier execution.

## Pause, stop and continuation

- **Pause/Continue:** same agent/service/episode, new requests blocked while accepted work drains; continuation requires observation and retains the original budget.
- **Active API retry:** retries the request without executing partial responses; does not reset stop or bypass leases.
- **Continuation after exit:** creates a linked attempt with history, not a process checkpoint or automatic action replay.
- **Stop/fault:** inspect controller and scene first. API recovery does not restore hardware readiness or resolve unknown partial execution.

## Offline regression

From the source root:

```sh
uv sync --extra i2rt-perception --extra dev
uv pip install --python .venv/bin/python -r tools/station_console/requirements.txt
PYTHONPATH=.:src:scripts/deployment:tools/station_console:tools/viewer:tools/traj_store:tools/exp_runner \
  .venv/bin/python -m pytest -o addopts='' tests/pi_rua/envs/test_i2rt*.py \
  tools/station_console/tests tests/pi_rua/runtime/test_codex_context_login.py \
  tests/pi_rua/core/test_harness_config_and_freeze.py -q -rs
node --test tools/station_console/tests/test_replay_index.mjs
```

Default tests use synthetic URDFs, calibration and feedback without hardware or model calls. HTTP integration tests need local listening ports. Non-Linux environments can skip RealSense SDK tests. Actual-asset offline tests require `I2RT_OFFLINE_STATION_CONFIG` and `I2RT_OFFLINE_CONTROLLER_CONFIG`; keep their values private.

| Test family | Coverage |
| --- | --- |
| integration / perception / perception_session | Prepared sessions, snapshot binding, localization, tool assembly and completion metadata |
| manipulation / planning_path / control_contract | TCP, FK/IK, segmented previews, effective bounds, solver and arrival criteria |
| command_bridge / live / motion_timing | Native receipts, state refresh, synchronized motion, gripper separation, stop and timing |
| deployment_metadata / agent_config | Published state, frozen model inputs, credentials and schemas |
| station_console | Lease, Home, pause/continuation, run boundaries, replay indexes, exports and Trace module dependencies |

Results describe the tested code and environment, not another station's installation or physical acceptance. Keep validation results alongside the corresponding change or station acceptance record.

## Physical acceptance record

For a new or changed station, record source revision, protocol/prompt/skills bundle, private configuration digests, camera models/serials/profile, control-contract digest, operator and date. Verify static capture/calibration, read-only state/FK/IK/preview, stop/hold and selected Home, then task execution/recording.

Record passes, failures and untested items separately. Describe physical outcomes with observable evidence; `session_completed`, model finish or controller settled do not establish task success. Actual positions, calibration and acceptance media remain in station archives; public documentation contains procedures and schemas only.
