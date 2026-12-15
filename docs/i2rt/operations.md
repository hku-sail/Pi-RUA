# i2rt Panel Operations & Records

The panel runs on the **robot server**, including the Python service, sole control bridge, CameraRig, model tasks, recording and video exports. The browser is a control/observation client reached through SSH forwarding. The panel embeds read-only shared Trace routes without granting Trace hardware control.

## Start and connect

Configure `I2RT_RUNTIME` and `I2RT_PANEL_CONFIG` as described in [Station Setup](station-setup.md), then run from server source:

```sh
sh scripts/deployment/run_i2rt_panel.sh
```

Startup initializes the OFF bridge without enabling motors or opening cameras. Camera connection or recording starts capture; Enable calls SDK open. Exiting the server closes the SDK and removes torque. Closing only the browser instead stops the task and holds after the control lease expires; the server and recording continue.

Set `I2RT_HOST` to the actual SSH alias on the local machine:

```sh
ssh -N -L 18780:127.0.0.1:18780 "$I2RT_HOST"
```

Open `http://127.0.0.1:18780`. Read `$I2RT_RUNTIME/config/panel.token` in the server terminal and enter it at login; do not send it through chat, URLs or model inputs. The file is mode 0600. Sessions use HttpOnly/SameSite cookies; management writes check Origin and a dedicated header. The service binds to loopback by default.

The guarded CLI and panel share source and an owner lock. Do not start PEAR Console or another direct control script while the panel owns the station. CAN binding remains serial-based.

## Run a formal episode

1. Start the server, sign in and inspect hardware state and errors. Startup does not enable motors or connect cameras.
2. Acquire control and connect cameras; check head and both wrist views. Enable holds the current pose without Home.
3. If Home is needed, select left, right or both arms, preview, then confirm. Opening grippers after Home is off by default.
4. Enter episode name, task and observable completion conditions, then select a configured model. The display-name preview is `<time>--<episode name>--<model>--<backend>`; backend comes from `agent.backend`, currently codex.
5. Confirm READY, fresh feedback and stop-latch state before starting task and recording. Investigate and explicitly reset a stop latch; task startup never resets it automatically.
6. Inspect conversation, tool arguments/results and request details. Motion displays measured-FK paths and gripper curves for both arms. Preserve errors and scene evidence on failure.
7. At task end the arms hold with stop latched; they do not automatically Home or disable. The operator chooses subsequent reset, Home or disable based on the scene. Exiting the server removes torque.

A successful button operation does not establish that an object was grasped or placed stably. These instructions assume a station already prepared according to [Station Setup](station-setup.md).

## Control semantics

- Acquiring control does not enable motors. A 10-second heartbeat lease timeout stops and holds; multiple read-only observers are supported.
- Enable enters HOLD at the current pose without Home or opening grippers.
- Software stop runs independently of the ordinary action queue and revokes the run token. A network acknowledgment is not a physical emergency stop or proof of physical standstill.
- Task end holds and latches stop. Wait for cleanup and reset before a new task. Unknown execution is not retried automatically.
- Pause keeps the same agent, service and episode while the deployment proxy blocks new requests. Already accepted bounded actions/responses drain before Paused appears. Continue checks ownership, cameras and fresh state, then requires new observation and model review. No old action is replayed. Pause counts toward the original 2400-second budget. Stop, lease loss or faults terminate the task; Continue cannot reset them. Legacy terminated paused runs cannot resume in process.
- Home supports either arm or both; both run left then right. Preview expires after 60 seconds, and confirmation rechecks joints and control generation. Grippers retain their commands unless the operator selects opening after all selected arms finish. Home uses PEAR targets through existing bounded RUA trajectories with the same rate limits. It adds no collision certification.
- There is no automatic fault recovery. Reset must not represent fault/unknown state as recovered.
- Disable removes torque; releasing control stops the task and holds. These are different operations.

## Layout and camera ownership

The live page `/` has tasks and start/pause/end on the left, three cameras above the model/execution and Motion sections in the scrollable center, and compact device controls on the right. The model window scrolls independently at roughly 420-600 px height. Reading older events disables following; Follow returns to the latest event.

Left/right Motion plots show 3D XYZ paths with drag rotation, wheel zoom and view reset. Each has width-versus-time feedback in normalized units 0-1, not millimeters. Narrow layouts stack them. The white/black/gray theme follows Hub's mono palette; task buttons are black, Stop is red and ordinary controls use consistent sizing.

History `/history` and shared Trace open from the top navigation in separate tabs, preserving the live-page heartbeat. Closing that page still triggers the lease timeout. Camera connect/disconnect manages all three pipelines together. Disconnect releases them and clears previews without changing motor state; it is rejected during a task or recording. Snapshot reads do not implicitly reopen disconnected cameras.

## Observation, replay and export

- Previews use three raw 848x480 views. Model images remain rectified snapshots paired with stationary joint feedback; localization overlays are available in Trace.
- Target sampling rates are 10 Hz for panel state, about 5 Hz for UI updates and 10 fps for video polling. Actual feedback timestamps and staleness remain visible.
- TCP paths are FK from measured joints. Dashed commanded paths are downsampled for display; full commands remain in control logs. Live curves show up to 1200 recent samples, while episode telemetry preserves full feedback.
- Conversation reuses the shared Trace parser and message renderer: returned reasoning, replies, tool arguments/results and images. Raw provider requests have separate details. Updates follow persisted exchanges rather than token streaming; operator control events remain separate. Shared Viewer code is unchanged. The deployment serves its current `/static/trace` and `/static/shared` dependencies.
- Independent recording works with motors OFF and issues no disable-feedback query; it does not establish joint-localization evidence.
- Three MP4 files and `frames.jsonl` retain device/receipt times and frame numbers. Gaps, receive intervals above 250 ms, queue overflow and insufficient space produce explicit errors. Model tasks stop on recording errors; independent recording reports errors for operator handling.
- Export **All** combines the head view with model execution summaries. **Motion only** stitches all three views over actual dispatch/result intervals, including gripper actions. Time cropping is supported; action intervals receive up to 0.15 seconds of padding. Unresolved receipts block motion export. Originals remain intact; browser copies use H.264. The 30 fps frame index maps to host time for 15 fps composition; gaps above 250 ms stay blank. This is not hardware exposure synchronization.
- Replay disables motion controls but retains Stop. Old runs without continuous video show only existing snapshots/logs; no video is fabricated.

## Rollout boundaries

Manual enable and Home are station-level events visible before rollout. Formal video and telemetry begin at framework `SessionStart` (`AgentRunStarted`), with first `ModelRequest.started` as a compatibility fallback. At that boundary the episode view clears prior events, paths and gripper curves and filters by run ID; later manual actions are not appended to the episode view. Startup failures before the boundary record `episode_started=false`.

Episode control logs require matching run IDs and timestamps at or after the boundary. Recording drops older buffered frames. Cameras may warm up earlier; the first recorded frame can arrive one observer cycle after the event. Neither zero delay nor synchronized exposure is claimed. Original model trajectories and shared Trace are unchanged.

## Models and episode metadata

The selector offers DeepSeek, GPT-6-Astra, GPT-6.2-Astra and GPT-6.1-sol profiles. Credentials come from exported server variables or the explicitly selected `I2RT_MODEL_ENV_FILE`; M3 uses `M3_LAB_API_KEY`. Only the host proxy adds secrets to upstream requests, not the sandbox or archive. `episode.json` records actual model/provider, with backend read from the protocol. There is no automatic model fallback. Labels show names and missing credentials, without stale HTTP-health annotations; current request errors remain visible. SDK profiles disable automatic retries and WebSocket transport; operator-triggered recovery is separate.

Operators enter only the episode name; the display name includes timestamp/model/backend. Internal run IDs and directories remain stable when renamed. Tasks can be edited before a run; edits while paused are delivered through explicit tool rejection/renewed observation on Continue. History edits change annotations only, preserving original task text, provider inputs and `original_task`.

The final `i2rt_manipulation.yaml` sets `agent.image_format: jpeg` (quality 95, 4:4:4) for every model profile. It applies to new sessions without rewriting original captures or historical requests. Accumulated long-task images still need context management.

## Interrupted requests and continuation

The model area shows elapsed waiting time, slow responses, retryable errors and final failures. Retrying an API request during an active run retains the session and retries only that request. Partial tool calls are not delivered for execution; new observation follows recovery. Stop, lease and original budgets still apply. Nonrecoverable configuration errors such as 401 do not loop indefinitely.

Continuing an exited task creates a linked attempt with history/evidence and begins with fresh observation; it is not process checkpoint recovery. Inspect the scene, reset stop when appropriate, connect cameras and acquire control first. It never automatically Homes or replays actions. The history continuation entry opens the live panel, where an explicit Continue is still required.

## Storage and inspection

| Location, relative to private runtime/run | Contents |
| --- | --- |
| `panel-sessions/<id>/events.jsonl`, `controller.log` | Operator events, service state and bridge startup/faults |
| `runs/evaluation/<run_id>/episode.json` | Display name, task annotation, actual model/provider/backend and linked attempts |
| `task.txt`, `summary.json` | Original task/continuation input, model summary, exit and execution counts |
| `agent/result/sessions/<session_id>/` | Frozen inputs, model/tool trajectories, exchanges and results as actually emitted |
| `controller/control.jsonl`, `telemetry.jsonl` | Run-scoped dispatch/results and measured feedback |
| `video/`, `exports/` | Original three-camera recordings/index and generated replay/export videos |

Formal runs live under `runs/evaluation`; CLI debugging and independent recordings use `runs/debug`. History and Trace list evaluation only. Classify old records before migration and preserve raw logs/hash indexes. Summary distinguishes `session_completed`, `task_success`, `native_steps` and `dispatched_commands`; physical success is unscored.

Inspect summary/episode first, then cross-check tool calls, dispatch/results, measured feedback and video. Model intent, controller acceptance, measured arrival and physical task success are separate evidence. Panel Conversation adds live wait/error and operator state around the same Trace conversation. It can display only returned, persisted reasoning, not unreturned internal reasoning. Request details establish actual inputs; summaries do not replace raw records.

## Maintenance and validation

Private JSON is selected with `I2RT_PANEL_CONFIG`. The free-space floor defaults to 5 GiB; detection does not delete files. The encoder pins `imageio-ffmpeg==0.6.0`. `panel-current` is the active deployment; small changes update it, while major changes retain at most one `panel-previous`, with no separate preview/live releases.

Before update or rollback, confirm OFF and no active task/recording. Deployment does not automatically disable hardware to meet these conditions. CLI uses the same source and owner lock. Server exit removes torque.

```sh
PYTHONPATH=scripts/deployment:src:tools/station_console:tools/viewer:tools/traj_store:tools/exp_runner \
  python -m pytest tools/station_console/tests tests/pi_rua/envs/test_i2rt_command_bridge.py
```

`--demo` is UI-only, with no hardware capability or simulated claim of live feedback. Each station retains its own physical enable/stop/Home, recording and task acceptance records. Synthetic tests do not replace them. See [Troubleshooting & Validation](troubleshooting.md).
