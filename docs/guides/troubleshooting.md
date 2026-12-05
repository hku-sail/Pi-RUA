# Troubleshooting

Fast fixes for the most common setup, GPU rendering, provider, and scheduling issues.

---

## Simulator & GPU Rendering

### MuJoCo / PyBullet EGL initialization failure (`GLEW` / `EGL_NOT_INITIALIZED`)

- Confirm the target GPU is visible with `nvidia-smi` and that `libegl1` / `libgl1` are installed.
- Ensure headless EGL variables are exported in the benchmark config (`MUJOCO_GL=egl`, `PYOPENGL_PLATFORM=egl`).
- Run the local doctor with `--keep-artifacts` to inspect `service.log`:
  ```bash
  ./exp env doctor libero --gpu 0 --image-size 320 --keep-artifacts
  ```

### ManiSkill 3 / RoboTwin 2.0 Vulkan errors (`vkCreateInstance` / missing ICD)

- Install `libvulkan1` and `vulkan-tools`, then check `vulkaninfo --summary`.
- Ensure `VK_ICD_FILENAMES` (or `ROBOTWIN_VULKAN_DIR`) points to a valid NVIDIA Vulkan ICD JSON on the host.

### `Seed ... rejected by upstream expert check` (RoboTwin 2.0)

- This is expected behavior from RoboTwin's upstream scene admissibility filter when a sampled random seed fails expert feasibility. Use a curated seed list in `configs/tasksets/robotwin/` or let the runner advance to admissible seeds.

---

## Model Providers & Networking

### `401 Unauthorized` on Qwen Cloud

- Qwen **Token Plan** keys and **Pay-As-You-Go (PAYG)** keys require different base URLs. Never pair a Token Plan key with the PAYG endpoint (or vice versa). Verify with:
  ```bash
  ./exp check-models qwen_token_plan
  ```

### Timeouts or connection errors behind an HTTP proxy

- Export **both** lowercase and uppercase proxy variables in the same shell before running `./exp`:
  ```bash
  export http_proxy="http://<proxy-host>:<port>" https_proxy="http://<proxy-host>:<port>"
  export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
  ```
- Confirm `use_proxy: true` in the corresponding `configs/models/<profile>.yaml`.

### Truncated responses (`status: incomplete`)

- Reasoning models consume `max_output_tokens` for both internal reasoning and tool calls. Increase the output token budget or inspect `incomplete_details` in the recorded wire exchange via `./exp trace-viewer`.

---

## Thin Overlays, Scheduling & Storage

### Workspace cannot be located or planner Python is missing

- Run commands from the checkout root containing `exp` and `src/pi_rua`.
- Initialize `configs/runtime.local.yaml` from `configs/runtime.example.yaml` on a fresh checkout; preserve existing host settings if already configured.
- Follow [Installation](../getting-started/installation.md) to create the planner interpreter. A Python environment elsewhere does not automatically satisfy the launcher's configured `planner_python`.

### `plan` succeeds but shows `packages_verified: false`

`./exp plan` catches package verification failures and records them in `package_warning`. Read that message, install the managed simulator or rebuild the overlay as indicated, then rerun the plan and environment doctor. Offline plan success alone is not a readiness check.

### Dashboard works on the GPU host but not on your laptop

The default bind address is loopback on the server. Use the SSH forwarding instructions in [First Evaluation](../getting-started/quickstart.md#4-launch-and-inspect-the-result), with the actual bound port printed by the dashboard.


### Code edits under `src/pi_rua/` or `tools/exp_runner/` did not take effect

- `./exp` launches from the immutable `LATEST` Thin Overlay. After editing `src/pi_rua/` or `tools/exp_runner/`, publish a new snapshot (~10s):
  ```bash
  ./exp rebuild --allow-legacy-base --test
  ```
- Edits to `configs/`, `context/`, `tools/viewer/`, `tools/traj_store/`, and `docs/` do **not** require `./exp rebuild`.

### Port collision or stale background workers

- Check running tmux sessions on the `robot-exp` socket (`tmux -L robot-exp ls`).
- Adjust the configured port pool in `configs/runtime.local.yaml` if running multiple concurrent batches on the same host.

### Missing `harness_overrides.execution.context_policy` validation error

- Every recipe under `configs/experiments/` must explicitly declare `harness_overrides.execution.context_policy` (`identity`, `sliding_window`, or `memory`). Run `./exp plan <recipe.yaml>` to validate offline before launching.
