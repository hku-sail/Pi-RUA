# Agent Install Guide

For Codex, Claude Code, Cursor, Antigravity, or any coding agent that can run local shell commands. Installation makes no paid model API calls and does not modify system Python, GPU drivers, or running experiments.

## Safety Boundaries

- **Preserve local host config:** Do not overwrite an existing `configs/runtime.local.yaml`. Copy `configs/runtime.example.yaml` only when `configs/runtime.local.yaml` does not exist; if it already exists, keep host-specific paths intact.
- **No secrets in files:** Never write or commit API keys or provider credentials into tracked files or `configs/runtime.local.yaml`.
- **No collateral changes:** Do not stop active experiment sessions (`tmux -L robot-exp`), modify `work_dirs/`, alter global system Python packages, or require `sudo` unless the user explicitly approves OS-level package installation.
- **No unrequested API calls:** Do not run `./exp preflight` or `./exp launch` unless the user explicitly asks and supplies credentials.
- **Never invent a repository URL:** If cloning from Git, use only the repository URL provided by the user.

---

## Already Cloned Locally

Run all commands from the repository root.

1. **Verify the repository and host tools.**
   - Confirm `pyproject.toml` contains `name = "pi-rua"`, and that `./exp` and `configs/runtime.example.yaml` exist. Read the version from `pyproject.toml`.
   - Check available tools: `uv --version`, `tmux -V` (needed for `./exp launch --bg`), and `nvidia-smi` (needed for GPU simulator runtimes). If `uv` is missing, ask the user before installing it.
2. **Initialize local runtime config (only if missing).**
   - If `configs/runtime.local.yaml` does not exist, run:
     ```bash
     cp configs/runtime.example.yaml configs/runtime.local.yaml
     ```
   - Read `planner_python` from `configs/runtime.local.yaml` (default: `.venvs/libero-local/planner/bin/python`).
3. **Install the planner workspace.**
   - Using the configured `planner_python` path (default shown below):
     ```bash
     uv venv .venvs/libero-local/planner --python 3.11
     uv pip install --python .venvs/libero-local/planner/bin/python \
       -e . -e tools/exp_runner -e tools/viewer -e tools/traj_store \
       build setuptools tomli-w
     ```
   - `codex` (`openai-codex`) and `claude_code` (`claude-agent-sdk`) ship bundled with this install; no separate global `codex` or `claude` CLI is required.
4. **Build the immutable Thin Overlay and verify offline.**
   ```bash
   ./exp rebuild --allow-legacy-base
   ./exp --help
   ./exp plan configs/experiments/libero/deepseek_libero_managed_demo.yaml
   ```
   - Confirm `./exp rebuild` succeeds and `./exp plan` prints resolved JSON. (Note: `packages_verified` may remain `false` with a `package_warning` until a simulator runtime is installed in Step 5.)
5. **Install and verify a simulator runtime (Linux `x86_64` + NVIDIA GPU).**
   - If no NVIDIA GPU is detected or the user asked for an offline/CPU-only setup, skip this step and report that the offline planner workspace is ready.
   - Otherwise, install the recommended starter benchmark (**LIBERO**) unless the user requested a different benchmark:
     ```bash
     ./exp env install libero
     ./exp env list
     ./exp env doctor libero --gpu 0 --image-size 320
     ```
   - Confirm `doctor` exits with status `0` and prints `"passed": true`, then re-run `./exp plan configs/experiments/libero/deepseek_libero_managed_demo.yaml` to verify `"packages_verified": true`.
   - For other benchmarks (`libero_plus`, `libero_pro`, `robocasa`, `calvin`, `maniskill`, `robodojo`, `habitat`, `robotwin`, `robolab`), follow the benchmark-specific guide in [Benchmarks & Capability Matrix](guides/benchmarks/index.md) before running `./exp env doctor`.
6. **Optional components (install only when requested by the user).**
   - **Pi Agent runtime (`agent.backend: pi_agent`):** Verify `node --version` (`>= v22.19.0`), install via `npm install -g @earendil-works/pi-coding-agent`, and verify `pi --version`. See [Agent Runtimes](getting-started/installation.md#agent-runtimes).
   - **Trajectory store tools (`./exp traj`):** Run `./scripts/setup_traj_tools.sh` and verify `./exp traj --help`.
7. **Report the installation summary to the user.**
   - Include: `pi-rua` version, planner Python path, Thin Overlay status, `./exp plan` result (`packages_verified`), simulator `doctor` status and GPU index (or why GPU setup was skipped), and any optional components installed.
   - Remind the user of the next step: export their model API key (for example `export DEEPSEEK_API_KEY="<your-api-key>"`) before running `./exp preflight --model deepseek_official` and `./exp launch`.

---

## Installing from a Git Repository

Use the exact repository URL provided by the user. Read `README.md` and `docs/INSTALL_AGENT.md` first, clone the repository into the user's chosen directory, and then follow the steps in [Already Cloned Locally](#already-cloned-locally). Do not fabricate a repository URL when none was given.

---

## Ready-to-Copy Prompt

Send this prompt to Codex, Claude Code, Cursor, Antigravity, or any coding agent that can run local commands:

> Help me install Pi-RUA from `<repo-url>`. Read `README.md` and `docs/INSTALL_AGENT.md` first. Preserve any existing `configs/runtime.local.yaml`, `work_dirs/`, and running sessions. Set up the planner workspace with `uv`, run `./exp rebuild --allow-legacy-base`, and verify offline with `./exp plan`. If an NVIDIA GPU is available on Linux, also install and verify LIBERO with `./exp env install libero` and `./exp env doctor`. Do not call paid model APIs unless I ask. Report the verified versions, check results, and next steps when done.

If you have already cloned the repository locally, replace `<repo-url>` with your local checkout path (or say "this local checkout").

---

## Cleanup and Reset

To safely prune stale Thin Overlays and unused managed simulator runtimes without disturbing active runs:

```bash
./exp env clean --overlays --unused-runtimes --dry-run
```

Re-run without `--dry-run` to delete the reported items. To remove all local virtual environments and cached runtimes completely, delete `.venvs/` and `.runtime-cache/` from the repository root. Cleanup preserves `configs/runtime.local.yaml`, `work_dirs/`, and any custom recipes or context files.
