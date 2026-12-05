# Installation

Install the **planner workspace** first (`./exp` and the agent runtime), then install a **simulator runtime** (isolated native dependencies). Start with **LIBERO** for the shortest path.

!!! tip "Prefer automated setup with a coding agent?"
    Follow the **[Agent Install Guide](../INSTALL_AGENT.md)** for a copy-pasteable prompt and guardrails for Codex, Claude Code, Cursor, or Antigravity.

## Host Prerequisites

| Component | Requirement |
| --- | --- |
| OS | Linux `x86_64` (for simulator runtimes) |
| GPU | NVIDIA GPU with working EGL (ManiSkill and RoboTwin also need Vulkan) |
| Python | Python 3.11+ managed with [`uv`](https://docs.astral.sh/uv/) |
| Background runs | `tmux` (for `./exp launch --bg`) |
| Pi Agent CLI *(optional)* | Node.js `>=22.19.0` + `@earendil-works/pi-coding-agent` (only required when using `agent.backend: pi_agent`) |
| Containers *(optional)* | Docker + NVIDIA Container Toolkit |

!!! tip "No GPU or API key yet?"
    Complete **Step 1** below, then jump to [Inspect Configuration Without a GPU or API Key](#inspect-configuration-without-a-gpu-or-api-key).

---

## 1. Install the Planner Workspace

From a fresh checkout:

```bash
git clone <repo-url>
cd <repo-dir>

# Initialize local host settings (paths, overlay root, scratch root)
cp configs/runtime.example.yaml configs/runtime.local.yaml

uv venv .venvs/libero-local/planner --python 3.11
uv pip install --python .venvs/libero-local/planner/bin/python \
  -e . -e tools/exp_runner -e tools/viewer -e tools/traj_store \
  build setuptools tomli-w

./exp rebuild --allow-legacy-base
./exp --help
```

**What success looks like:** `./exp rebuild` prints confirmation that local wheels were built, published, and verified, and `./exp --help` lists the CLI subcommands.

!!! note "About `runtime.local.yaml` and `--allow-legacy-base`"
    - If `configs/runtime.local.yaml` already contains host-specific paths, merge new fields from `runtime.example.yaml` instead of overwriting it. Keep credentials out of git—pass API keys via environment variables.
    - `--allow-legacy-base` allows rebuilding from the editable workspace installs above. Add `--test` if you also want to run the development test suite.

---

## 2. Install and Verify LIBERO

```bash
./exp env install libero
./exp env list
./exp env doctor libero --gpu 0 --image-size 320
```

**What success looks like:** `doctor` exits with status `0` and prints `"passed": true` (no model API calls are made). If rendering or assets fail, check [LIBERO setup](../guides/benchmarks/libero.md) and [Troubleshooting](../guides/troubleshooting.md).

---

## 3. Run Your First Evaluation

You are ready to configure model credentials and run your first episode in **[First Evaluation](quickstart.md)**.

---

## Optional Setups

<a id="agent-runtimes"></a>

### Agent Runtimes (Codex, Claude Code, Pi Agent)

`codex` and `claude_code` are installed automatically inside the planner environment in **Step 1** together with their bundled CLI binaries. Only **`pi_agent`** requires installing an external Node.js CLI:

| Backend (`agent.backend`) | Package & Version | Installation | CLI Binary Notes |
| --- | --- | --- | --- |
| **`codex`** | `openai-codex>=0.147.0,<0.148` | Bundled with `pi-rua` (Step 1) | Installs `openai-codex-cli-bin==0.147.0` automatically; no separate global `codex` CLI required |
| **`claude_code`** | `claude-agent-sdk>=0.2.165,<0.2.166` | Bundled with `pi-rua` (Step 1) | Ships `_bundled/claude` inside the wheel (`2.1.294 (Claude Code)`); no separate global `claude` CLI required |
| **`pi_agent`** | `@earendil-works/pi-coding-agent` (tested with **`1.8.0`**) + Node.js `>=22.19.0` | Manual install via `npm` (below) | External CLI invoked in isolated RPC mode; override path with `PI_AGENT_BIN` or `agent.pi_agent.binary` |

To enable `agent.backend: pi_agent`, verify your Node.js version and install `@earendil-works/pi-coding-agent`:

```bash
node --version                                # requires >= v22.19.0
npm install -g @earendil-works/pi-coding-agent
pi --version                                  # verified with 1.8.0
```

If `pi` is installed outside your default `PATH` (for example under a custom npm global prefix), either set `export PI_AGENT_BIN=/path/to/pi` or specify `agent.pi_agent.binary` in your protocol / `harness_overrides` YAML.

### Other Simulator Runtimes

See the [Benchmarks & Capability Matrix](../guides/benchmarks/index.md) to compare setup tiers across all integrations.

??? note "Docker for RoboCasa or CALVIN"
    Provision simulator containers after Step 1:

    ```bash
    ./exp env install robocasa --backend docker
    ./exp env install calvin --backend docker
    ```

    Remember to select `backend: docker` in the benchmark config before launching. See [RoboCasa & CALVIN](../guides/benchmarks/robocasa-calvin.md) and [Docker & Harbor Bridge](../guides/docker-and-harbor.md).

??? note "Docker for RoboDojo"
    Follow [RoboDojo setup](../guides/benchmarks/robodojo-robolab.md#set-up-robodojo-from-a-fresh-checkout) to build the image from the repository root, download assets, run GPU doctors, and start the service with Compose. RoboDojo uses its own Compose workflow rather than `./exp env install --backend docker`.

### Inspect Configuration Without a GPU or API Key

After Step 1, you can validate recipes offline without a GPU or model key:

```bash
./exp recipes
./exp plan configs/experiments/libero/deepseek_libero_managed_demo.yaml
```

!!! note
    `./exp plan` verifies config resolution only—it may report `package_warning` if simulator runtimes are not installed yet. Resolve package warnings before launching on a GPU host.

??? note "Optional: Trajectory Store Tools (`./exp traj`)"
    `./exp traj` uses a dedicated environment with `pyarrow`, `duckdb`, and `atif`. Initialize it once:

    ```bash
    ./scripts/setup_traj_tools.sh
    ./exp traj --help
    ```

??? tip "Optional: Develop in a Git Worktree"
    Reuse an existing host's `.venvs` and managed simulator cache from a new worktree (replace `<main_repo_root>` with its absolute path):

    ```bash
    git worktree add ../worktrees/pi_rua_dev -b dev/my-feature
    cd ../worktrees/pi_rua_dev
    cp configs/runtime.example.yaml configs/runtime.local.yaml

    ln -sfn <main_repo_root>/.venvs .venvs
    mkdir -p .runtime-cache
    ln -sfn <main_repo_root>/.runtime-cache/envs .runtime-cache/envs

    ./exp rebuild --allow-legacy-base
    ```

    Keep each worktree's `overlay_root` separate so rebuilds stay isolated from other active runs.
