# pi-rua

**`pi-rua`** is the modular 5-layer harness engine of **Pi-RUA**, providing Codex, Claude Code, and Pi Agent planner runtimes, shared embodied robot tools, typed episode execution, and a Python SDK.

Most users running multi-benchmark experiments (LIBERO, RoboTwin 2.0, RoboCasa, CALVIN, ManiSkill 3, Habitat) should follow the **`./exp` workflow** in the [Pi-RUA Documentation](https://pi-rua.com/docs/).

[Documentation](https://pi-rua.com/docs/) · [Project Website](https://pi-rua.com/)

## Install

Use Python 3.11+ in a virtual environment:

```bash
pip install pi-rua
# or: uv pip install pi-rua
pi-rua --version
```

For a `uv` project, use `uv add pi-rua`.

### Agent Runtime Dependencies

- **`codex`** (`openai-codex>=0.147.0,<0.148`, bundled `openai-codex-cli-bin`) and **`claude_code`** (`claude-agent-sdk>=0.2.165,<0.2.166`, bundled `claude` CLI) are installed automatically with `pi-rua`—no separate global CLI installation is needed.
- **`pi_agent`** uses the external Node.js CLI `@earendil-works/pi-coding-agent` (tested with `1.8.0`, requires Node.js `>=22.19.0`). Install it separately only if you run `agent.backend: pi_agent`:

```bash
npm install -g @earendil-works/pi-coding-agent
pi --version
```

If `pi` is not on `PATH`, point Pi-RUA to the executable via `PI_AGENT_BIN` or `agent.pi_agent.binary`.

## Python SDK

Connect to an already prepared environment service using a verified frozen Harness v2 bundle (`harness_spec`):

```python
from pi_rua import AgentConfig, SessionConfig, run

result = run(
    SessionConfig(
        integration="robodojo",
        harness_spec="/path/to/frozen_harness.json",
        env_url="http://127.0.0.1:18760",
        no_sam3=True,
        agent=AgentConfig(
            model="YOUR_MODEL_ID",
            provider_url="https://provider.example/v1",
        ),
        output_dir="runs",
    )
)
print(result.agent_finished, result.task_success, result.session_dir)
```

Supply your model API key via the `PI_RUA_API_KEY` environment variable (credentials are never serialized into run artifacts).

## Typed Episode CLI

For single-episode subprocess orchestration (used internally by `./exp`), pass a strict `EpisodeRunSpec` JSON file or `-` for stdin:

```bash
export PI_RUA_API_KEY="YOUR_API_KEY"

# Offline validation against the frozen Harness v2 bundle
pi-rua --episode-spec episode_spec.json --validate-config

# Run one episode
pi-rua --episode-spec episode_spec.json
# Equivalent module entry point:
python -m pi_rua.run --episode-spec -
```

## Runtime Scope

The `pi-rua` package includes packaged prompts, deployment recipes, and the core 5-layer harness (`core`, `runtime`, `embodied`, `envs`, `interfaces`). Simulator runtimes, assets, GPU drivers, and model weights are installed separately in isolated native environments (backed by [`pi-rua-runtime`](https://pypi.org/project/pi-rua-runtime/)).

- **Linux GPU hosts**: full local simulator and container workflows.
- **macOS**: CLI and Python SDK against remote environment services and offline inspection.
- **Real robots**: public hardware integrations (ARX One, Franka) are coming soon.

See the [full documentation](https://pi-rua.com/docs/) for `./exp` experiment recipes, benchmark installation guides, and trajectory replay tools.

Released under the MIT License. Bundled upstream components and external assets retain their respective licenses.
