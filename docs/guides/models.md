# Model Providers & VLM Configuration

`./exp` connects to vision-language models (VLMs) through declarative YAML profiles under `configs/models/` and the built-in `ProviderGateway` in `src/pi_rua/runtime/provider/`.

The workspace provides:

- **Connectivity and authentication checks** via `./exp check-models <profile...>`; quota reporting depends on the provider
- **Dual-image vision + tool-calling closed-loop verification** via `./exp preflight --model <profile>`
- **Cache usage reporting** where the upstream API supplies it; actual cache behavior depends on the provider and request history

The experiment's `model` selector chooses a model YAML file. It does not select the entire harness. Prompts, skills, robot tools and execution policy come from the protocol plus experiment overrides; see [One Config, One Harness](one-config-one-harness.md).

---

<a id="1-quick-verification"></a>

## Quick Verification

Model checks and preflight send real requests and may incur provider charges. They are not offline checks; runtime and cost depend on the endpoint.

Export your provider API key in the active shell (see [existing profile commands](#provider-specific-notes)), then run the built-in checks. Keep key values out of the repository:

```bash
# Connectivity and authentication check (real API requests)
./exp check-models deepseek_official qwen_token_plan

# Dual-image vision + tool-calling closed-loop preflight
./exp preflight --model deepseek_official
```

If your environment requires an HTTP proxy for cloud model endpoints, export both lowercase and uppercase variables in the same shell:

```bash
export http_proxy="http://<proxy-host>:<port>"
export https_proxy="http://<proxy-host>:<port>"
export HTTP_PROXY="$http_proxy"
export HTTPS_PROXY="$https_proxy"
```

---

<a id="4-provider-selection-checklist"></a>

## Choose the API Adapter

Match the adapter to the API your endpoint actually exposes. A model name or an "OpenAI-compatible" label alone does not determine the protocol.

| Endpoint API | Profile adapter | Next step |
| --- | --- | --- |
| Responses (for `codex` and `pi_agent`) | `passthrough.responses` or a vendor-specific Responses adapter | Use a matching existing profile, or create one below |
| Messages (Anthropic-compatible, for `claude_code`) | `passthrough.messages` or `aliyun.messages` | Use a matching Messages profile (for example, `deepseek_official_messages`), or create one below |
| Qwen Responses with its adapter options | `qwen.responses` | Inspect the Qwen profile notes below |
| Self-hosted SGLang Responses | `sglang.responses` | Set the endpoint URL and credentials |
| Self-hosted SGLang Chat Completions | `sglang.chat_completions` | Create a profile selecting this adapter |

If a checked-in profile already matches your deployment, export its credentials and use it as the experiment's `model` selector. Otherwise follow the complete workflow below. [Provider-specific notes](#provider-specific-notes) collect existing profile commands and advanced settings.

<a id="3-writing-a-custom-model-profile"></a>

## Configure a Model Profile

### Create the Profile

Start with the public template:

```bash
cp docs/_examples/configs/custom_model_provider.yaml configs/models/my_vlm.yaml
```

<!-- example-source: docs/_examples/configs/custom_model_provider.yaml -->
```yaml title="custom_model_provider.yaml"
name: my_vlm
description: "Custom OpenAI-compatible VLM endpoint"
model: my-vision-model
provider_profile: passthrough.responses
provider_url: https://api.example.com/v1
provider_url_env: MY_VLM_BASE_URL
api_key_env: MY_VLM_API_KEY
env_file: null
use_proxy: false
reasoning_effort: high
context_window: 131072
provider_timeout_s: 300
provider_retries: 2
preflight:
  first_tool_choice: auto
  second_tool_choice: auto
```

Replace the example model ID and endpoint before making a real call. Set the context window and supported reasoning/output options to match your deployment rather than assuming the template values apply.

| Field | What it selects |
| --- | --- |
| `model` | Upstream model ID sent to the provider; distinct from the experiment's profile selector. |
| `provider_profile` | Registered wire adapter, such as `passthrough.responses` or `sglang.chat_completions`. Match the actual upstream API. |
| `api_key_env` / `provider_url_env` | Names of environment variables used for credentials and endpoint overrides. Keep secret values out of YAML and review logs before sharing. |
| `env_file` | Optional local `.env` / `export KEY=VALUE` file parsed as assignment data in Python during resolution (including offline planning; shell commands and substitutions are never executed); use `null` for a portable profile. |
| `context_window` | Declared context budget consumed by runtime policies and reporting; it does not change the upstream model's limit. |
| `preflight` | Options for the explicit dual-image/tool-calling check. Adding this block alone does not run a check. |

Shell environment values override values from `env_file`; an endpoint environment variable overrides `provider_url`. See [credential precedence](experiment-config.md#credential-precedence).

### Select It in an Experiment

Copy a known working recipe so task, simulator and harness settings remain controlled:

```bash
cp configs/experiments/libero/deepseek_libero_managed_demo.yaml \
  configs/experiments/libero/my_vlm_demo.yaml
```

Edit the copy to set `name: my_vlm_demo` and `model: my_vlm`. The selector is the file stem `configs/models/my_vlm.yaml`, not the upstream model ID. Leave the remaining recipe fields unchanged for an initial model-only comparison.

```bash
./exp plan configs/experiments/libero/my_vlm_demo.yaml
```

Inspect `recipe`, `model` (the resolved upstream ID), `provider_profile`, `provider_url`, `total_planned_episodes`, and `harness.backend`. Planning does not call the API. A missing key can be tolerated in offline mode, and package verification issues appear in `package_warning`; a successful plan alone is not endpoint validation.

### Distinguish the Model Adapter from the Agent SDK

`provider_profile` controls API translation. `harness_overrides.agent.backend` chooses the agent runtime (`codex`, `claude_code`, or `pi_agent`). `protocol` and `harness_overrides` compose the robot harness. These are separate decisions.

When the harness declares `agent.backend: auto`, resolution first checks model `agent_backend` (for example, `agent_backend: pi_agent`); otherwise a profile ending in `.messages` selects `claude_code`, and other profiles select `codex`. An explicit harness backend wins. The chosen backend and provider must support the same client protocol: `codex` and `pi_agent` (`@earendil-works/pi-coding-agent` CLI via RPC) route through the OpenAI Responses `ProviderGateway` (recording wire traces under `codex_responses/` or `pi_agent_responses/`), whereas `claude_code` uses the Anthropic Messages protocol. Changing a model ID does not make a Responses-only adapter compatible with a Messages client.

For example, this recipe fragment explicitly selects `pi_agent` with backend-specific options while keeping the chosen Responses model profile:

```yaml
model: my_vlm
harness_overrides:
  agent:
    backend: pi_agent
    pi_agent:
      thinking_level: inherit    # inherit | off | minimal | low | medium | high | xhigh | max
      binary: null               # optional explicit pi CLI binary path
      startup_timeout_s: 60.0
      mcp_timeout_s: 10800
      auto_compaction: null      # null | true | false
  execution:
    context_policy: identity     # identity or sliding_window (memory is codex-only)
```

With `thinking_level: inherit`, `pi_agent` reads `model.pi_thinking_level` when set or maps `model.reasoning_effort` (`none -> off`, `minimal -> minimal`, `low -> low`, `medium -> medium`, `high -> high`, `xhigh -> xhigh`, `max -> max`), defaulting to `off`. Selecting an agent backend does not enable new robot tools or change skill selection. Use the harness configuration described in [One Config, One Harness](one-config-one-harness.md) for those changes.

!!! note "Runtime packages and CLI installation"
    `codex` (`openai-codex>=0.147.0,<0.148`) and `claude_code` (`claude-agent-sdk>=0.2.165,<0.2.166`) are installed with bundled CLIs inside the planner environment. `pi_agent` requires installing `@earendil-works/pi-coding-agent` (`1.8.0` tested, Node.js `>=22.19.0`) separately via `npm install -g @earendil-works/pi-coding-agent` (or setting `PI_AGENT_BIN` / `agent.pi_agent.binary`). See [Agent Runtimes](../getting-started/installation.md#agent-runtimes).

### Verify and Run

Export the variables named by your profile, then check the real endpoint:

```bash
export MY_VLM_BASE_URL="https://<your-provider-host>/v1"
export MY_VLM_API_KEY="<your-api-key>"
./exp check-models my_vlm
./exp preflight --model my_vlm
```

Expect an `ok` model-check status and preflight JSON with `passed: true`. A `skipped` check is not a pass. Model checks and preflight send real API requests and may incur charges; the health check does not guarantee image handling or a complete robot episode. Preflight verifies a synthetic vision/tool-call exchange, not benchmark success.

After the simulator doctor and model preflight pass, launch the copied recipe:

```bash
./exp launch configs/experiments/libero/my_vlm_demo.yaml --bg
```

Profile-only edits need no rebuild. Adding or modifying Python provider adapters requires a new Thin Overlay before live experiments. See [Extending Pi-RUA](extending.md#1-connect-a-model-through-an-existing-provider) for adapter implementation and CPU tests.

### Diagnose the Failing Layer

| Symptom | Inspect first |
| --- | --- |
| Profile file not found | Experiment `model` must match a file stem under `configs/models/`. |
| Unexpected endpoint in the plan | `provider_url_env` in the current shell overrides the YAML URL; also inspect any trusted `env_file`. |
| Missing credentials or `skipped` check | Export the exact `api_key_env` variable; use `EMPTY` only when the endpoint actually accepts keyless access. |
| `401` / `403` | Key validity, account access and key/endpoint pairing; changing robot prompts will not repair authentication. |
| `404` or unsupported request shape | Base URL and upstream protocol; `sglang.responses` and `sglang.chat_completions` target different APIs. |
| Client-protocol mismatch | Resolved `harness.backend`, profile client protocol and any explicit `agent_backend`. |
| Text check passes but preflight fails | Image input support, tool-call support, response completeness and the recorded preflight error. |
| `429`, timeout or incomplete output | Rate/quota limits, proxy settings, provider timeout and output/reasoning budget. Increasing experiment concurrency can worsen rate limits. |

<a id="2-supported-provider-profiles"></a>

## Provider-Specific Notes

=== "DeepSeek Official"

    **Config**: `configs/models/deepseek_official.yaml`  
    **Protocol**: OpenAI-compatible Responses API (`passthrough.responses`)  
    **Endpoint**: `https://api.deepseek.com`  
    **Model ID**: `deepseek-flash`

    ```bash
    export DEEPSEEK_API_KEY="<your-deepseek-api-key>"
    ./exp check-models deepseek_official
    ./exp preflight --model deepseek_official
    ```

    **Vision & Multi-Turn Caching Notes**

    - Images must be placed inside `user` messages (not `system` or `assistant`). Supported formats include PNG, JPEG, GIF, and WebP (see [DeepSeek Vision Guide](https://api-docs.deepseek.com/guides/vision.md)).
    - `detail` options: `low` (scaled down for fewer vision tokens), `high` / `original` (full resolution), and `auto`.
    - DeepSeek context disk caching is enabled automatically on the server. Because the API is stateless, send full prior conversation history on each turn without mutating earlier system prompts, tool schemas, or messages. Inspect `usage.prompt_cache_hit_tokens` and `usage.prompt_cache_miss_tokens` to monitor hit rates (see [DeepSeek Context Caching](https://api-docs.deepseek.com/guides/kv_cache.md)).
    - If you need structured output prefix forcing (e.g., starting an assistant response with `{"objects": [`), that uses the separate Beta `/beta` chat prefix completion endpoint (`assistant` message with `"prefix": true`) and is distinct from KV prefix caching.

=== "Qwen Cloud (Token Plan / PAYG)"

    **Config**: `configs/models/qwen_token_plan.yaml` (or `configs/models/qwen_payg.yaml`)  
    **Protocol**: OpenAI-compatible Responses API (`qwen.responses`)  
    **Model ID**: `qwen3.8-flash`

    ```bash
    export QWEN_API_KEY="<your-qwen-api-key>"
    ./exp check-models qwen_token_plan
    ./exp preflight --model qwen_token_plan
    ```

    !!! warning "Match API key type with base URL"
        Qwen Token Plan keys and Pay-As-You-Go (PAYG) keys use different base URLs. Pairing a key with the wrong endpoint returns `401 Unauthorized`.

    **Thinking & Session Cache Notes**

    - The `qwen.responses` profile injects `enable_thinking=true`, configures `reasoning.effort` (`low` / `medium` / `high`), and attaches `x-dashscope-session-cache: enable` for multi-turn prefill caching.
    - Leave sufficient `max_output_tokens` headroom for both reasoning tokens and final tool calls; if a response returns `status: incomplete`, inspect `incomplete_details` before treating it as complete.
    - Inspect `usage.input_tokens_details` (`cached_tokens` / `cache_write_tokens`) to track actual session cache reuse.

=== "Self-Hosted SGLang / vLLM"

    **Config**: `configs/models/qwen38_sglang.yaml`  
    **Protocol**: `sglang.responses` (or Chat-to-Responses adapter via `ProviderGateway`)

    ```bash
    export LIBERO_MODEL_URL="http://<host>:<port>/v1"
    export LIBERO_MODEL_API_KEY="EMPTY"
    ./exp check-models qwen38_sglang
    ./exp preflight --model qwen38_sglang
    ```

    **Chat Completions to Responses Translation**

    The checked-in `qwen38_sglang` profile uses `sglang.responses` and expects an upstream Responses endpoint. When your serving engine exposes only Chat Completions (`/v1/chat/completions`), create a profile using `sglang.chat_completions` instead. The gateway then translates between the selected protocols:

    ```text
    Agent Runtime (Responses API) -> Built-in ProviderGateway -> Upstream Chat Completions (/v1/chat/completions)
    ```

    For multi-turn prefill affinity on data-parallel (DP-aware) routers, keep a stable per-session routing key so consecutive turns of the same episode land on the same prefill worker. Use distinct keys across concurrent episodes.
