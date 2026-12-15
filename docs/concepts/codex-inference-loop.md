# Codex Inference and Robot Execution Loop

Codex is the orchestrator: it maintains conversation history and dispatches tool calls. The model selects tools and generates arguments; the MCP service executes them against the simulator. The model does not connect to the simulator directly.

![Inside One Episode — Gateway, Agent Loop, Tools & Isolated Services](../assets/agent-episode-loop.svg)

```mermaid
sequenceDiagram
    participant C as Codex / MCP client
    participant G as Provider Gateway
    participant M as Model API
    participant T as Pi-RUA MCP / ToolExecutor
    participant S as Simulator

    C->>T: tools/list
    T-->>C: Tool names, descriptions, inputSchema
    C->>G: instructions + input/history + tools
    G->>G: Filter tools, select context, encode provider protocol
    G->>M: Provider request
    M-->>G: Tool call name + arguments
    G-->>C: Tool call in Codex-compatible format
    C->>T: tools/call (e.g. capture_scene or move)
    T->>S: Read observations or execute control actions
    S-->>T: Images, robot telemetry, execution outcome
    T-->>C: Tool result
    Note over C,M: Add the result to history and repeat inference
    Note over T,S: The benchmark judges success; a model completion claim cannot override it
```

For example, the model can request `capture_scene`, inspect the returned image, request `move`, and inspect subsequent feedback before deciding its next action. `capture_scene` reads a snapshot without advancing action steps; motion tools advance the simulation through the execution layer. This is an illustrative loop, not a prescribed action sequence.

## How MCP tools reach the model

The MCP server exposes each tool's name, description, and JSON input schema through `tools/list`. Codex includes those declarations in the model request's **`tools` field**, separately from **`instructions`** (the system prompt) and **`input`** (messages and tool history). Looking at the system prompt alone therefore omits part of the model's input.

The current server name is `pi_rua`, the Codex namespace is `mcp__pi_rua`, and a flattened tool name is, for example, `mcp__pi_rua__capture_scene`. Older trajectories can retain `mcp__uni_robot_agent`; saved requests describe the names used at the time of the run. See [the naming constants](../../src/pi_rua/core/constants.py), [MCP discovery](../../src/pi_rua/runtime/mcp/http.py), and [tool filtering](../../src/pi_rua/runtime/provider/tool_policy.py).

A simplified Responses request looks like this (one tool shown):

```json
{
  "instructions": "Control the robot only through the registered tools. ...",
  "input": [
    {"role": "user", "content": "Open the middle drawer of the cabinet."}
  ],
  "tools": [{
    "type": "namespace",
    "name": "mcp__pi_rua",
    "tools": [{
      "type": "function",
      "name": "capture_scene",
      "description": "Freeze RGB and calibration from one state without advancing action steps.",
      "parameters": {
        "type": "object",
        "properties": {
          "cameras": {
            "type": "array",
            "items": {"type": "string", "enum": ["agentview", "robot0_eye_in_hand"]}
          }
        },
        "additionalProperties": false
      }
    }]
  }]
}
```

The gateway applies the configured tool policy and context policy before provider encoding. The selected adapter may preserve Responses format or convert it to another protocol, such as Chat Completions with `messages` and `tools[].function`. The exact tool set, schema, and image inputs depend on the harness and environment; the example above is not a universal schema.

## What is the complete model input?

There are two different levels of visibility:

- **API request:** instructions, selected conversation history, tool definitions, previous calls/results, image inputs where present, and generation controls. With exchange recording enabled, inspect `codex_responses/exchange_*/request.provider.json.gz` for the provider-facing request, rather than only its system prompt. Compare `request.codex.json.gz` (the incoming Codex request), `request.context.json.gz` (after tool filtering and context selection), and `meta.json` (adapter profile, stripped tools, and context decisions). Recorded image references may require the associated image artifacts. `request.training.json.gz` is a training view, not a dump of the model's internal token sequence.
- **Model-side representation:** the provider serializes messages and tool declarations using its model-specific template and encodes any images into the model's multimodal input. The final template, special tokens, token IDs, and image representations are not exposed by these request logs. Exact reconstruction requires the serving template, tokenizer, multimodal preprocessing, and any additional server-side processing for that deployed model.

For OpenAI function calling, the [official documentation](https://developers.openai.com/api/docs/guides/function-calling) explains that function definitions are inserted into the system message using syntax the model was trained on and count toward input tokens. This explains how a separate API `tools` field can become model context; it does **not** establish DeepSeek's exact internal template. The inspected November 25, 2026 DeepSeek trajectory used `passthrough.responses` to `/responses`, with the robot namespace in the top-level `tools` field. Its logs establish the API payload, not the final server-side token sequence.

