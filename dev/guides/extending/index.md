# Extend Pi-RUA

Start with the smallest extension that fits your change: a model profile for an existing API, an embodied tool for a new agent operation, or an environment adapter for a new simulator/device. Complete the CPU development setup in `CONTRIBUTING.md` first, then run the commands below from the repository root. They use that installed development environment.

Use [One Config, One Harness](one-config-one-harness.md) when combining existing capabilities. A recipe can select registered implementations and override their settings; it cannot create a Python handler or attach a provider to an environment by naming it. Adding a model API adapter, changing the agent SDK backend, and composing robot tools are distinct extension points.

<a id="1-connect-a-model-through-an-existing-provider"></a>

## 1. Extend a Model API Adapter

For an endpoint using an existing API adapter, follow [Model Providers](models.md#3-writing-a-custom-model-profile). That page owns the complete profile creation, recipe selection and verification workflow; no Python extension is needed for a profile-only change.

When an endpoint requires new request/response translation:

1. Implement its adapter under `src/pi_rua/runtime/provider/backends/` against `ProviderAdapter`.
2. Add a lazy `ProviderProfile` registration specifying the client and upstream protocols.
3. Add focused fixture tests for request encoding, response decoding, images, tool calls, usage accounting and error handling relevant to the provider. Keep robot execution semantics out of the adapter.

Use the registry tests as the CPU starting point:

```bash
uv run --no-sync python -m pytest tests/pi_rua/runtime/test_provider_registry.py
```

Fixtures validate translation, not endpoint availability. After rebuilding the Thin Overlay, follow the model guide's real preflight and single-episode checks and record the model ID, adapter, date and results in the PR. The agent SDK backend is a separate choice from the provider's wire adapter.

## 2. Define and Exercise an Embodied Tool

### Enable an Existing Tool

For a tool already registered and included by the selected environment, change only the recipe. For example, the shared scene provider supports `crop_zoom`:

```yaml
harness_overrides:
  mcp_tools:
    crop_zoom: true
  execution:
    context_policy: identity
```

Merge this fragment into the existing `harness_overrides` mapping rather than creating a duplicate YAML key. Plan the recipe and inspect `harness.declared_mcp_tools`; runtime capability validation and provider preparation still decide which operations are usable. Configuration-only changes need no rebuild. To add an operation that has no implementation yet, follow the steps below.

### Example A: A Minimal Callable Provider

The committed `docs/_examples/advanced/custom_tool_minimal.py` example demonstrates a strict argument model, a `@tool` declaration, an execution policy and a handler returning `ToolOutput`:

```python
"""Minimal example of a self-describing embodied tool using @tool and Pydantic."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from pi_rua.core.tool_contracts import (
    ToolExecutionPolicy,
    ToolOutput,
    ToolProvider,
    tool,
)


class InspectSurfaceArgs(BaseModel):
    """Strict argument schema; unknown fields are rejected before execution."""

    model_config = ConfigDict(extra="forbid")

    camera: Literal["agentview", "robot0_eye_in_hand"] = Field(
        default="agentview",
        description="Camera viewpoint to inspect.",
    )
    region: tuple[float, float, float, float] = Field(
        description="Normalized crop box [x_min, y_min, x_max, y_max] in [0, 1].",
    )
    zoom_factor: float = Field(
        default=2.0,
        ge=1.0,
        le=4.0,
        description="Requested magnification factor within [1.0, 4.0].",
    )


class SurfaceInspectionTools(ToolProvider):
    """Example ToolProvider exposing one read-only embodied inspection tool."""

    provider_id = "surface_inspection"
    group = "perception"

    @tool(
        name="inspect_surface",
        description="Inspect a normalized RGB region on the workspace surface.",
        args_model=InspectSurfaceArgs,
        policy=ToolExecutionPolicy(
            resource_key="episode",
            return_mode="immediate",
            concurrency="parallel",
            mutates_world=False,
        ),
        tags=("perception", "readonly"),
        readonly=True,
    )
    def inspect_surface(self, args: InspectSurfaceArgs) -> ToolOutput:
        return ToolOutput(
            success=True,
            extra={
                "camera": args.camera,
                "region": list(args.region),
                "zoom_factor": args.zoom_factor,
            },
        )


if __name__ == "__main__":
    specs = SurfaceInspectionTools.declared_tool_specs_static()
    print(json.dumps(specs[0].input_schema, indent=2))
```

Run it to print the generated input schema:

```bash
uv run --no-sync python docs/_examples/advanced/custom_tool_minimal.py
uv run --no-sync python -m pytest \
  tests/docs/test_docs_examples.py::test_custom_tool_minimal_py_builds_valid_tool_spec
```

The test constructs the provider, validates arguments, calls the handler and verifies that unknown fields are rejected. This example **echoes the requested region; it does not capture or inspect an image**. Its region description is not a numeric bounds validator. A real implementation must validate region ordering/bounds and use an acknowledged captured observation.

A callable provider is only one part of the integration. The `@tool` declaration exports its argument schema and execution metadata, but does not make `inspect_surface` a valid experiment setting or add it to a prepared session.

### Example B: Configuration and Session Integration

This separate example follows `probe_surface` throughout configuration, registration, composition and activation. Its `CustomProbeProvider` implementation and per-call arguments are defined in `test_tool_extensibility.py`; they are independent of Example A. The excerpts below explain that fixture's integration points, not a standalone executable script. `probe_surface` is **not** available in the default production registry.

**1. Define configuration separately from per-call arguments.** The fixture uses:

```python
from pydantic import BaseModel, ConfigDict, Field
from pi_rua.core.tool_contracts import ToolConfigSpec

class ProbeSurfaceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    max_force_n: float = Field(default=5.0, gt=0.0, le=50.0)

def validate_probe_environment(config, capabilities):
    if config.enabled and capabilities.arm_count < 1:
        raise ValueError("probe_surface requires at least one robot arm")

PROBE_SURFACE_CONFIG_SPEC = ToolConfigSpec(
    name="probe_surface",
    options_model=ProbeSurfaceConfig,
    resolved_model=ProbeSurfaceConfig,
    is_baseline_v2=False,
    validate_env_fn=validate_probe_environment,
)
```

**2. Register the configuration schema.** For an isolated resolver test, add this spec to a fresh registry and pass that registry explicitly:

```python
from pi_rua.core.resolver import resolve_harness
from pi_rua.embodied.registry import default_tool_config_registry

registry = default_tool_config_registry()
registry.register(PROBE_SURFACE_CONFIG_SPEC)
# protocol, benchmark and model are the already-loaded configuration mappings.
resolved = resolve_harness(
    protocol,
    benchmark=benchmark,
    model=model,
    harness_overrides={
        "mcp_tools": {"probe_surface": {"enabled": True, "max_force_n": 12.5}}
    },
    tool_registry=registry,
)
```

That local registration affects only this registry instance. For production `./exp` resolution and frozen-bundle reloads, export the spec from the appropriate embodied family and include it in `default_tool_config_registry()`. Keep `enabled: false` and `is_baseline_v2=False` for a new opt-in capability so unrelated baseline configurations remain unchanged.

**3. Compose the provider in a compatible session.** This excerpt assumes the fixture's `CustomProbeProvider` class has been loaded and existing providers have already been constructed:

```python
# Inside a configure_tools(session) callback, after obtaining the verified
# bundle, validating actual capabilities and constructing existing providers:
config = resolved.mcp_tools.config_for("probe_surface")
probe_provider = CustomProbeProvider(
    allow_probe=config.enabled,
    max_force_n=config.max_force_n,
)
return (*existing_providers, probe_provider)
```

`gripper.configure_tools` shows how a real callback loads the verified bundle, probes capabilities and assembles existing providers. `PreparedEpisodeSession` consumes the callback's returned tuple as `tool_providers`. The test provider's preparation hook omits its tool when `allow_probe` is false. A production provider must connect to its typed episode/service bindings, enforce its configured limits during execution, and handle unavailable capabilities; the fixture only records synthetic calls.

**4. Activate the registered tool.** After registry and compatible session composition are implemented, add this fragment to the experiment's existing `harness_overrides` mapping:

```yaml
harness_overrides:
  mcp_tools:
    probe_surface:
      enabled: true
      max_force_n: 12.5
  execution:
    context_policy: identity
```

Before those code changes, the default resolver rejects `probe_surface` as unregistered. After them, rebuild with `./exp rebuild --allow-legacy-base --test`, plan the recipe, and inspect the runtime effective-harness audit and exposed tool schemas during a real episode. A declared tool in the plan alone does not prove its handler was composed or that its physical operation works.

**5. Validate the integration.** Test enabled and unavailable cases, argument rejection, execution limits and model-visible output. For an opt-in capability, leaving it disabled should preserve existing behavior and harness fingerprints. Keep the production provider in its embodied family and native operations behind typed service bindings. A successful tool return is not a benchmark success signal.

For a complete CPU example of configuration registration through execution and startup audit, read and run `test_single_file_custom_tool_end_to_end`:

```bash
uv run --no-sync python -m pytest \
  tests/pi_rua/embodied/test_tool_extensibility.py -k single_file_custom_tool_end_to_end
```

This exercises fixtures through config resolution, asset hashing, schema validation, the executor, output projection and audit artifacts. It does not move a physical robot or establish simulator task success. See [Development Boundaries](../concepts/development.md#add-a-tool-or-capability) for shared tool and service responsibilities.

## 3. Add an Environment Adapter

This is an implementation checklist, not a runnable adapter skeleton. A new environment needs real native execution, observation and lifecycle behavior before it can run an evaluation. Start from an existing integration with matching control semantics, rather than copying an unrelated robot's assumptions.

| Responsibility | Concrete starting point |
| --- | --- |
| Integration options and lifecycle | `IntegrationSpec`, `IntegrationOptions`, `IntegrationSession` |
| Lazy discovery | `load_integration` imports `pi_rua.envs.adapters.<name>` and requires `get_integration_spec()` |
| Shared gripper-family composition | `RoboUse integration` and `gripper.py` |
| Native commands and observations | `EnvironmentBackend` and the environment service contracts |
| Acknowledged state and ownership | `Prepared episode lifecycle` |
| CPU backend fixture | `tests/pi_rua/envs/test_environment_validation_and_telemetry.py` |

Implement in this order:

1. Define an accurate environment description: arm/device names, supported commands, units and frames, camera properties, calibration and limits. An unsupported optional capability must remain unavailable.
2. Implement the native backend and observation conversion. Keep native dependencies in the environment process. Validate commands before execution and return acknowledged state/receipts; do not implement model-facing tool loops here.
3. Expose `get_integration_spec()` in the adapter package, provide `create_session`, and register typed options through `config_model` where needed. Compose shared tool providers and reuse the prepared lifecycle. Separate official task evaluation from model-visible feedback.
4. Test startup, observation consistency, invalid commands, missing capabilities, interruption, finalization and cleanup with a CPU fixture. For uncertain execution or lost acknowledgements, test reconciliation rather than blindly retrying a physical command.
5. Add deployment/install support if appropriate, a benchmark config, a taskset, a single-episode experiment, and a setup guide. Document assets/licenses and whether the runtime is managed or must be prepared externally.
6. Once native prerequisites exist, run its doctor and a single episode, inspect observations and outcome artifacts, and record the tested versions. Keep the adapter's status experimental until that evidence is available.

Exercise the existing CPU backend fixture and layering gate:

```bash
uv run --no-sync python -m pytest \
  tests/pi_rua/envs/test_environment_validation_and_telemetry.py \
  tests/pi_rua/core/test_layer_boundaries.py
```

Add equivalent tests for your adapter. Passing the existing fixture establishes that the fixture's contracts still work; it does not validate the new native runtime. Follow [Environment Extension Boundaries](../concepts/development.md#add-an-environment-to-an-existing-family) when implementing capabilities beyond an existing tool family.

## Submit Reviewable Evidence

For source changes, rebuild the Thin Overlay before testing live experiments and complete the checks required by `CONTRIBUTING.md`. Include the changed configuration, compatibility impact, exact CPU test results, and any separately run doctor/preflight/episode results in the PR. State missing native or endpoint checks explicitly. Update the guide, generated reference inputs and release notes when public behavior changes.
