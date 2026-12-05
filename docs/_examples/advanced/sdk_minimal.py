"""Minimal Python SDK example constructing SessionConfig and AgentConfig."""

from __future__ import annotations

from pathlib import Path

from pi_rua import AgentConfig, SessionConfig, run


def build_session_config() -> SessionConfig:
    """Build a secret-free SessionConfig for a prepared environment server."""
    agent = AgentConfig(
        model="deepseek-flash",
        agent_backend="codex",
        provider_profile="passthrough.responses",
        provider_url="https://api.deepseek.com",
        reasoning_effort="high",
        context_policy="identity",
    )
    return SessionConfig(
        integration="robouse",
        harness_spec=Path("work_dirs/libero/demo_run/resolved_harness.json"),
        env_url="http://127.0.0.1:19690",
        agent=agent,
        integration_options={
            "task": "libero-goal-7",
            "seed": 0,
        },
        output_dir=Path("outputs/sdk_demo"),
    )


if __name__ == "__main__":
    config = build_session_config()
    result = run(config)
    print(
        f"Episode finished: agent_finished={result.agent_finished}, "
        f"task_success={result.task_success}, session_dir={result.session_dir}"
    )
