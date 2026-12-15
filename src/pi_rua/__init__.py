"""pi-rua — A robot agent built on Codex and Claude Code."""

from pi_rua.core.version import __version__

# Keep version/help and record readers independent of planner and native runtimes.
_EXPORTS = {
    "SessionConfig": ("interfaces.config", "SessionConfig"),
    "AgentConfig": ("interfaces.config", "AgentConfig"),
    "Session": ("interfaces.session", "Session"),
    "run": ("interfaces.session", "run_session"),
    "ToolClient": ("runtime.tools.client", "ToolClient"),
    "ToolJob": ("runtime.tools.client", "ToolJob"),
    "ToolOutput": ("core.tool_contracts", "ToolOutput"),
    "RunResult": ("runtime.artifacts.records", "RunResult"),
    "RunRecord": ("runtime.artifacts.records", "RunRecord"),
    "SetupConfig": ("envs.deployment.config", "SetupConfig"),
    "DeploymentConfig": ("envs.deployment.config", "DeploymentConfig"),
    "Deployment": ("envs.deployment.manager", "Deployment"),
    "setup": ("envs.deployment.setup", "setup"),
    "deploy": ("envs.deployment.manager", "start_deployment"),
}
__all__ = ["__version__", *_EXPORTS]


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(f"{__name__}.{module}"), attribute)
    globals()[name] = value
    return value
