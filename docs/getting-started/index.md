# Getting Started

Get from a fresh checkout to your first live robot-agent evaluation in three steps.

## How Pi-RUA Fits Together (1-Minute Overview)

An experiment recipe (`configs/experiments/<benchmark>/*.yaml`) composes four reusable YAML building blocks. When you run `./exp launch`, Pi-RUA resolves and freezes those assets into a reproducible run directory.

![Pi-RUA One Config, One Harness Workflow](../assets/workflow-one-config.svg)

| What you edit | Where it lives | Rebuild needed? |
| --- | --- | --- |
| Experiment YAML, models, tasksets, protocols | `configs/` | **No** — applies to new runs immediately |
| Prompts and skills | `context/{prompts,skills}/` | **No** — frozen per new run |
| Python engine or orchestrator | `src/pi_rua/`, `tools/exp_runner/` | **Yes** — run `./exp rebuild --allow-legacy-base` |

## Follow These Three Guides

!!! tip "Prefer automated setup?"
    Start with the **[Agent Install Guide](../INSTALL_AGENT.md)** to let Codex, Claude Code, Cursor, Antigravity, or another coding agent handle setup using a ready-to-copy prompt.

1. **[Installation](installation.md)** — Install the planner workspace and the recommended first simulator (LIBERO).
2. **[First Evaluation](quickstart.md)** — Run `plan`, `doctor`, `preflight`, and `launch`, then inspect the trace in the Dashboard.
3. **[Workspace Overview](workspace-overview.md)** — Glossary, the five workspace zones, and how immutable Thin Overlays work.
