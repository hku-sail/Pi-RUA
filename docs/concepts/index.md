# Concepts & Architecture

These pages explain the design behind Pi-RUA. For a runnable configuration walkthrough, start with [One Config, One Harness](../guides/one-config-one-harness.md).

## Understand the System

- [Design Principles](design-principles.md) — Observation constraints, reproducibility, and modularity.
- [Five-Layer Architecture](architecture.md) — Dependency boundaries and execution flow.
- [Codex Inference Loop](codex-inference-loop.md) — Model requests, tool execution, and recorded inputs.
- [Environment Integrations](integrations.md) — Adapter contracts, tool families, and coordinate conventions.
- [Architecture Decisions](../adr/index.md) — The reasoning behind major design choices.

## Extending or Contributing?

See the **Development** section for hands-on implementation guides:

- [Extension Recipes](../guides/extending.md) — Add a model adapter, tool, or environment.
- [Development Boundaries](development.md) — Find the owning package and validation checklist.
- [Coding Standards](../coding_standards.md) · [Release Readiness](release-readiness.md)
