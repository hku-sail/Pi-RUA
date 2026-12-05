# Architecture Decision Records (ADRs)

Architecture Decision Records capture significant, immutable design decisions made during the evolution of Pi-RUA.

## Conventions

- Records live in `docs/adr/` and follow `NNNN-kebab-case.md` naming.
- ADRs are **append-only**: when a decision is later reversed or replaced, add a new ADR that supersedes the old record rather than rewriting history.
- Temporary plans, iteration notes, and run reports belong in `handoff/` (never linked from public documentation).

## Index

| ID | Decision | Status | Date |
|---|---|---|---|
| [ADR-0001](0001-five-layer-unidirectional-dag.md) | 5-Layer Unidirectional Package DAG & Workspace Boundaries | Accepted | 2026-11 |
