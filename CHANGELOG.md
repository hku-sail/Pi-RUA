# Changelog

All notable changes to Pi-RUA are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- MkDocs Material documentation site (`mkdocs.yml`, `docs/`) with English `./exp`-first information architecture, auto-generated CLI / `@tool` / Config Schema / Benchmark Matrix references, `docs/_examples/` pytest-verified examples, and build-time `/llms.txt` & `/llms-full.txt` exports.
- Architecture Decision Records (`docs/adr/`) starting with ADR-0001 (5-Layer Unidirectional Package DAG & Workspace Boundaries).
- Unified GitHub Actions documentation CI/CD workflow with strict build validation and `mike` versioned publishing.

### Changed
- Consolidated VLM provider guides into `docs/guides/models.md` and separated machine-local notes out of public documentation.
- Standardized `pi-rua` public documentation to reflect the current `./exp` CLI, typed `pi-rua --episode-spec` runner, and `pi_rua` Python SDK without legacy CLI subcommands.

### Fixed
- Trajectory packing now marks a content match as ambiguous when another call lists the same result among several candidates. This prevents attaching contested physics steps, robot state, or camera calibration to the wrong call.

## [0.1.1] - 2026-11

### Added
- Strict 5-layer unidirectional DAG in `src/pi_rua` (`core → runtime → embodied → envs → interfaces`) with AST boundary enforcement.
- Declarative `@tool` + Pydantic `ToolMetadata` registration and lazy provider backend routing.
- Multi-benchmark `./exp` orchestration across LIBERO (Plus/PRO), RoboCasa, ManiSkill 3, RoboTwin 2.0, CALVIN, and Habitat R2R-CE with `dynamic_worklist` scheduling and immutable Thin Overlays.
- Standalone `uv` workspace packages for `tools/exp_runner`, `tools/viewer` (Online Dashboard / Experiments Hub / 3D Trace Viewer), and `tools/traj_store` (ATIF-v1.8 Parquet store).
- External zero-rebuild `context/prompts/` and `context/skills/` assets frozen per run into `harness_sha256`.
