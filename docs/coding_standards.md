# Repository Engineering & Coding Standards

> Single source of truth for coding agents and contributors working in **Pi-RUA** (`pi-rua`).
> Every rule here maps to an automated gate (`ruff`, `pyright`, AST boundary checks, or `pytest`/`unittest`).

---

## 1. Architecture & Strict Dependency DAG

### 1.1 `src/pi_rua` 5-Layer Unidirectional DAG
Dependencies may only flow downward (enforced by `tests/pi_rua/core/test_layer_boundaries.py`):

```text
Layer 4: interfaces/   (CLI, config wiring, session assembly)
   ↓
Layer 3: envs/         (adapters, services, deployment, observation)
   ↓
Layer 2: embodied/     (perception, manipulation, navigation, episode, skills, tools)
   ↓
Layer 1: runtime/      (agents, provider gateway, context policies, execution, artifacts, telemetry)
   ↓
Layer 0: core/         (pure domain specs, contracts, resolver, constants — zero heavy deps)
```

- **Hard rules**:
  - `core/` must never import heavy/runtime libraries (`numpy`, `PIL`, `fastapi`, `uvicorn`, agent SDKs) or higher layers.
  - `runtime/` must never hardcode `embodied/` tool names or robot-specific payload keys (use `ToolMetadata.tags`, `ToolExecutionPolicy`, and `compact_fn` hooks instead).
  - `embodied/` must never import concrete simulator SDKs or `envs/adapters/<sim>/`.

### 1.2 Workspace Package DAG (`uv` workspace)
```text
pi-rua (src/pi_rua)  ◀──  tools/traj_store
       ▲                        ▲
       ├────────────────── tools/exp_runner
       │                        ▲
       └────────────────── tools/viewer
```
- `pi-rua` and `pi-rua-runtime` wheels must remain pure (never bundle `exp_runner`, `viewer`, or `traj_store`).
- Never introduce reverse imports from `src/pi_rua/` into `tools/*`.

---

## 2. Extension Rules (Single Source of Truth)

- **Add an MCP Tool (1-file rule)**: Declare a Pydantic `args_model` (`extra="forbid"`), register `ToolConfigSpec`, and use `@tool(...)` in `src/pi_rua/embodied/`. JSON Schema is derived automatically from Pydantic; do **not** hand-write duplicate JSON Schema dicts or run double validation (`jsonschema` + Pydantic).
- **Add a Model Provider Backend**: Place under `src/pi_rua/runtime/provider/backends/<vendor>/<protocol>.py`, inherit `FlatResponsesAdapter` where applicable, and register lazily via `runtime/provider/registry.py`. Reuse shared constants from `pi_rua.core.constants`.
- **Edit Prompts / Skills / Configs (No Rebuild)**: Put robot prompts in `context/prompts/`, skills in `context/skills/<name>/SKILL.md`, and declarative YAML in `configs/{benchmarks,tasksets,protocols,models,experiments}/`. Every experiment YAML under `configs/experiments/` must explicitly declare `harness_overrides.execution.context_policy`.
- **Keep `harness_sha256` Invariant on Refactors**: Non-behavioral refactors must preserve bit-for-bit `ResolvedHarness` / `harness_sha256` across baseline configs.

---

## 3. Python Style, Typing & Static Checks

All tool configs live in root `pyproject.toml` (do **not** add `.flake8`, `.isort.cfg`, or `mypy.ini`):

- **Runtime target**: Python 3.11+, max line length `120`, always include `from __future__ import annotations` in new/edited modules.
- **Lint & Complexity (`ruff` + C901 ratchet)**:
  - Selected rules: `E, F, I, B, UP, S110, C90` (with `E501` ignored; imports sorted by Ruff/isort; no unused imports/vars; modern Python 3.11+ typing syntax `list[str]`, `X | None`).
  - McCabe complexity ceiling: `max-complexity = 25` (target **≤ 15** for new/refactored functions).
  - **Zero-exemption C901 ratchet (`0/0`)**: CI enforces `BUDGET = 0` across `src/`, `tools/`, `scripts/`, and `docker/` (excluding `tests/`)—zero `# noqa: C901` exemptions, zero bare `# noqa`, and zero file-level `# ruff: noqa` bypasses are permitted.
  - Keep modules focused (~150–450 lines); split god-files by sub-domain instead of appending branches.
- **Type Checking (`pyright`)**:
  - Runs in `standard` mode across all **8 checked source roots** configured in `pyproject.toml`:
    - 5 engine layers under `src/pi_rua/`: `core`, `interfaces`, `embodied`, `runtime`, `envs`
    - 3 workspace tool packages: `tools/exp_runner/exp_runner`, `tools/viewer/viewer`, `tools/traj_store/traj_store`
  - Optional simulator/workspace runtime imports are relaxed via per-environment `reportMissingImports = "none"` overrides on `src/pi_rua/envs/adapters` and `tools/traj_store` so pure-CPU typechecking runs cleanly in CI without GPU simulator wheels.
- **Data Models**: Use Pydantic v2 with `ConfigDict(extra="forbid")` on config/contract models so unknown YAML keys fail fast.
- **Logging**: Use `logging.getLogger(...)` in library code; reserve `print()` strictly for CLI entrypoints (`tools/exp_runner/exp_runner/cli/`, `scripts/`, scratch tools).

---

## 4. Error Handling & Reliability Red Lines

- **Zero silent exception swallowing**:
  - **Forbidden**: `except BaseException: pass` (never swallow `KeyboardInterrupt` / `SystemExit`).
  - **Forbidden**: unexplained `except Exception: pass` (`ruff` `S110`). Catch specific exception types; on best-effort teardown/cleanup paths, log `logger.debug("...: %s", exc)` with a brief reason.
- **Import purity**: Importing a package (`__init__.py`) must never mutate `sys.path`, spawn subprocesses, or perform network/disk writes. Keep CLI entrypoints in dedicated `cli.py` / `__main__.py`.
- **Network-FS safe persistence (and future SQLite stores)**: `exp_runner` persists dynamic run state via a filesystem ledger (`AttemptStore` under `tools/exp_runner/exp_runner/run_store/`) rather than SQLite. For any future SQLite store introduced in this repository, never default to `WAL` mode (unsafe on shared network filesystems): use `journal_mode=DELETE`, wrap connections with `contextlib.closing()`, and separate read-only (`uri=True`, `mode=ro`) vs read-write connections.
- **No speculative abstractions**: Minimum code that solves the task. Touch only what is required; clean up orphans you introduce, leave unrelated code intact.

---

## 5. Testing & Naming Conventions

- **Mirrored layout**:
  - `tests/pi_rua/{core,runtime,embodied,envs,interfaces}/` mirrors `src/pi_rua/`'s 5 layers.
  - `tests/exp_runner/`, `tools/viewer/tests/`, `tools/traj_store/tests/` test their respective workspace packages.
- **Subsystem naming only**: Name test files after the contract/subsystem under test (e.g., `test_tool_extensibility.py`, `test_slot_runner_and_store.py`, `test_recovery_and_faults.py`). **Never** name tests after milestones or PR rounds (`test_phase_*`, `test_fix_r*`, `test_step1a_*`, `test_stage2_*`).
- **Bug fixes & features**: Write a regression test reproducing the bug or verifying the new contract before marking done.

---

## 6. Build, Thin Overlay & Experiment Safety

- **When to rebuild**:
  - Edits to `src/pi_rua/**` or `tools/exp_runner/**` → run `./exp rebuild --allow-legacy-base --test` to publish a new immutable Thin Overlay snapshot (never overwrite an active running batch's environment).
  - Edits only to `configs/**`, `context/**`, `tools/viewer/**`, or `docs/**` → **no rebuild required**.
- **Git hygiene**: Never commit `work_dirs/`, `EXPERIMENTS.md`, `.env`, API keys, tokens, or gitignored private/internal documentation.

---

## 7. Documentation Sync & Public/Internal Isolation

- **Same-turn sync**: Any change to directory layout, `./exp` / `pi-rua` CLI flags, config schema, or module boundaries must update affected `README.md` / `docs/` in the same turn.
- **Diátaxis separation**:
  - `README.md`: concise landing & navigation only (**must remain ≤ 150 lines**).
  - `docs/guides/` & `docs/concepts/`: active operational and architecture docs (point to `./exp --help` / `./exp recipes` instead of hand-copying drift-prone tables).
  - `docs/adr/`: immutable architectural decision records (append-only).
  - `handoff/`: temporary plans, reviews, and run reports.
- **Public vs internal isolation**: Keep `README.md`, `docker/README.md`, and tracked `docs/` strictly public-safe. Keep internal cluster/network/gateway/enterprise docs strictly in gitignored private locations and never link or mention them from public files.

---

## 8. Definition of Done (Mandatory Verification Gate)

### CI Pure-CPU Gates (`.github/workflows/ci.yml`)

Every pull request and push to `master` runs six pure-CPU CI jobs:

1. **Lint & Complexity**: `ruff check src tests tools scripts docker` plus the `0/0` C901 ratchet (`max-complexity = 25`, zero `# noqa: C901`, zero bare/file-level `noqa` bypasses).
2. **Typecheck**: `uv run pyright` in `standard` mode across all 8 checked source roots (`src/pi_rua/{core,interfaces,embodied,runtime,envs}` and `tools/{exp_runner,viewer,traj_store}`).
3. **Architecture DAG & Repo Hygiene**: `tests/pi_rua/core/test_layer_boundaries.py`, `tests/pi_rua/core/test_docs_integrity.py`, and `tests/pi_rua/core/test_repo_hygiene.py`.
4. **Unit Tests (core / docs / docker / viewer)**: Pure-CPU suites (`-m "not internal and not gpu"`) covering `tests/pi_rua`, `tests/docs` (doc example & reference generator parity), `tests/docker`, and `tools/viewer/tests`.
5. **Unit Tests (exp_runner / traj_store)**: Pure-CPU suites covering `tests/exp_runner` and `tools/traj_store/tests` in an isolated workspace environment with `pyarrow`, `duckdb`, and `atif`.
6. **Packaging Smoke**: `scripts/release/prepare.py` builds `pi-rua` and `pi-rua-runtime` wheels strictly from sdist, then verifies clean-venv imports, `py.typed`, embedded upstream license files, CLI entrypoints, and runtime-wheel isolation (`exp_runner` / `openai_codex` excluded).

### Local Verification Commands

Before finishing any code or doc task, run the relevant checks (and report exact results):

```bash
# 1. Lint & static typing across all 8 source roots (when Python files changed)
ruff check src tests tools scripts docker
pyright

# 2. Boundary, doc integrity & repo hygiene gates (fast, <3s)
PYTHONPATH=src:tools/exp_runner:tools/viewer:tools/traj_store python3 -m pytest -q \
  tests/pi_rua/core/test_layer_boundaries.py \
  tests/pi_rua/core/test_docs_integrity.py \
  tests/pi_rua/core/test_repo_hygiene.py

# 3. Doc example & generator parity (when docs or example configs changed)
PYTHONPATH=src:tools/exp_runner:tools/viewer:tools/traj_store python3 -m pytest -q tests/docs

# 4. Full Thin Overlay build + test suite (required whenever src/pi_rua or tools/exp_runner changed)
./exp rebuild --allow-legacy-base --test

# 5. Config / recipe dry-run (when configs/ or context/ changed)
./exp plan <changed_experiment_yaml>
```
