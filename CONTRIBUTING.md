# Contributing to Pi-RUA

Thank you for your interest in contributing! This repository uses strict, automated quality gates to keep the 5-layer `pi_rua` harness, `./exp` orchestrator, and public documentation clean and reliable.

---

## 1. Development Environment Setup

Prerequisites: Linux (x86_64) or macOS (for planner/tests/docs), Python **3.11+**, and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone <repo-url>
cd <repo-dir>

# Install the project and development/documentation dependencies
uv sync --extra dev --group docs

# CPU-only entry checks: no simulator installation or model credentials needed
uv run --no-sync python -m pytest \
  tests/pi_rua/core/test_layer_boundaries.py \
  tests/pi_rua/core/test_docs_integrity.py tests/docs/
uv run --no-sync mkdocs build --strict
```

Run commands from the repository root. Dependency installation requires network access; the entry checks use local fixtures and need no GPU or model credentials. Passing them verifies software contracts, not simulator rendering or model availability.

If you are iterating on `src/pi_rua/` or `tools/exp_runner/` alongside live `./exp` experiments on a GPU machine, publish an isolated immutable Thin Overlay (~10s) so active runs are never disturbed:

```bash
./exp rebuild --allow-legacy-base --test
```

Changes to `configs/` and `context/` apply to new runs without rebuilding; existing runs retain their frozen configuration and assets. Viewer and trajectory-store changes need no execution-overlay rebuild; restart the relevant process to load code changes. Documentation changes require rebuilding the documentation site.

---

## 2. Architecture & Code Rules

Before making structural changes, review:

- [5-Layer Architecture](docs/concepts/architecture.md) — strict downward DAG (`interfaces → envs → embodied → runtime → core`), enforced by AST tests.
- [Development Boundaries](docs/concepts/development.md) — where to place new tools, model providers, environment adapters, and context policies.
- [Coding Standards](docs/coding_standards.md) — Ruff rules, tiered Pyright strictness, error-handling red lines, and test naming conventions.

Key rules to keep in mind:

1. **Add an embodied tool in one place**: Define a Pydantic `args_model` (`extra="forbid"`) and `@tool(...)` in `src/pi_rua/embodied/`; never hand-duplicate JSON Schema dicts or hardcode tool names in `src/pi_rua/runtime/`.
2. **Preserve `uv` workspace direction**: `tools/*` may depend on `pi-rua`, never the reverse.
3. **Never commit secrets or local artifacts**: Keep `work_dirs/`, API keys, local credentials, and private/internal notes out of git.
4. **English public documentation**: All tracked public docs under `README.md`, `CONTRIBUTING.md`, `docker/README.md`, and `docs/` must be written in English and stay free of internal or machine-local paths.

---

## 3. Verification by Change

Run the entry checks above, then select additional checks for your change. Record exact commands and results in the PR, including unavailable checks and their prerequisites.

| Change | Additional evidence |
| --- | --- |
| Documentation | Strict build and docs checks; validate the recipe or CLI example actually shown |
| Python behavior | Lint/type checks and focused regression tests for the affected subsystem |
| `src/pi_rua/` or `tools/exp_runner/` | Full Thin Overlay build and tests under the [coding standards](docs/coding_standards.md#8-definition-of-done-mandatory-verification-gate); this requires the configured base environments |
| Configs or robot context | `./exp plan <changed_experiment_yaml>` with the execution environment prepared; disclose any intentional change to task coverage or harness fingerprint |
| Native environment or model integration | Applicable local tests plus doctor/preflight evidence when the GPU, assets, or endpoint are available; state when those checks were not run |

For Python changes, run lint and type checks, then the focused subsystem tests:

```bash
uv run --no-sync ruff check src tests tools scripts
uv run --no-sync pyright
uv run --no-sync python -m pytest <affected_test_file_or_directory>
```

The broader suite is `uv run --no-sync python -m pytest`; viewer and trajectory-store tests live under `tools/`. These suites may require dependencies beyond the CPU entry checks. Follow the [coding standards](docs/coding_standards.md#8-definition-of-done-mandatory-verification-gate) for the full build/test gate when execution code changes.

## 4. Choosing an Extension Point

Follow [Extension Recipes](docs/guides/extending.md) for concrete files and focused CPU checks.

- **Model provider:** Start with `src/pi_rua/runtime/provider/` and a profile under `configs/models/`. Test request/response translation and credentials resolution locally before an endpoint preflight.
- **Embodied tool:** Start with `src/pi_rua/embodied/` and the [tool extension guide](docs/concepts/development.md#add-a-tool-or-capability). Test schemas, feedback, and capability selection without importing a concrete simulator into the shared tool.
- **Environment adapter:** Start with `src/pi_rua/envs/adapters/` and [environment integration steps](docs/concepts/development.md#add-an-environment-to-an-existing-family). Add a minimal recipe and a setup/doctor guide; distinguish availability of the adapter from runtime validation.

Discuss broad API or architecture changes in an issue before investing in a large implementation. Small documentation fixes and reproducible bug fixes can go directly to a PR. Preserve existing callers unless the change explicitly includes a migration path. For renamed config fields, changed defaults, CLI changes, or altered result interpretation, describe the old and new behavior and update examples and release notes together.

## 5. Reporting Problems

Use the bug-report template for a reproducible failure and the feature-request template for a proposed capability. Include the commit/version, platform, relevant runtime/provider, minimal recipe, exact command, expected and observed behavior, and a short sanitized error excerpt. State whether failure occurs during planning, environment setup, model preflight, execution, or reporting.

Review attachments before posting: raw run directories can contain source configuration, credentials, private endpoints, task content, and model exchanges. See [Sharing Results](docs/guides/reproducibility.md#sharing-a-run-safely). Do not open a public issue containing an exploit or secret; use the repository's private vulnerability-reporting channel if one is available.

Pi-RUA code is MIT licensed. Contributions that import code, assets, or examples from another project must preserve the applicable attribution and license; do not assume simulator datasets inherit the repository license.

---

## Writing Documentation

- Lead with the outcome and required environment, assets, or credentials.
- Show a runnable example, followed by the expected output or evidence of success.
- Keep configuration choices visible. When a code block declares an example source marker, keep its content synchronized with that source.
- Put optional settings and advanced implementation details after the main workflow.
- Link to the next task and the authoritative reference instead of duplicating field lists or command documentation.

## 6. Pull Request Checklist

- [ ] Changes are scoped cleanly and follow the 5-layer DAG (`test_layer_boundaries.py` passes).
- [ ] New features or bug fixes include focused regression tests named after the subsystem (never milestone/PR round names).
- [ ] CLI flags, config schemas, directory layout, or public doc changes are updated in the same PR and pass `mkdocs build --strict` + `test_docs_integrity.py`.
- [ ] No API keys, local machine paths, `work_dirs/`, or internal-only references appear in the diff.
- [ ] Compatibility changes include migration guidance and release notes; benchmark claims distinguish tests from real evaluations.
- [ ] Validation commands, results, and any missing GPU/API/asset checks are recorded in the PR.
