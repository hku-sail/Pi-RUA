# Reference

Auto-generated single-source-of-truth (SSOT) references derived directly from the codebase at documentation build time, plus release history and AI-agent exports.

> **Viewing directly on GitHub or in a local checkout?** The four generated reference pages below (`cli-exp.md`, `tools.md`, `config-schema.md`, `engine-and-sdk.md`) are synthesized virtually at build time by [`scripts/docs/gen_reference.py`](../../scripts/docs/gen_reference.py) and are not checked in as static files. Run `uv run --group docs mkdocs serve` to browse them locally (or read [`CHANGELOG.md`](../../CHANGELOG.md) directly).

---

## Reference Pages

- **[`./exp` Unified CLI](cli-exp.md)** — Primary user-facing CLI for environment provisioning, model checks, experiment planning/launching, live dashboards, and `./exp traj` trajectory storage.
- **[Embodied Tools (`@tool`)](tools.md)** — Static introspection of all perception, manipulation, skill, navigation, and episode-lifecycle tools, execution policies, and parameter schemas.
- **[Configuration & Schema](config-schema.md)** — Strict Pydantic v2 field tables for `EpisodeRunSpec`, `HarnessSpec`, `McpToolsPolicy`, and the auto-generated Benchmark Capability Matrix.
- **[Engine CLI (`pi-rua`) & Python SDK](engine-and-sdk.md)** — Secondary reference for the single-episode `pi-rua --episode-spec` runner and public `pi_rua` Python SDK exports.
- **[Changelog](changelog.md)** — Release notes and unreleased highlights.

---

## AI-Friendly Documentation (`llms.txt`)

Every build publishes machine-readable Markdown endpoints for coding agents and LLM tools:

- **`/llms.txt`** — Structured index (`llmstxt.org` format) grouping all public documentation pages with one-line summaries.
- **`/llms-full.txt`** — Complete concatenated Markdown corpus of all public pages in a single file.
- **Per-page raw Markdown** — Append `index.md` to any page URL (or click **Copy as Markdown** in the page header) to retrieve clean source Markdown.
