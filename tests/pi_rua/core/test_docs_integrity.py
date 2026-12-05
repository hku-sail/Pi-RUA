"""Mechanical integrity checks for active repository documentation (Architecture v2.2)."""

from __future__ import annotations

import argparse
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DOCS_ROOT = REPO_ROOT / "docs"
ADR_ROOT = DOCS_ROOT / "adr"
INTERNAL_ROOT = DOCS_ROOT / "internal"
HANDOFF_ROOT = REPO_ROOT / "handoff"

_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\n]+)\)")
_EXP_CMD_RE = re.compile(r"(?:^|[\s`])\.\/exp\s+([a-z][a-z0-9_-]*)\b")
_INTERNAL_REF_RE = re.compile(r"(?:docs/internal(?:/|\b)|(?:\.\./)+internal/)")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ADR_FILENAME_RE = re.compile(r"^\d{4}-[a-z0-9-]+\.md$")
_ADR_STATUS_RE = re.compile(r"^[-*]?\s*(?:\*\*)?Status(?:\*\*)?\s*:", re.MULTILINE)
_ADR_DATE_RE = re.compile(r"^[-*]?\s*(?:\*\*)?Date(?:\*\*)?\s*:", re.MULTILINE)

# Core corporate-infrastructure & personal-path patterns forbidden across ALL public tracked
# directories (shared with test_repo_hygiene.py).
CORPORATE_INFRA_LEAKAGE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("internal corporate domain", re.compile(r"bytedance\.net|byted\.org|sys-proxy-rd-relay|seed-code-router|ark-cn-beijing", re.IGNORECASE)),
    ("internal cluster/machine path", re.compile(r"hdfs://haruna|/opt/tiger|/home/tiger|/mnt/bn/|/etc/tce_dynamic|\brayyang\b|ByteFS")),
    ("personal local proxy", re.compile(r"127\.0\.0\.1:7890|\bmihomo\b", re.IGNORECASE)),
    ("personal credential/script path", re.compile(r"(?:~|\$HOME)/\.config/(?:qwen|deepseek|modelhub|fangzhou_ark)/|\benv_token_plan\.sh\b|\bstart_codex_qwen\.sh\b")),
)

# Enterprise / internal-only and personal-machine patterns forbidden in public active docs
# (README.md, CONTRIBUTING.md, docker/README.md, docs/** excluding docs/internal/ & docs/adr/)
ENTERPRISE_LEAKAGE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    *CORPORATE_INFRA_LEAKAGE_RULES,
    ("internal platform/CLI", re.compile(r"\bmerlin-cli\b|\blark-cli\b|\.mojo/skills|\bCode Router\b|\bModelHub\b|火山方舟|fangzhou_ark|\bZTI_AUTO\b")),
    ("internal model config ID", re.compile(r"\bcr_gpt_?61_sol\b|\bcr_deepseek_|\bmodelhub_gpt_61_sol\b|\bark_deepseek_v41\b")),
)

LEGACY_PI_RUA_CLI_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("removed legacy pi-rua subcommand", re.compile(r"\bpi-rua\s+(?:setup|run|monitor)\b")),
    ("removed legacy python -m pi_rua setup", re.compile(r"\bpython(?:3(?:\.\d+)?)?\s+-m\s+pi_rua\s+setup\b")),
    ("removed legacy deploy env command", re.compile(r"\bdeploy\s+env\b")),
)

OBSOLETE_DOC_PATHS = (
    "src/harness/",
    "src/exp_runner/",
    "uni_robot_agent/integrations/",
    "../uni_robot_agent/",
    "tools/dashboard/",
    "tools/trace_viewer/",
    "docs/harness/",
    "docs/libero_install.md",
    "docs/robotwin_install.md",
    "docs/qwen_api.md",
    "docs/deepseek_api_vision_prefill_codex.md",
)

# Historical release notes may legitimately mention removed commands or migrated paths.
_CHANGELOG_DOCS = frozenset({"CHANGELOG.md", "docs/reference/changelog.md"})

# Pages generated virtually at build time by mkdocs-gen-files (verified by `mkdocs build --strict`).
_VIRTUAL_GENERATED_DOCS: frozenset[Path] = frozenset(
    (DOCS_ROOT / rel).resolve()
    for rel in (
        "reference/cli-exp.md",
        "reference/tools.md",
        "reference/config-schema.md",
        "reference/engine-and-sdk.md",
    )
)

# Top-level `./exp` wrapper subcommands handled in the bash script before delegating to exp_runner.cli
_WRAPPER_SUBCOMMANDS = frozenset({"rebuild", "traj"})


def _iter_active_docs(*, include_readme: bool = True) -> list[Path]:
    docs: list[Path] = []
    if include_readme:
        for rel in ("README.md", "CONTRIBUTING.md", "CHANGELOG.md", "docker/README.md"):
            fp = REPO_ROOT / rel
            if fp.is_file():
                docs.append(fp)
    if DOCS_ROOT.is_dir():
        for path in sorted(DOCS_ROOT.rglob("*.md")):
            if ADR_ROOT in path.parents or INTERNAL_ROOT in path.parents:
                continue
            docs.append(path)
    return docs


def _extract_relative_targets(markdown_text: str) -> list[str]:
    stripped = _FENCED_CODE_RE.sub("", markdown_text)
    targets: list[str] = []
    for match in _MD_LINK_RE.finditer(stripped):
        raw = match.group(1).strip()
        if not raw:
            continue
        if raw.startswith("<") and ">" in raw:
            raw = raw[1 : raw.index(">")].strip()
        else:
            raw = raw.split()[0]
        if raw.startswith(("http://", "https://", "mailto:", "ftp://", "#")):
            continue
        target = raw.split("#", 1)[0].split("?", 1)[0].strip()
        if target:
            targets.append(target)
    return targets


def _known_exp_subcommands() -> set[str]:
    from exp_runner.cli.main import build_parser

    parser = build_parser()
    names: set[str] = set(_WRAPPER_SUBCOMMANDS)
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            names.update(action.choices.keys())
    return names


class DocsIntegrityTest(unittest.TestCase):
    def test_readme_is_concise_navigation_entry(self) -> None:
        readme = REPO_ROOT / "README.md"
        line_count = len(readme.read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(
            line_count,
            150,
            f"README.md should remain <=150 lines (got {line_count}); move long guides into docs/guides/.",
        )

    def test_relative_markdown_links_exist(self) -> None:
        broken: list[str] = []
        for doc_path in _iter_active_docs(include_readme=True):
            rel_doc = doc_path.relative_to(REPO_ROOT)
            text = doc_path.read_text(encoding="utf-8")
            for target in _extract_relative_targets(text):
                resolved = (doc_path.parent / target).resolve()
                if not resolved.exists() and resolved not in _VIRTUAL_GENERATED_DOCS:
                    broken.append(f"{rel_doc} -> {target}")
        self.assertEqual(
            broken,
            [],
            "Broken relative markdown links in active docs:\n  " + "\n  ".join(broken),
        )

    def test_active_docs_have_no_obsolete_paths(self) -> None:
        hits: list[str] = []
        for doc_path in _iter_active_docs(include_readme=True):
            rel_doc = doc_path.relative_to(REPO_ROOT)
            if rel_doc.as_posix() in _CHANGELOG_DOCS:
                continue
            for lineno, line in enumerate(doc_path.read_text(encoding="utf-8").splitlines(), start=1):
                for obsolete in OBSOLETE_DOC_PATHS:
                    if obsolete in line:
                        hits.append(f"{rel_doc}:{lineno}: obsolete path {obsolete!r}")
        self.assertEqual(
            hits,
            [],
            "Obsolete doc/code paths found in active docs:\n  " + "\n  ".join(hits),
        )

    def test_readme_exp_subcommands_exist_in_cli(self) -> None:
        valid = _known_exp_subcommands()
        readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        unknown: list[str] = []
        for lineno, line in enumerate(readme_text.splitlines(), start=1):
            for match in _EXP_CMD_RE.finditer(line):
                subcmd = match.group(1)
                if subcmd not in valid:
                    unknown.append(f"README.md:{lineno}: ./exp {subcmd}")
        self.assertEqual(
            unknown,
            [],
            f"Unknown ./exp subcommand(s) referenced in README.md (valid={sorted(valid)}):\n  " + "\n  ".join(unknown),
        )

    def test_active_docs_exp_subcommands_exist_in_cli(self) -> None:
        valid = _known_exp_subcommands()
        unknown: list[str] = []
        for doc_path in _iter_active_docs(include_readme=True):
            rel_doc = doc_path.relative_to(REPO_ROOT)
            for lineno, line in enumerate(doc_path.read_text(encoding="utf-8").splitlines(), start=1):
                for match in _EXP_CMD_RE.finditer(line):
                    subcmd = match.group(1)
                    if subcmd not in valid:
                        unknown.append(f"{rel_doc}:{lineno}: ./exp {subcmd}")
        self.assertEqual(
            unknown,
            [],
            f"Unknown ./exp subcommand(s) referenced in active docs (valid={sorted(valid)}):\n  " + "\n  ".join(unknown),
        )

    def test_active_docs_forbid_legacy_pi_rua_cli(self) -> None:
        hits: list[str] = []
        for doc_path in _iter_active_docs(include_readme=True):
            rel_doc = doc_path.relative_to(REPO_ROOT)
            if rel_doc.as_posix() in _CHANGELOG_DOCS:
                continue
            for lineno, line in enumerate(doc_path.read_text(encoding="utf-8").splitlines(), start=1):
                for label, pattern in LEGACY_PI_RUA_CLI_RULES:
                    match = pattern.search(line)
                    if match:
                        hits.append(f"{rel_doc}:{lineno}: {label} ({match.group(0)!r})")
        self.assertEqual(
            hits,
            [],
            "Removed legacy pi-rua CLI command(s) found in active docs (use ./exp or pi-rua --episode-spec):\n  "
            + "\n  ".join(hits),
        )

    def test_docs_internal_is_gitignored(self) -> None:
        gitignore_lines = [
            line.strip()
            for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        self.assertIn(
            "/docs/internal/",
            gitignore_lines,
            ".gitignore must ignore /docs/internal/ to keep enterprise docs isolated from the public repository.",
        )

    def test_public_docs_have_no_internal_references(self) -> None:
        hits: list[str] = []
        for doc_path in _iter_active_docs(include_readme=True):
            rel_doc = doc_path.relative_to(REPO_ROOT)
            text = doc_path.read_text(encoding="utf-8")
            for target in _extract_relative_targets(text):
                resolved = (doc_path.parent / target).resolve()
                if resolved == INTERNAL_ROOT.resolve() or INTERNAL_ROOT.resolve() in resolved.parents:
                    hits.append(f"{rel_doc}: link points into docs/internal/ ({target!r})")
            for lineno, line in enumerate(text.splitlines(), start=1):
                match = _INTERNAL_REF_RE.search(line)
                if match:
                    hits.append(f"{rel_doc}:{lineno}: references internal docs ({match.group(0)!r})")
        self.assertEqual(
            hits,
            [],
            "Public active docs must not reference docs/internal/ (one-way dependency rule):\n  " + "\n  ".join(hits),
        )

    def test_public_docs_have_no_handoff_links(self) -> None:
        handoff_root = HANDOFF_ROOT.resolve()
        hits: list[str] = []
        for doc_path in _iter_active_docs(include_readme=True):
            rel_doc = doc_path.relative_to(REPO_ROOT)
            text = doc_path.read_text(encoding="utf-8")
            for target in _extract_relative_targets(text):
                resolved = (doc_path.parent / target).resolve()
                if resolved == handoff_root or handoff_root in resolved.parents:
                    hits.append(f"{rel_doc}: link points into handoff/ ({target!r})")
        self.assertEqual(
            hits,
            [],
            "Public active docs must not link into handoff/:\n  " + "\n  ".join(hits),
        )

    def test_public_docs_have_no_enterprise_leakage(self) -> None:
        hits: list[str] = []
        for doc_path in _iter_active_docs(include_readme=True):
            rel_doc = doc_path.relative_to(REPO_ROOT)
            for lineno, line in enumerate(doc_path.read_text(encoding="utf-8").splitlines(), start=1):
                for label, pattern in ENTERPRISE_LEAKAGE_RULES:
                    match = pattern.search(line)
                    if match:
                        hits.append(f"{rel_doc}:{lineno}: {label} ({match.group(0)!r})")
        self.assertEqual(
            hits,
            [],
            "Enterprise/internal or personal content leaked into public active docs (move to docs/internal/):\n  "
            + "\n  ".join(hits),
        )

    def test_public_docs_are_english_only(self) -> None:
        hits: list[str] = []
        for doc_path in _iter_active_docs(include_readme=True):
            if doc_path.name == "README_zh.md":
                continue
            rel_doc = doc_path.relative_to(REPO_ROOT)
            for lineno, line in enumerate(doc_path.read_text(encoding="utf-8").splitlines(), start=1):
                match = _CJK_RE.search(line)
                if match:
                    hits.append(f"{rel_doc}:{lineno}: CJK character ({match.group(0)!r})")
        self.assertEqual(
            hits,
            [],
            "Canonical public docs must be English-only (move Chinese notes to docs/internal/ or README_zh.md):\n  "
            + "\n  ".join(hits),
        )

    def test_adr_files_follow_conventions(self) -> None:
        if not ADR_ROOT.is_dir():
            return
        violations: list[str] = []
        for path in sorted(ADR_ROOT.glob("*.md")):
            if path.name == "index.md":
                continue
            rel_doc = path.relative_to(REPO_ROOT)
            if not _ADR_FILENAME_RE.match(path.name):
                violations.append(f"{rel_doc}: filename must match NNNN-kebab-case.md")
            text = path.read_text(encoding="utf-8")
            if not _ADR_STATUS_RE.search(text):
                violations.append(f"{rel_doc}: missing 'Status:' metadata field")
            if not _ADR_DATE_RE.search(text):
                violations.append(f"{rel_doc}: missing 'Date:' metadata field")
        self.assertEqual(
            violations,
            [],
            "ADR files in docs/adr/ must follow naming and metadata conventions:\n  " + "\n  ".join(violations),
        )

    def test_pypi_readmes_use_absolute_links_only(self) -> None:
        packaging_dir = DOCS_ROOT / "packaging"
        if not packaging_dir.is_dir():
            return
        hits: list[str] = []
        for path in sorted(packaging_dir.glob("pypi*.md")):
            rel_doc = path.relative_to(REPO_ROOT)
            text = path.read_text(encoding="utf-8")
            for target in _extract_relative_targets(text):
                hits.append(f"{rel_doc}: relative link {target!r} (must use https://, http://, mailto:, or #)")
        self.assertEqual(
            hits,
            [],
            "PyPI READMEs (docs/packaging/pypi*.md) must contain zero relative markdown links:\n  "
            + "\n  ".join(hits),
        )


if __name__ == "__main__":
    unittest.main()
