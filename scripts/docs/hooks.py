"""MkDocs build hooks for Pi-RUA documentation.

Provides:
1. Repo-relative source link rewriting so valid links outside `docs/` never 404 in HTML.
2. Build-time expansion of `<!-- AUTO-GEN:BENCHMARK_MATRIX -->` from `configs/benchmarks/*.yaml`.
3. AI-friendly exports in `on_post_build`: `<site_dir>/llms.txt`, `<site_dir>/llms-full.txt`,
   and per-page raw Markdown mirrors (`<site_dir>/<page_dir>/index.md`) for "Copy as Markdown".
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any, NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_ROOT = REPO_ROOT / "docs"
_GEN_REFERENCE_PATH = Path(__file__).resolve().parent / "gen_reference.py"

_BENCHMARK_MARKER = "<!-- AUTO-GEN:BENCHMARK_MATRIX -->"
_TASKSET_MARKER_RE = re.compile(r"^([ \t]*)<!--\s*AUTO-GEN:TASKSET:([a-zA-Z0-9_./-]+)\s*-->", re.MULTILINE)
_FENCED_CODE_RE = re.compile(r"(```.*?```|~~~.*?~~~)", re.DOTALL)
_MD_LINK_RE = re.compile(r"(!?)\[([^\]]+)\]\(([^)\n]+)\)")
_MD_IMAGE_LINE_RE = re.compile(r"^\s*!\[[^\]]*\]\([^)]+\)\s*$")
_H1_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)
_STRIP_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_HTML_TAG_RE = re.compile(r"<[^>]+>")

_SECTION_ORDER: tuple[str, ...] = (
    "Home",
    "Getting Started",
    "Guides",
    "Concepts",
    "Reference",
    "ADRs",
)

_EXCLUDED_TOP_DIRS = frozenset({"internal", "packaging", "_examples"})


class PageRecord(NamedTuple):
    """Clean rendered Markdown snapshot captured during `on_page_markdown`."""

    src_path: str
    url: str
    title: str
    summary: str
    markdown: str


_PAGE_MARKDOWN_CACHE: dict[str, PageRecord] = {}
_GEN_REFERENCE_MODULE: Any = None
_BENCHMARK_MATRIX_CACHE: str | None = None
_TASKSET_TABLE_CACHE: dict[str, str] = {}


def _load_gen_reference_module() -> Any:
    """Load sibling `gen_reference.py` once per build."""
    global _GEN_REFERENCE_MODULE
    if _GEN_REFERENCE_MODULE is not None:
        return _GEN_REFERENCE_MODULE

    mod_name = "_pi_rua_docs_gen_reference"
    spec = importlib.util.spec_from_file_location(mod_name, _GEN_REFERENCE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load generator module at {_GEN_REFERENCE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    _GEN_REFERENCE_MODULE = module
    return module


def _load_benchmark_matrix_md() -> str:
    """Load `render_benchmark_matrix_md()` from sibling `gen_reference.py` with per-build cache."""
    global _BENCHMARK_MATRIX_CACHE
    if _BENCHMARK_MATRIX_CACHE is not None:
        return _BENCHMARK_MATRIX_CACHE

    module = _load_gen_reference_module()
    _BENCHMARK_MATRIX_CACHE = str(module.render_benchmark_matrix_md()).strip()
    return _BENCHMARK_MATRIX_CACHE


def _load_taskset_table_md(taskset_name: str) -> str:
    """Load `render_taskset_table_md()` for a given taskset with per-build cache."""
    key = taskset_name.strip().removesuffix(".yaml")
    if key not in _TASKSET_TABLE_CACHE:
        module = _load_gen_reference_module()
        _TASKSET_TABLE_CACHE[key] = str(module.render_taskset_table_md(key)).strip()
    return _TASKSET_TABLE_CACHE[key]


def _rewrite_repo_link(match: re.Match[str], *, page_src: Path, repo_url: str | None) -> str:
    bang, label, raw_target = match.group(1), match.group(2), match.group(3).strip()
    if bang or not raw_target or raw_target.startswith(("http://", "https://", "mailto:", "ftp://", "#")):
        return match.group(0)

    target_path_str, _, anchor = raw_target.partition("#")
    target_path_str = target_path_str.split("?", 1)[0].strip()
    if not target_path_str:
        return match.group(0)

    resolved = (page_src.parent / target_path_str).resolve()
    try:
        resolved.relative_to(DOCS_ROOT.resolve())
        return match.group(0)  # Normal doc-to-doc link; let MkDocs validate strictly.
    except ValueError:
        pass

    try:
        rel_repo = resolved.relative_to(REPO_ROOT.resolve())
    except ValueError:
        return match.group(0)

    if not resolved.exists():
        return match.group(0)  # Broken path; leave intact so `mkdocs build --strict` fails.

    if rel_repo.as_posix() == "README.md":
        depth = len(page_src.relative_to(DOCS_ROOT).parts) - 1
        prefix = "../" * depth
        suffix = f"#{anchor}" if anchor else ""
        return f"[{label}]({prefix}index.md{suffix})"

    if repo_url:
        kind = "tree" if resolved.is_dir() else "blob"
        suffix = f"#{anchor}" if anchor else ""
        return f"[{label}]({repo_url.rstrip('/')}/{kind}/main/{rel_repo.as_posix()}{suffix})"

    return label if label.startswith("`") and label.endswith("`") else f"`{rel_repo.as_posix()}`"


def _is_public_src_path(src_path: str) -> bool:
    parts = Path(src_path.replace("\\", "/")).parts
    return not any(part in _EXCLUDED_TOP_DIRS for part in parts)


def _classify_section(src_path: str) -> str:
    norm = src_path.replace("\\", "/").lstrip("/")
    if norm == "index.md":
        return "Home"
    if norm.startswith("getting-started/"):
        return "Getting Started"
    if norm.startswith("guides/"):
        return "Guides"
    if norm.startswith(("concepts/", "harness/")) or norm == "coding_standards.md":
        return "Concepts"
    if norm.startswith("reference/"):
        return "Reference"
    if norm.startswith("adr/"):
        return "ADRs"
    return "Guides"


def _extract_title(markdown: str, page: Any, src_path: str) -> str:
    match = _H1_RE.search(markdown)
    if match:
        return re.sub(r"\s*\{#[^}]+\}\s*$", "", match.group(1)).strip()
    page_title = getattr(page, "title", None)
    if page_title:
        return str(page_title).strip()
    return Path(src_path).stem.replace("-", " ").replace("_", " ").title()


_SNIPPET_RE = re.compile(r'^(\s*)--8<--\s+"([^"]+)"\s*$', re.MULTILINE)


def _expand_snippets(markdown: str) -> str:
    """Expand `--8<-- "<rel_path>"` directives for raw `.md` mirrors and `llms-full.txt`."""

    def _replace(match: re.Match[str]) -> str:
        indent, raw_path = match.group(1), match.group(2).strip()
        target = (REPO_ROOT / raw_path).resolve()
        try:
            target.relative_to(REPO_ROOT.resolve())
        except ValueError:
            return match.group(0)
        if not target.is_file():
            return match.group(0)
        body = target.read_text(encoding="utf-8").rstrip("\n")
        if indent:
            return "\n".join(f"{indent}{line}" if line else "" for line in body.splitlines())
        return body

    return _SNIPPET_RE.sub(_replace, markdown)


def _extract_summary(markdown: str) -> str:
    """Extract a clean one-line plain-text summary from the first prose paragraph (or intro blockquote)."""
    in_fence = False
    blockquote_fallback: str | None = None
    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if line.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence or not line:
            continue
        if line.startswith(">"):
            if blockquote_fallback is None:
                bq = line.lstrip(">").strip()
                bq = _STRIP_MD_LINK_RE.sub(r"\1", bq)
                bq = _HTML_TAG_RE.sub("", bq).replace("**", "").replace("__", "").strip()
                if bq:
                    blockquote_fallback = bq if len(bq) <= 180 else bq[:177].rstrip() + "..."
            continue
        if (
            line.startswith(("#", "---", "===", "<!--", "!!!", "???", "<", "|", "- ", "* ", "--8<--"))
            or _MD_IMAGE_LINE_RE.match(line)
        ):
            if line.startswith("## ") and blockquote_fallback:
                return blockquote_fallback
            continue
        cleaned = _STRIP_MD_LINK_RE.sub(r"\1", line)
        cleaned = _HTML_TAG_RE.sub("", cleaned)
        cleaned = cleaned.replace("**", "").replace("__", "").strip()
        if cleaned:
            return cleaned if len(cleaned) <= 180 else cleaned[:177].rstrip() + "..."
    return blockquote_fallback or "Documentation page."


def _mirror_relpath_for_url(page_url: str, src_path: str) -> Path:
    """Compute `<page_dir>/index.md` (or root `index.md` for Home) relative to `site_dir`."""
    clean_url = (page_url or "").strip().lstrip("/")
    if not clean_url or clean_url == "index.html":
        return Path("index.md")
    if clean_url.endswith("/index.html"):
        return Path(clean_url[: -len("index.html")]) / "index.md"
    if clean_url.endswith(".html"):
        return Path(clean_url).with_suffix(".md")
    return Path(clean_url.rstrip("/")) / "index.md"


def _absolute_url(site_url: str, rel_path: Path) -> str:
    posix_rel = rel_path.as_posix().lstrip("/")
    base = (site_url or "").strip()
    if not base:
        return posix_rel
    return f"{base.rstrip('/')}/{posix_rel}"


def _sort_records(records: list[PageRecord]) -> list[PageRecord]:
    return sorted(
        records,
        key=lambda r: (
            0 if r.src_path.endswith("/index.md") or r.src_path == "index.md" else 1,
            r.src_path,
        ),
    )


def on_pre_build(config: Any) -> None:
    """Reset per-build page cache and benchmark matrix cache."""
    global _BENCHMARK_MATRIX_CACHE, _GEN_REFERENCE_MODULE
    _PAGE_MARKDOWN_CACHE.clear()
    _BENCHMARK_MATRIX_CACHE = None
    _TASKSET_TABLE_CACHE.clear()
    _GEN_REFERENCE_MODULE = None


def on_page_markdown(markdown: str, *, page: Any, config: Any, files: Any) -> str:
    """Expand benchmark matrix / taskset markers, rewrite repo-relative links, and capture clean Markdown."""
    src_path = str(page.file.src_path).replace("\\", "/")
    page_src = DOCS_ROOT / src_path
    repo_url = config.get("repo_url")

    parts = _FENCED_CODE_RE.split(markdown)
    for idx in range(0, len(parts), 2):
        chunk = parts[idx]
        if _BENCHMARK_MARKER in chunk:
            chunk = chunk.replace(_BENCHMARK_MARKER, _load_benchmark_matrix_md())
        if "AUTO-GEN:TASKSET:" in chunk:
            def _replace_taskset(m: re.Match[str]) -> str:
                indent, name = m.group(1), m.group(2)
                body = _load_taskset_table_md(name)
                if not indent:
                    return body
                return "\n".join(f"{indent}{line}" if line else "" for line in body.splitlines())

            chunk = _TASKSET_MARKER_RE.sub(_replace_taskset, chunk)
        parts[idx] = _MD_LINK_RE.sub(
            lambda m: _rewrite_repo_link(m, page_src=page_src, repo_url=repo_url),
            chunk,
        )
    rendered = "".join(parts)

    if _is_public_src_path(src_path):
        page_url = str(getattr(page, "url", "") or "")
        expanded = _expand_snippets(rendered)
        _PAGE_MARKDOWN_CACHE[src_path] = PageRecord(
            src_path=src_path,
            url=page_url,
            title=_extract_title(expanded, page, src_path),
            summary=_extract_summary(expanded),
            markdown=expanded.strip() + "\n",
        )

    return rendered


def write_llm_exports(
    site_dir: Path,
    *,
    site_name: str,
    site_description: str,
    site_url: str,
    records: dict[str, PageRecord],
) -> tuple[Path, Path]:
    """Write `llms.txt`, `llms-full.txt`, and mirrored per-page `index.md` files into `site_dir`."""
    site_dir.mkdir(parents=True, exist_ok=True)
    public_records = [rec for rec in records.values() if _is_public_src_path(rec.src_path)]

    grouped: dict[str, list[PageRecord]] = {section: [] for section in _SECTION_ORDER}
    for rec in public_records:
        section = _classify_section(rec.src_path)
        grouped.setdefault(section, []).append(rec)

    llms_lines: list[str] = [
        f"# {site_name}",
        "",
        f"> {site_description}" if site_description else "> Pi-RUA documentation.",
        "",
        f"- Full corpus: [{_absolute_url(site_url, Path('llms-full.txt'))}]({_absolute_url(site_url, Path('llms-full.txt'))})",
        "",
    ]

    full_sections: list[str] = [
        f"# {site_name} — Full Documentation Corpus",
        "",
        f"> {site_description}" if site_description else "",
        f"Site URL: {site_url}" if site_url else "",
        "",
    ]

    for section in _SECTION_ORDER:
        items = _sort_records(grouped.get(section, []))
        if not items:
            continue
        llms_lines.append(f"## {section}")
        llms_lines.append("")
        for rec in items:
            mirror_rel = _mirror_relpath_for_url(rec.url, rec.src_path)
            abs_md_url = _absolute_url(site_url, mirror_rel)
            llms_lines.append(f"- [{rec.title}]({abs_md_url}): {rec.summary}")

            mirror_dest = site_dir / mirror_rel
            mirror_dest.parent.mkdir(parents=True, exist_ok=True)
            mirror_dest.write_text(rec.markdown, encoding="utf-8")

            full_sections.append("---")
            full_sections.append(f"<!-- Source: {rec.src_path} | URL: {abs_md_url} -->")
            full_sections.append("")
            full_sections.append(rec.markdown.rstrip())
            full_sections.append("")
        llms_lines.append("")

    llms_txt = site_dir / "llms.txt"
    llms_full_txt = site_dir / "llms-full.txt"
    llms_txt.write_text("\n".join(llms_lines).rstrip() + "\n", encoding="utf-8")
    llms_full_txt.write_text("\n".join(full_sections).rstrip() + "\n", encoding="utf-8")
    return llms_txt, llms_full_txt


def on_post_build(config: Any) -> None:
    """Emit `/llms.txt`, `/llms-full.txt`, and per-page raw Markdown mirrors into `site_dir`."""
    site_dir = Path(config["site_dir"])
    write_llm_exports(
        site_dir,
        site_name=str(config.get("site_name") or "Pi-RUA"),
        site_description=str(config.get("site_description") or ""),
        site_url=str(config.get("site_url") or ""),
        records=_PAGE_MARKDOWN_CACHE,
    )
