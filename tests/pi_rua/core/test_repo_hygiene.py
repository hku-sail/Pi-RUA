"""Repository hygiene & public/private boundary checks (Architecture v2.3 D6)."""

from __future__ import annotations

import re
import subprocess
import tomllib
import unittest
from pathlib import Path

try:
    from .test_docs_integrity import CORPORATE_INFRA_LEAKAGE_RULES, ENTERPRISE_LEAKAGE_RULES
except ImportError:  # pragma: no cover - direct script execution fallback
    from test_docs_integrity import (  # type: ignore[no-redef]
        CORPORATE_INFRA_LEAKAGE_RULES,
        ENTERPRISE_LEAKAGE_RULES,
    )

REPO_ROOT = Path(__file__).resolve().parents[3]

_PUBLIC_ROOT_FILES = frozenset({"README.md", "CONTRIBUTING.md", "configs/runtime.example.yaml"})
_PUBLIC_DIR_PREFIXES = ("docs/", "configs/models/", ".cursor/", "docker/", "tools/", "scripts/")
_PUBLIC_SCAN_EXCLUSIONS = frozenset({"scripts/docs/capture_gallery.py"})
_BINARY_SKIP_SUFFIXES = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".gif", ".ico", ".woff", ".woff2", ".ttf", ".pdf", ".xlsx", ".pyc", ".pyo"}
)
_MODEL_YAML_EXTRA_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("internal auth sentinel or platform name", re.compile(r"\bZTI_AUTO\b|\bCode Router\b|\bModelHub\b|fangzhou_ark")),
    ("internal pinned endpoint ID", re.compile(r"\bep-[0-9]{14}-[a-z0-9]+\b")),
)
_TOOLS_CODE_LEAKAGE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "internal corporate domain",
        re.compile(r"bytedance\.net|byted\.org|sys-proxy-rd-relay|seed-code-router|ark-cn-beijing", re.IGNORECASE),
    ),
    ("internal cluster/machine path", re.compile(r"hdfs://haruna|/opt/tiger|/home/tiger|/mnt/bn/|/etc/tce_dynamic|\brayyang\b")),
    ("personal local proxy", re.compile(r"127\.0\.0\.1:7890|\bmihomo\b", re.IGNORECASE)),
    (
        "personal credential/script path",
        re.compile(r"(?:~|\$HOME)/\.config/(?:qwen|deepseek|modelhub|fangzhou_ark)/|\benv_token_plan\.sh\b|\bstart_codex_qwen\.sh\b"),
    ),
)


def _active_repo_files() -> set[str]:
    """Return tracked + non-ignored working-tree files, excluding working-tree deletions."""
    try:
        listed = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        deleted = set(
            subprocess.run(
                ["git", "-C", str(REPO_ROOT), "ls-files", "--deleted"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.splitlines()
        )
    except (OSError, subprocess.CalledProcessError):
        return {
            p.relative_to(REPO_ROOT).as_posix()
            for p in REPO_ROOT.rglob("*")
            if p.is_file() and ".git" not in p.parts
        }
    return {rel for rel in listed if rel and rel not in deleted and (REPO_ROOT / rel).is_file()}


def _is_public_scan_target(rel_posix: str) -> bool:
    if rel_posix in _PUBLIC_SCAN_EXCLUSIONS:
        return False
    if rel_posix in _PUBLIC_ROOT_FILES:
        return True
    if not rel_posix.startswith(_PUBLIC_DIR_PREFIXES):
        return False
    if rel_posix.startswith(("docs/internal/", "docs/adr/")):
        return False
    return Path(rel_posix).suffix.lower() not in _BINARY_SKIP_SUFFIXES


class RepoHygieneTests(unittest.TestCase):
    def test_public_tracked_directories_have_no_corporate_leakage(self) -> None:
        hits: list[str] = []
        active_files = sorted(_active_repo_files())
        for rel in active_files:
            if not _is_public_scan_target(rel):
                continue
            path = REPO_ROOT / rel
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if rel in {"README.md", "CONTRIBUTING.md", "docker/README.md"} or rel.startswith("docs/"):
                rules = ENTERPRISE_LEAKAGE_RULES
            elif rel.startswith("configs/models/"):
                rules = (*CORPORATE_INFRA_LEAKAGE_RULES, *_MODEL_YAML_EXTRA_RULES)
            elif rel.startswith("tools/"):
                rules = _TOOLS_CODE_LEAKAGE_RULES
            else:
                rules = CORPORATE_INFRA_LEAKAGE_RULES
            for lineno, line in enumerate(text.splitlines(), start=1):
                for label, pattern in rules:
                    match = pattern.search(line)
                    if match:
                        hits.append(f"{rel}:{lineno}: {label} ({match.group(0)!r})")
        self.assertEqual(
            hits,
            [],
            "Corporate/internal or personal-path leakage found in public tracked directories:\n  "
            + "\n  ".join(hits),
        )

    def test_forbidden_local_and_internal_paths_are_not_tracked(self) -> None:
        active_files = _active_repo_files()
        self.assertNotIn(
            "configs/runtime.local.yaml",
            active_files,
            "configs/runtime.local.yaml must not be tracked (keep configs/runtime.example.yaml instead).",
        )
        cursor_skills = sorted(f for f in active_files if f.startswith(".cursor/skills/"))
        self.assertEqual(
            cursor_skills,
            [],
            "Internal .cursor/skills/ files must not be tracked:\n  " + "\n  ".join(cursor_skills),
        )

    def test_gitignore_isolates_private_and_local_overlays(self) -> None:
        lines = [
            line.strip()
            for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        for required in (
            "/.cursor/skills/",
            "/configs/runtime.local.yaml",
            "/configs/models/local/",
            "/docs/internal/",
            "/inhouse/",
            ".env",
            ".env.*",
            "!.env.example",
        ):
            self.assertIn(required, lines, f".gitignore must contain {required!r}")
        self.assertTrue(
            "/configs/local/" in lines
            or ("/configs/local/*" in lines and "!/configs/local/README.md" in lines),
            ".gitignore must isolate /configs/local/ (or /configs/local/* with !/configs/local/README.md)",
        )
        self.assertNotIn("projects/*", lines, ".gitignore must anchor projects/ (use /projects/* or /projects/)")
        self.assertTrue(
            "/projects/*" in lines or "/projects/" in lines,
            ".gitignore must anchor /projects/* or /projects/",
        )

    def test_handoff_has_no_tracked_binaries_or_typo_dirs(self) -> None:
        active_files = _active_repo_files()
        handoff_binaries = sorted(
            f for f in active_files if f.startswith("handoff/") and Path(f).suffix.lower() in {".png", ".xlsx"}
        )
        self.assertEqual(
            handoff_binaries,
            [],
            "Tracked PNG/XLSX binaries must not remain in handoff/:\n  " + "\n  ".join(handoff_binaries),
        )
        typo_files = sorted(f for f in active_files if f.startswith("handoff/architecture_2.2/"))
        self.assertEqual(
            typo_files,
            [],
            "Typo duplicate directory handoff/architecture_2.2/ must be removed:\n  " + "\n  ".join(typo_files),
        )

    def test_manifest_and_packaging_metadata_are_pypi_compliant(self) -> None:
        manifest_text = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        for required in (
            "src/pi_rua/envs/adapters/libero/pinned_tasks/tasks/LICENSE",
            "src/pi_rua/envs/adapters/libero/pinned_tasks/tasks/NOTICE",
            "src/pi_rua/envs/adapters/robodojo/UPSTREAM_LICENSE",
        ):
            self.assertIn(required, manifest_text, f"MANIFEST.in must include {required}")
            self.assertTrue((REPO_ROOT / required).is_file(), f"Missing upstream license file: {required}")
        for forbidden_manifest_entry in ("scripts/validation", "scripts/release", "scripts/build_local.py"):
            self.assertNotIn(
                forbidden_manifest_entry,
                manifest_text,
                f"MANIFEST.in must not bundle {forbidden_manifest_entry} into public sdist",
            )
        project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        version = project["version"]
        self.assertNotIn(
            "+",
            version,
            f"Root pyproject.toml version {version!r} must not contain PEP 440 local '+' suffix",
        )


if __name__ == "__main__":
    unittest.main()
