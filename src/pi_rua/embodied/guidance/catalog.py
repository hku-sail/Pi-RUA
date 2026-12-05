"""Frozen Agent Skills v2 catalog, Frontmatter parser, capability filter, and L1 XML renderer.

Implements handoff/architecture_v2/yaml/README.md §7.5:
- Reads exclusively from verified frozen_assets/skills/ (never mutable workspace).
- Parses Agent Skills YAML Frontmatter (name, description, metadata.requires).
- Fails fast on duplicate skill names, unknown capability tags, missing files, or symlink escapes.
- Renders XML-escaped <available_skills> L1 block.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import yaml

from pi_rua.core.contracts import RequestRejected
from pi_rua.core.spec import FrozenHarnessBundle
from pi_rua.runtime.artifacts.assets import FROZEN_ASSETS_DIRNAME

KNOWN_CAPABILITY_TAGS: frozenset[str] = frozenset({
    "depth",
    "bimanual",
    "sam3",
    "calibrated_pose",
})

_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


@dataclass(frozen=True)
class SkillEntry:
    """One validated, capability-eligible skill backed by a frozen file."""

    name: str
    description: str
    requires: tuple[str, ...]
    rel_path: str
    abs_path: Path
    references: tuple[str, ...]
    sha256: str


def parse_skill_frontmatter(path: Path) -> tuple[dict[str, Any], str]:
    """Parse standard YAML Frontmatter delimited by leading '---' lines."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"Skill file {path} is missing YAML frontmatter delimited by '---'")
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise ValueError(f"Skill file {path} has unclosed YAML frontmatter")
    fm_text = "\n".join(lines[1:end_idx])
    meta = yaml.safe_load(fm_text)
    if not isinstance(meta, dict):
        raise ValueError(f"Skill frontmatter in {path} must be a YAML mapping")
    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
    return meta, body


def _extract_requires(meta: dict[str, Any], path: Path) -> tuple[str, ...]:
    raw_meta = meta.get("metadata")
    requires: Any = ()
    if raw_meta is not None:
        if not isinstance(raw_meta, dict):
            raise ValueError(f"Skill frontmatter 'metadata' must be a mapping in {path}")
        requires = raw_meta.get("requires", ())
    elif "requires" in meta:
        requires = meta["requires"]
    if requires is None:
        return ()
    if not isinstance(requires, (list, tuple)):
        raise ValueError(f"Skill frontmatter 'requires' must be a list in {path}")
    tags: list[str] = []
    for tag in requires:
        name = str(tag).strip()
        if name not in KNOWN_CAPABILITY_TAGS:
            raise ValueError(
                f"Unknown capability tag {name!r} in {path} (known: {sorted(KNOWN_CAPABILITY_TAGS)})"
            )
        if name not in tags:
            tags.append(name)
    return tuple(tags)


class SkillCatalog:
    """Immutable view over frozen skills filtered by actual runtime capabilities."""

    def __init__(
        self,
        *,
        frozen_skills_root: Path,
        entries: tuple[SkillEntry, ...],
        filtered_out: dict[str, str],
        allowed_files: dict[str, Path],
    ) -> None:
        self._frozen_skills_root = frozen_skills_root.resolve()
        self._entries = entries
        self._entries_by_name = {e.name: e for e in entries}
        self._filtered_out = MappingProxyType(dict(filtered_out))
        self._allowed_files = MappingProxyType(dict(allowed_files))

    @classmethod
    def from_frozen_bundle(
        cls,
        bundle: FrozenHarnessBundle,
        bundle_root: Path | str,
        *,
        env_capabilities: frozenset[str],
        auto_filter: bool = True,
    ) -> SkillCatalog:
        root = Path(bundle_root).expanduser().resolve()
        frozen_skills_root = (root / FROZEN_ASSETS_DIRNAME / "skills").resolve()

        # Index frozen skill and reference entries from manifest
        skill_md_by_name: dict[str, tuple[Path, str]] = {}
        refs_by_name: dict[str, list[tuple[str, Path]]] = {}
        for asset in bundle.assets.skill_files:
            asset_path = (root / asset.frozen_relpath).resolve()
            if not asset_path.is_relative_to(frozen_skills_root):
                raise ValueError(f"Skill asset escapes frozen skills dir: {asset.frozen_relpath!r}")
            if not asset_path.is_file():
                raise ValueError(f"Missing frozen skill asset: {asset_path}")
            skill_name = asset.logical_id.split("/", 1)[0]
            if asset.kind == "skill":
                if skill_name in skill_md_by_name:
                    raise ValueError(f"Duplicate frozen skill entry: {skill_name!r}")
                skill_md_by_name[skill_name] = (asset_path, asset.sha256)
            elif asset.kind == "skill_reference":
                refs_by_name.setdefault(skill_name, []).append((asset.logical_id, asset_path))

        entries: list[SkillEntry] = []
        filtered_out: dict[str, str] = {}
        allowed_files: dict[str, Path] = {}
        seen_names: set[str] = set()

        for skill_name in bundle.assets.selected_skills:
            if skill_name in seen_names:
                raise ValueError(f"Duplicate skill name in bundle: {skill_name!r}")
            seen_names.add(skill_name)
            if skill_name not in skill_md_by_name:
                raise ValueError(f"Selected skill {skill_name!r} missing SKILL.md in frozen manifest")
            skill_md_path, sha256 = skill_md_by_name[skill_name]
            meta, _ = parse_skill_frontmatter(skill_md_path)

            fm_name = str(meta.get("name", "")).strip()
            if fm_name != skill_name or not _SKILL_NAME_RE.match(fm_name):
                raise ValueError(
                    f"Skill frontmatter name {fm_name!r} must match directory name {skill_name!r}"
                )
            description = str(meta.get("description", "")).strip()
            if not description:
                raise ValueError(f"Skill {skill_name!r} is missing a non-empty 'description' in frontmatter")
            requires = _extract_requires(meta, skill_md_path)

            if auto_filter:
                missing = sorted(set(requires) - set(env_capabilities))
                if missing:
                    filtered_out[skill_name] = f"requires missing capabilities: {', '.join(missing)}"
                    continue

            refs = tuple(sorted(logical_id for logical_id, _ in refs_by_name.get(skill_name, ())))
            ref_set = set(refs)
            # Validate inline references/*.md mentions inside SKILL.md body (fail fast on broken links).
            body_text = skill_md_path.read_text(encoding="utf-8")
            for match in re.finditer(r"(?:(?P<prefix>[a-z0-9][a-z0-9_-]*)/)?(?P<ref>references/[A-Za-z0-9_./-]+\.md)", body_text):
                prefix = match.group("prefix") or skill_name
                if prefix == skill_name:
                    expected_ref = f"{skill_name}/{match.group('ref')}"
                    if expected_ref not in ref_set:
                        raise ValueError(
                            f"Skill {skill_name!r} references missing file {expected_ref!r}"
                        )
            rel_path = f"{skill_name}/SKILL.md"
            entry = SkillEntry(
                name=skill_name,
                description=description,
                requires=requires,
                rel_path=rel_path,
                abs_path=skill_md_path,
                references=refs,
                sha256=sha256,
            )
            entries.append(entry)
            allowed_files[rel_path] = skill_md_path
            for ref_logical_id, ref_path in refs_by_name.get(skill_name, ()):
                allowed_files[ref_logical_id] = ref_path

        return cls(
            frozen_skills_root=frozen_skills_root,
            entries=tuple(entries),
            filtered_out=filtered_out,
            allowed_files=allowed_files,
        )

    @property
    def entries(self) -> tuple[SkillEntry, ...]:
        return self._entries

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(e.name for e in self._entries)

    @property
    def filtered_out(self) -> MappingProxyType:
        return self._filtered_out

    def render_l1_xml(self) -> str:
        """Render XML-escaped <available_skills> progressive disclosure block."""
        if not self._entries:
            return ""
        lines = [
            "<available_skills>",
        ]
        for entry in self._entries:
            lines.extend([
                "  <skill>",
                f"    <name>{xml_escape(entry.name)}</name>",
                f"    <description>{xml_escape(entry.description)}</description>",
                f"    <path>{xml_escape(entry.rel_path)}</path>",
                "  </skill>",
            ])
        lines.append("</available_skills>")
        return "\n".join(lines)

    def resolve_allowed_file(self, requested: str) -> tuple[str, Path]:
        """Resolve '<name>', '<name>/SKILL.md', or '<name>/references/*.md' strictly inside catalog allowlist."""
        if not isinstance(requested, str) or not requested.strip():
            raise RequestRejected("Skill path must be a non-empty string")
        raw = requested.strip().replace("\\", "/")
        req_path = Path(raw)
        if req_path.is_absolute() or ".." in req_path.parts:
            raise RequestRejected(f"Illegal skill path {requested!r}: path traversal is forbidden")

        # 1. Exact logical key match ("motion-recovery/SKILL.md" or "grasp-geometry/references/foo.md")
        normalized = req_path.as_posix()
        if normalized in self._allowed_files:
            target = self._allowed_files[normalized]
        # 2. Bare skill name shorthand ("motion-recovery" -> "motion-recovery/SKILL.md")
        elif normalized in self._entries_by_name:
            normalized = self._entries_by_name[normalized].rel_path
            target = self._allowed_files[normalized]
        else:
            raise RequestRejected(f"Skill {requested!r} is not available in this session's skill catalog")

        resolved = target.resolve()
        if not resolved.is_relative_to(self._frozen_skills_root) or not resolved.is_file():
            raise RequestRejected(f"Skill {requested!r} failed frozen containment check")
        return normalized, resolved

    def materialize_native_mount(self, target_dir: Path) -> tuple[str, ...]:
        """Mount ONLY active frozen skills into target_dir (pointing to frozen copies, never workspace)."""
        raw_target = Path(target_dir)
        # Check is_symlink BEFORE resolve() so we never rmtree a symlink's target directory!
        if raw_target.is_symlink():
            raw_target.unlink()
        elif raw_target.exists():
            shutil.rmtree(raw_target)
        raw_target.mkdir(parents=True, exist_ok=True)
        resolved_target = raw_target.resolve()
        mounted: list[str] = []
        for entry in self._entries:
            src_skill_dir = entry.abs_path.parent.resolve()
            if not src_skill_dir.is_relative_to(self._frozen_skills_root):
                raise ValueError(f"Frozen skill dir escapes root: {src_skill_dir}")
            dst = resolved_target / entry.name
            os.symlink(src_skill_dir, dst, target_is_directory=True)
            mounted.append(entry.name)
        return tuple(mounted)

    def audit_record(self) -> dict[str, Any]:
        return {
            "effective_skills": [
                {
                    "name": e.name,
                    "path": e.rel_path,
                    "requires": list(e.requires),
                    "references": list(e.references),
                    "sha256": e.sha256,
                }
                for e in self._entries
            ],
            "filtered_out": dict(self._filtered_out),
            "catalog_sha256": hashlib.sha256(
                "\n".join(f"{e.rel_path}:{e.sha256}" for e in self._entries).encode("utf-8")
            ).hexdigest(),
        }
