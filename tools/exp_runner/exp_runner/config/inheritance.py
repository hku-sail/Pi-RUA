"""Single-level declarative YAML inheritance (`extends:`) with path sandboxing and audit metadata."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .io import _deep_merge_dicts, file_hash, read_yaml

_RECURSIVE_MERGE_SECTIONS = ("execution", "dashboard", "trajectory_store", "output")


class ConfigInheritanceError(ValueError):
    """Raised when an experiment YAML violates single-level `extends:` inheritance rules."""


@dataclass(frozen=True)
class ExperimentInheritanceAudit:
    """Audit record describing source recipe and optional single-level parent YAML."""

    source_recipe_path: str
    source_recipe_sha256: str
    extends_raw: str | None = None
    extends_parent_path: str | None = None
    extends_parent_sha256: str | None = None

    def to_source_recipe_dict(self) -> dict[str, str]:
        return {
            "path": self.source_recipe_path,
            "sha256": self.source_recipe_sha256,
        }

    def to_extends_parent_dict(self) -> dict[str, str] | None:
        if self.extends_parent_path is None or self.extends_parent_sha256 is None:
            return None
        return {
            "path": self.extends_parent_path,
            "sha256": self.extends_parent_sha256,
        }


def _relative_display_path(path: Path, workspace_root: Path) -> str:
    resolved = path.resolve()
    ws = workspace_root.resolve()
    return str(resolved.relative_to(ws)) if resolved.is_relative_to(ws) else str(resolved)


def resolve_extends_path(child_path: Path, extends_raw: str, *, workspace_root: Path) -> Path:
    """Resolve `extends:` target and enforce strict confinement inside `<workspace_root>/configs/`."""
    if not isinstance(extends_raw, str) or not extends_raw.strip():
        raise ConfigInheritanceError(f"'extends' must be a non-empty path string, got {extends_raw!r}")

    raw_text = extends_raw.strip()
    sandbox_root = (workspace_root / "configs").resolve()
    child_resolved = child_path.resolve()

    raw_p = Path(raw_text)
    if raw_p.is_absolute():
        candidates = [raw_p.resolve()]
    else:
        candidates = [
            (child_resolved.parent / raw_p).resolve(),
            (workspace_root / "configs" / "experiments" / raw_p).resolve(),
            (workspace_root / "configs" / raw_p).resolve(),
        ]

    # Check sandbox BEFORE leaking existence outside configs/ when relative path explicitly escapes
    chosen: Path | None = None
    for cand in candidates:
        if cand.is_file():
            chosen = cand
            break

    if chosen is None:
        # Also verify primary relative candidate did not escape sandbox so traversal errors are explicit
        primary = candidates[0]
        if not primary.is_relative_to(sandbox_root):
            raise ConfigInheritanceError(
                f"'extends: {extends_raw}' resolves outside configs/ sandbox ({sandbox_root}): {primary}"
            )
        raise ConfigInheritanceError(f"Parent experiment YAML referenced by 'extends: {extends_raw}' not found")

    if not chosen.is_relative_to(sandbox_root):
        raise ConfigInheritanceError(
            f"'extends: {extends_raw}' resolves outside configs/ sandbox ({sandbox_root}): {chosen}"
        )
    if chosen == child_resolved:
        raise ConfigInheritanceError(f"Self-referencing 'extends: {extends_raw}' is forbidden ({child_resolved})")
    return chosen


def _normalize_tags(
    parent: dict[str, Any] | None,
    child: dict[str, Any],
) -> list[str] | None:
    has_tags = "tags" in child and child["tags"] is not None
    has_append = "tags_append" in child and child["tags_append"] is not None
    if has_tags and has_append:
        raise ConfigInheritanceError("'tags' and 'tags_append' are mutually exclusive in an experiment YAML")

    if has_tags:
        raw_tags = child["tags"]
        if not isinstance(raw_tags, list):
            raise ConfigInheritanceError(f"experiment.tags must be a list, got {type(raw_tags).__name__}")
        return [str(t) for t in raw_tags]

    if has_append:
        raw_append = child["tags_append"]
        if not isinstance(raw_append, list):
            raise ConfigInheritanceError(f"experiment.tags_append must be a list, got {type(raw_append).__name__}")
        raw_base = (parent or {}).get("tags")
        if raw_base is not None and not isinstance(raw_base, list):
            raise ConfigInheritanceError(f"Parent experiment.tags must be a list, got {type(raw_base).__name__}")
        base_tags = list(raw_base or [])
        merged_tags = [str(t) for t in base_tags]
        seen = set(merged_tags)
        for item in raw_append:
            tag = str(item)
            if tag not in seen:
                merged_tags.append(tag)
                seen.add(tag)
        return merged_tags

    if parent is not None and "tags" in parent and parent["tags"] is not None:
        if not isinstance(parent["tags"], list):
            raise ConfigInheritanceError("Parent experiment.tags must be a list")
        return [str(t) for t in parent["tags"]]
    return None


def _merge_harness_overrides(
    parent_ov: Any,
    child_ov: Any,
) -> dict[str, Any] | None:
    if parent_ov is not None and not isinstance(parent_ov, dict):
        raise ConfigInheritanceError("Parent experiment.harness_overrides must be a YAML mapping")
    if child_ov is not None and not isinstance(child_ov, dict):
        raise ConfigInheritanceError("Child experiment.harness_overrides must be a YAML mapping")
    if parent_ov is None and child_ov is None:
        return None
    if parent_ov is None:
        return deepcopy(child_ov)
    if child_ov is None:
        return deepcopy(parent_ov)

    from pi_rua.core.resolver import merge_harness_dicts
    from pi_rua.embodied.registry import default_tool_config_registry

    return merge_harness_dicts(parent_ov, child_ov, tool_registry=default_tool_config_registry())


def _merge_parent_and_child(parent: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    raw_name = child.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ConfigInheritanceError("Child experiment YAML using 'extends:' must explicitly declare a non-empty 'name'")

    merged: dict[str, Any] = {}
    for key, val in parent.items():
        if key in ("extends", "tags_append", "name", "tags", "harness_overrides"):
            continue
        merged[key] = deepcopy(val)

    for key, val in child.items():
        if key in ("extends", "tags_append", "tags", "harness_overrides"):
            continue
        if key in _RECURSIVE_MERGE_SECTIONS:
            parent_sec = merged.get(key)
            if val is not None and not isinstance(val, dict):
                raise ConfigInheritanceError(f"Child experiment.{key} must be a YAML mapping")
            if parent_sec is not None and not isinstance(parent_sec, dict):
                raise ConfigInheritanceError(f"Parent experiment.{key} must be a YAML mapping")
            if isinstance(parent_sec, dict) and isinstance(val, dict):
                merged[key] = _deep_merge_dicts(parent_sec, val)
            elif val is not None:
                merged[key] = deepcopy(val)
            else:
                merged[key] = None
        else:
            merged[key] = deepcopy(val)

    merged_harness = _merge_harness_overrides(parent.get("harness_overrides"), child.get("harness_overrides"))
    if merged_harness is not None:
        merged["harness_overrides"] = merged_harness

    merged_tags = _normalize_tags(parent, child)
    if merged_tags is not None:
        merged["tags"] = merged_tags

    merged["name"] = raw_name.strip()
    return merged


def load_experiment_yaml_with_inheritance(
    spec_path: Path,
    *,
    workspace_root: Path,
) -> tuple[dict[str, Any], ExperimentInheritanceAudit]:
    """Load an experiment YAML and resolve optional single-level `extends:` inheritance (max_depth=1)."""
    resolved_spec = Path(spec_path).resolve()
    child = read_yaml(resolved_spec)
    child_sha = file_hash(resolved_spec)
    child_display = _relative_display_path(resolved_spec, workspace_root)

    raw_extends = child.get("extends")
    if raw_extends is None:
        cleaned = {k: deepcopy(v) for k, v in child.items() if k not in ("extends", "tags_append")}
        normalized_tags = _normalize_tags(None, child)
        if normalized_tags is not None:
            cleaned["tags"] = normalized_tags
        return cleaned, ExperimentInheritanceAudit(
            source_recipe_path=child_display,
            source_recipe_sha256=child_sha,
        )

    parent_path = resolve_extends_path(resolved_spec, raw_extends, workspace_root=workspace_root)
    parent = read_yaml(parent_path)
    if parent.get("extends") is not None:
        raise ConfigInheritanceError(
            f"Multi-level inheritance (depth > 1) is forbidden: parent {parent_path} also declares 'extends:'"
        )
    parent_sha = file_hash(parent_path)
    parent_display = _relative_display_path(parent_path, workspace_root)
    merged = _merge_parent_and_child(parent, child)
    audit = ExperimentInheritanceAudit(
        source_recipe_path=child_display,
        source_recipe_sha256=child_sha,
        extends_raw=str(raw_extends).strip(),
        extends_parent_path=parent_display,
        extends_parent_sha256=parent_sha,
    )
    return merged, audit
