"""Deterministic asset freezing, content manifests, and bundle integrity verification.

Implements handoff/architecture_v2/yaml/README.md §7.3.2 & §7.5:
- Copies prompts, selected skills, and allowed references into <run_dir>/frozen_assets/.
- Detects source drift during copy (size/mtime/ino/sha256) and symlink escapes outside roots.
- Computes path-independent harness_sha256 over semantic config + frozen asset manifest.
- Atomically publishes resolved_harness.json and verifies bundle integrity & invariants on reload.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any
from uuid import uuid4

from pi_rua.core.resolver import validate_resolved_invariants
from pi_rua.core.spec import (
    BUNDLE_FORMAT_VERSION,
    FrozenAssetEntry,
    FrozenAssetManifest,
    FrozenHarnessBundle,
    ResolvedHarness,
)
from pi_rua.runtime.artifacts.atomic import write_bytes_atomic, write_json_atomic
from pi_rua.runtime.artifacts.contracts import FROZEN_ASSETS_DIR, RESOLVED_HARNESS_JSON

_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
RESOLVED_HARNESS_FILENAME = RESOLVED_HARNESS_JSON
FROZEN_ASSETS_DIRNAME = FROZEN_ASSETS_DIR


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> tuple[str, int]:
    data = path.read_bytes()
    return _sha256_bytes(data), len(data)


def _copy_checked(src: Path, dst: Path) -> tuple[str, int]:
    """Copy a source file into frozen_assets and detect concurrent source drift."""
    src_stat_before = src.stat()
    raw = src.read_bytes()
    src_digest = _sha256_bytes(raw)

    write_bytes_atomic(dst, raw)

    # Re-verify source did not drift during copy and destination matches byte-for-byte.
    src_stat_after = src.stat()
    src_after_bytes = src.read_bytes()
    if (
        src_stat_after.st_ino != src_stat_before.st_ino
        or src_stat_after.st_size != src_stat_before.st_size
        or src_stat_after.st_mtime_ns != src_stat_before.st_mtime_ns
        or _sha256_bytes(src_after_bytes) != src_digest
    ):
        raise RuntimeError(f"Source asset drifted during freeze: {src}")

    dst_digest, dst_size = _sha256_file(dst)
    if dst_digest != src_digest or dst_size != len(raw):
        raise RuntimeError(f"Frozen asset copy integrity mismatch: {dst}")
    return dst_digest, dst_size


def _resolve_workspace_path(raw: str, workspace_root: Path) -> Path:
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = workspace_root / candidate
    return candidate.resolve()


def _ensure_contained(path: Path, root: Path, *, label: str) -> Path:
    resolved = path.resolve()
    root_resolved = root.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"{label} escapes allowed directory {root_resolved}: {path} -> {resolved}")
    return resolved


def _discover_selected_skill_dirs(
    resolved: ResolvedHarness,
    workspace_root: Path,
) -> list[tuple[str, Path]]:
    """Resolve skills.select into ordered (skill_name, skill_dir) pairs with strict containment."""
    skills_cfg = resolved.skills
    if not skills_cfg.enabled:
        return []

    skills_root = _resolve_workspace_path(skills_cfg.root, workspace_root)
    if skills_cfg.select == "all":
        if not skills_root.is_dir():
            raise FileNotFoundError(f"skills.root directory does not exist: {skills_root}")
        found: list[tuple[str, Path]] = []
        for child in sorted(skills_root.iterdir()):
            if child.name.startswith((".", "_")):
                continue
            if not child.is_dir():
                continue
            # Reject symlinked skill directories escaping skills_root.
            resolved_child = _ensure_contained(child, skills_root, label=f"skill directory {child.name!r}")
            skill_md = resolved_child / "SKILL.md"
            if skill_md.is_file():
                if not _SKILL_NAME_RE.match(child.name):
                    raise ValueError(
                        f"Invalid skill directory name {child.name!r}; must match {_SKILL_NAME_RE.pattern}"
                    )
                _ensure_contained(skill_md, resolved_child, label="SKILL.md")
                found.append((child.name, resolved_child))
        return found

    selected: list[tuple[str, Path]] = []
    seen_names: dict[str, Path] = {}
    for raw_item in skills_cfg.select:
        looks_like_path = "/" in raw_item or "\\" in raw_item or raw_item.startswith((".", "~"))
        if not looks_like_path:
            # Bare skill name MUST resolve strictly inside skills_root (never fall back to workspace_root).
            candidate = skills_root / raw_item
            if not candidate.exists():
                raise FileNotFoundError(f"Selected skill {raw_item!r} not found under skills.root {skills_root}")
            skill_dir = _ensure_contained(candidate, skills_root, label=f"skill {raw_item!r}")
        else:
            skill_dir = _resolve_workspace_path(raw_item, workspace_root)
        if not skill_dir.is_dir():
            raise FileNotFoundError(f"Selected skill directory not found for {raw_item!r}: {skill_dir}")
        skill_md = skill_dir / "SKILL.md"
        if not skill_md.is_file():
            raise FileNotFoundError(f"Selected skill {raw_item!r} is missing SKILL.md in {skill_dir}")
        _ensure_contained(skill_md, skill_dir, label="SKILL.md")
        name = skill_dir.name
        if not _SKILL_NAME_RE.match(name):
            raise ValueError(f"Invalid skill directory name {name!r}; must match {_SKILL_NAME_RE.pattern}")
        if name in seen_names:
            raise ValueError(
                f"Duplicate skill name {name!r} selected from both {seen_names[name]} and {skill_dir}"
            )
        seen_names[name] = skill_dir
        selected.append((name, skill_dir))
    return selected


def _semantic_config_for_hash(
    resolved: ResolvedHarness,
    assets: FrozenAssetManifest,
) -> dict[str, Any]:
    """Strip workspace-dependent paths so moving workspace preserves harness_sha256."""
    data = resolved.model_dump(mode="json")
    if assets.core_prompt is not None:
        data["prompts"]["core_file"] = assets.core_prompt.logical_id
    data["prompts"]["system_files"] = [entry.logical_id for entry in assets.prompt_files]
    data["skills"]["root"] = "<frozen>"
    if resolved.skills.enabled:
        data["skills"]["select"] = list(assets.selected_skills)
    return data


def compute_harness_sha256(
    resolved: ResolvedHarness,
    assets: FrozenAssetManifest,
    *,
    bundle_format_version: int = BUNDLE_FORMAT_VERSION,
) -> str:
    """Compute path-independent deterministic SHA256 for a frozen harness bundle."""
    payload = {
        "bundle_format_version": bundle_format_version,
        "resolved": _semantic_config_for_hash(resolved, assets),
        "assets": assets.model_dump(mode="json"),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _swap_directory_atomic(stage_dir: Path, final_dir: Path) -> None:
    """Replace final_dir with stage_dir safely using backup-rename-delete."""
    backup_dir: Path | None = None
    try:
        if final_dir.exists():
            backup_dir = final_dir.with_name(f".{final_dir.name}.backup.{uuid4().hex}")
            os.replace(final_dir, backup_dir)
        os.replace(stage_dir, final_dir)
    except BaseException:
        if backup_dir is not None and backup_dir.exists() and not final_dir.exists():
            os.replace(backup_dir, final_dir)
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def freeze_assets(
    resolved: ResolvedHarness,
    *,
    workspace_root: Path | str,
    run_dir: Path | str,
    prompt_display_names: tuple[str, ...] | None = None,
    core_prompt_display_name: str | None = None,
) -> FrozenHarnessBundle:
    """Copy prompt/skill assets into <run_dir>/frozen_assets and publish resolved_harness.json.

    prompt_display_names: optional original filenames (used when re-freezing an already-frozen
    bundle so '00_core.md' is never double-prefixed into '00_00_core.md').
    """
    ws_root = Path(workspace_root).expanduser().resolve()
    target_run = Path(run_dir).expanduser().resolve()
    target_run.mkdir(parents=True, exist_ok=True)

    if prompt_display_names is not None and len(prompt_display_names) != len(resolved.prompts.system_files):
        raise ValueError("prompt_display_names length must match resolved.prompts.system_files")

    stage_dir = target_run / f".{FROZEN_ASSETS_DIRNAME}.staging.{uuid4().hex}"
    final_assets_dir = target_run / FROZEN_ASSETS_DIRNAME
    core_prompt_entry: FrozenAssetEntry | None = None
    prompt_entries: list[FrozenAssetEntry] = []
    skill_entries: list[FrozenAssetEntry] = []
    selected_skill_names: list[str] = []

    try:
        stage_dir.mkdir(parents=True, exist_ok=False)

        # 0. Freeze optional domain core_file
        if resolved.prompts.core_file is not None:
            core_src = _resolve_workspace_path(resolved.prompts.core_file, ws_root)
            if not core_src.is_file():
                raise FileNotFoundError(
                    f"Prompt core file not found: {resolved.prompts.core_file!r} -> {core_src}"
                )
            core_name = core_prompt_display_name if core_prompt_display_name is not None else core_src.name
            rel_core = Path("prompts") / f"core_{core_name}"
            core_dst = stage_dir / rel_core
            core_digest, core_size = _copy_checked(core_src, core_dst)
            core_prompt_entry = FrozenAssetEntry(
                kind="prompt",
                logical_id=f"core:{core_name}",
                frozen_relpath=(Path(FROZEN_ASSETS_DIRNAME) / rel_core).as_posix(),
                sha256=core_digest,
                size_bytes=core_size,
            )

        # 1. Freeze prompt system_files
        for idx, raw_prompt in enumerate(resolved.prompts.system_files):
            src = _resolve_workspace_path(raw_prompt, ws_root)
            if not src.is_file():
                raise FileNotFoundError(f"Prompt system file not found: {raw_prompt!r} -> {src}")
            display_name = prompt_display_names[idx] if prompt_display_names is not None else src.name
            rel_inside = Path("prompts") / f"{idx:02d}_{display_name}"
            dst = stage_dir / rel_inside
            digest, size = _copy_checked(src, dst)
            prompt_entries.append(
                FrozenAssetEntry(
                    kind="prompt",
                    logical_id=f"prompt:{idx}:{display_name}",
                    frozen_relpath=(Path(FROZEN_ASSETS_DIRNAME) / rel_inside).as_posix(),
                    sha256=digest,
                    size_bytes=size,
                )
            )

        # 2. Freeze selected skills (SKILL.md + contained references/**/*.md)
        for skill_name, skill_dir in _discover_selected_skill_dirs(resolved, ws_root):
            selected_skill_names.append(skill_name)
            skill_md = _ensure_contained(skill_dir / "SKILL.md", skill_dir, label="SKILL.md")
            rel_md = Path("skills") / skill_name / "SKILL.md"
            digest, size = _copy_checked(skill_md, stage_dir / rel_md)
            skill_entries.append(
                FrozenAssetEntry(
                    kind="skill",
                    logical_id=f"{skill_name}/SKILL.md",
                    frozen_relpath=(Path(FROZEN_ASSETS_DIRNAME) / rel_md).as_posix(),
                    sha256=digest,
                    size_bytes=size,
                )
            )
            refs_dir = skill_dir / "references"
            if refs_dir.is_dir():
                _ensure_contained(refs_dir, skill_dir, label="references directory")
                for ref_file in sorted(refs_dir.rglob("*.md")):
                    if not ref_file.is_file():
                        continue
                    resolved_ref = _ensure_contained(ref_file, skill_dir, label=f"skill reference {ref_file}")
                    rel_under_skill = ref_file.relative_to(skill_dir)
                    rel_ref = Path("skills") / skill_name / rel_under_skill
                    ref_digest, ref_size = _copy_checked(resolved_ref, stage_dir / rel_ref)
                    skill_entries.append(
                        FrozenAssetEntry(
                            kind="skill_reference",
                            logical_id=f"{skill_name}/{rel_under_skill.as_posix()}",
                            frozen_relpath=(Path(FROZEN_ASSETS_DIRNAME) / rel_ref).as_posix(),
                            sha256=ref_digest,
                            size_bytes=ref_size,
                        )
                    )

        _swap_directory_atomic(stage_dir, final_assets_dir)
    except BaseException:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    manifest = FrozenAssetManifest(
        format_version=BUNDLE_FORMAT_VERSION,
        core_prompt=core_prompt_entry,
        prompt_files=tuple(prompt_entries),
        skill_files=tuple(skill_entries),
        selected_skills=tuple(selected_skill_names),
    )
    harness_sha256 = compute_harness_sha256(resolved, manifest)
    bundle = FrozenHarnessBundle(
        bundle_format_version=BUNDLE_FORMAT_VERSION,
        harness_sha256=harness_sha256,
        resolved=resolved,
        assets=manifest,
    )
    write_json_atomic(target_run / RESOLVED_HARNESS_FILENAME, bundle.model_dump(mode="json"))
    return bundle


def verify_frozen_bundle(bundle: FrozenHarnessBundle, bundle_root: Path | str) -> FrozenHarnessBundle:
    """Verify format version, resolved invariants, harness_sha256, and every frozen asset file."""
    root = Path(bundle_root).expanduser().resolve()
    if bundle.bundle_format_version != BUNDLE_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported bundle_format_version={bundle.bundle_format_version}; expected {BUNDLE_FORMAT_VERSION}"
        )
    validate_resolved_invariants(bundle.resolved)

    expected_hash = compute_harness_sha256(
        bundle.resolved,
        bundle.assets,
        bundle_format_version=bundle.bundle_format_version,
    )
    if bundle.harness_sha256 != expected_hash:
        raise ValueError(
            f"Frozen harness bundle integrity failed: harness_sha256={bundle.harness_sha256!r} "
            f"does not match recomputed {expected_hash!r}"
        )

    frozen_root = (root / FROZEN_ASSETS_DIRNAME).resolve()
    asset_entries = (
        *((bundle.assets.core_prompt,) if bundle.assets.core_prompt is not None else ()),
        *bundle.assets.prompt_files,
        *bundle.assets.skill_files,
    )
    for entry in asset_entries:
        rel = Path(entry.frozen_relpath)
        if rel.is_absolute() or ".." in rel.parts or rel.parts[:1] != (FROZEN_ASSETS_DIRNAME,):
            raise ValueError(f"Illegal frozen_relpath in bundle manifest: {entry.frozen_relpath!r}")
        asset_path = (root / rel).resolve()
        if not asset_path.is_relative_to(frozen_root):
            raise ValueError(f"Frozen asset escapes {frozen_root}: {entry.frozen_relpath!r}")
        if not asset_path.is_file():
            raise ValueError(f"Missing frozen asset file: {asset_path}")
        actual_sha, actual_size = _sha256_file(asset_path)
        if actual_size != entry.size_bytes or actual_sha != entry.sha256:
            raise ValueError(
                f"Frozen asset tampered or corrupted: {entry.frozen_relpath!r} "
                f"(expected {entry.sha256[:12]}:{entry.size_bytes}, got {actual_sha[:12]}:{actual_size})"
            )
    return bundle


def load_and_verify_bundle(
    bundle_path: Path | str,
    *,
    tool_registry: Any = None,
) -> FrozenHarnessBundle:
    """Load resolved_harness.json from disk and verify its full cryptographic integrity."""
    path = Path(bundle_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Frozen harness bundle not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Failed to read frozen harness bundle {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Frozen harness bundle must be a JSON object: {path}")
    if raw.get("bundle_format_version") != BUNDLE_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported or missing bundle_format_version in {path}: {raw.get('bundle_format_version')!r}"
        )
    context = {"tool_registry": tool_registry} if tool_registry is not None else None
    bundle = FrozenHarnessBundle.model_validate(raw, context=context)
    return verify_frozen_bundle(bundle, path.parent)
