"""Opt-in Codex context isolation; this is not a filesystem sandbox."""
from __future__ import annotations

import json
from pathlib import Path


def isolated_overrides(*, native_skills_enabled: bool = False) -> list[str]:
    overrides = [
        "skills.bundled.enabled=false",
        "features.skill_search=false",
        "features.plugins=false",
        "features.apps=false",
        "project_doc_max_bytes=0",
        'developer_instructions=""',
    ]
    if not native_skills_enabled:
        overrides.insert(1, "skills.include_instructions=false")
    return overrides


def disable_native_skills(
    codex,
    cwd: str,
    codex_home: Path,
    *,
    allowed_skill_root: Path | None = None,
    expected_skill_names: tuple[str, ...] | None = None,
) -> None:
    """Use app-server skill controls before creating the model thread.

    The pinned SDK lacks public skill methods; keep this RPC boundary here.
    Writes affect only the run's private CODEX_HOME, never the user's config.
    When allowed_skill_root is supplied (native_sdk disclosure mode), disable
    every discovered skill outside allowed_skill_root and assert that the
    surviving active skills match expected_skill_names exactly.
    """
    request = codex._client._request_raw
    params = {"cwds": [cwd], "forceReload": True}
    before = request("skills/list", params)
    allowed_root = allowed_skill_root.resolve() if allowed_skill_root is not None else None
    allowed_resolved_targets: tuple[Path, ...] = ()
    if allowed_root is not None and allowed_root.is_dir():
        targets: list[Path] = []
        for child in allowed_root.iterdir():
            if not child.is_dir():
                continue
            targets.append(child.resolve())
            # Reference-filtered skills materialize a real directory with a symlinked
            # SKILL.md; allow only that resolved SKILL.md file (never its unfiltered parent).
            skill_md = child / "SKILL.md"
            if skill_md.is_symlink():
                targets.append(skill_md.resolve())
        allowed_resolved_targets = tuple(targets)
    for group in _verified_groups(before):
        for skill in group["skills"]:
            raw_path = skill.get("path")
            in_allowed = False
            if allowed_root is not None and raw_path:
                # Match either logical path under allowed_root OR symlink-canonicalized target inside frozen_assets.
                skill_path = Path(raw_path)
                logical_match = (
                    skill_path.parent.resolve() == allowed_root
                    or str(skill_path).startswith(str(allowed_root) + "/")
                )
                resolved_skill = skill_path.resolve()
                canonical_match = any(
                    resolved_skill.is_relative_to(target) for target in allowed_resolved_targets
                )
                in_allowed = logical_match or canonical_match
            if skill.get("enabled", True) and not in_allowed:
                request("skills/config/write", {"path": raw_path, "enabled": False})
    after = request("skills/list", params)
    active = [
        skill
        for group in _verified_groups(after)
        for skill in group["skills"]
        if skill.get("enabled", True)
    ]
    (codex_home.parent / "codex_isolation.json").write_text(json.dumps({
        "cwd": cwd,
        "codex_home": str(codex_home),
        "overrides": isolated_overrides(native_skills_enabled=allowed_root is not None),
        "skills_before": before,
        "skills_after": after,
        "active_native_skills": len(active),
        "expected_native_skills": list(expected_skill_names) if expected_skill_names is not None else [],
        "filesystem_sandbox": False,
    }, indent=2))
    if allowed_root is None:
        if active:
            raise RuntimeError("Codex isolation failed: native skills remain enabled")
    elif expected_skill_names is not None:
        active_names = sorted(str(skill.get("name", "")) for skill in active)
        if active_names != sorted(expected_skill_names):
            raise RuntimeError(
                f"Codex native_sdk skill audit failed: active={active_names} != expected={sorted(expected_skill_names)}"
            )


def _verified_groups(response: dict) -> list[dict]:
    groups = response.get("data")
    if not isinstance(groups, list) or not groups:
        raise RuntimeError("Codex isolation failed: missing skill discovery result")
    if any(not isinstance(group.get("skills"), list) or group.get("errors") for group in groups):
        raise RuntimeError("Codex isolation failed: skill discovery is incomplete")
    return groups
