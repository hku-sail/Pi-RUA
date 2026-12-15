"""AST-enforced 5-layer unidirectional DAG and domain-inversion boundary tests (Architecture v2.3)."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

import pi_rua

PKG_NAME = pi_rua.__name__
PKG_ROOT = Path(pi_rua.__file__).resolve().parent

LAYER_ORDER = {
    "core": 0,
    "runtime": 1,
    "embodied": 2,
    "envs": 3,
    "interfaces": 4,
}

ALLOWED_TOP_LEVEL_DIRS = frozenset({*LAYER_ORDER.keys(), "resources", "__pycache__"})
ALLOWED_TOP_LEVEL_FILES = frozenset({"__init__.py", "__main__.py", "run.py", "py.typed"})

DELETED_LEGACY_FILES = (
    "core/gripper_status.py",
    "runtime/context/memory/writers/structured_facts.py",
    "runtime/context/gemini.py",
)

# Strict Layer-0 import allowlist: stdlib + pydantic + pi_rua.core only (no third-party sprawl).
CORE_ALLOWED_TOP_LEVEL_IMPORTS = frozenset(
    sys.stdlib_module_names | {"pydantic", "pydantic_core", PKG_NAME, "__future__"}
)

FORBIDDEN_RUNTIME_DOMAIN_TOOL_NAMES = frozenset({
    "move",
    "grasp",
    "release",
    "hold",
    "locate",
    "crop_zoom",
    "finish",
    "submit_subtask",
    "view_env_state",
    "capture_scene",
    "read_skill",
    "write_skill",
    "observe",
    "step",
})

# Multi-word / unambiguous embodied tool names checked via case-insensitive substring & f-strings.
FORBIDDEN_RUNTIME_TOOL_SUBSTRINGS = frozenset({
    "crop_zoom",
    "submit_subtask",
    "view_env_state",
    "capture_scene",
    "read_skill",
    "write_skill",
})

# Narrow ratcheted allowlist for genuine non-tool English/protocol tokens in Layer 1 runtime.
# NEVER expand this allowlist for embodied domain tools!
RUNTIME_NON_TOOL_STRING_ALLOWLIST: dict[str, frozenset[str]] = {
    "runtime/events/subscribers.py": frozenset({"step"}),
    "runtime/context/memory/contracts.py": frozenset({"step"}),
    "runtime/provider/backends/deepseek/file_broker.py": frozenset({"release"}),
}

# Phase 3 cleanup ratchet for Layer 0 core/ files that retain legacy schema/tool defaults.
# Do NOT expand these sets; remove entries as Phase 3 migrates them out of core/.
CORE_DOMAIN_SCHEMA_RATCHET: dict[str, frozenset[str]] = {
    # Phase 3 cleanup: remove legacy gripper_opening_m alias from core/proprioception.py
    "core/proprioception.py": frozenset({"gripper"}),
}

CORE_DOMAIN_TOOL_RATCHET: dict[str, frozenset[str]] = {
    # Phase 3 cleanup: move BASELINE_V2_TOOL_CONFIG_SPECS / LocateMethod tool names out of core/harness_spec.py
    "core/harness_spec.py": frozenset({
        "capture_scene",
        "crop_zoom",
        "finish",
        "grasp",
        "hold",
        "locate",
        "move",
        "release",
        "submit_subtask",
        "view_env_state",
    }),
    # Generic device input verb (press/hold/release-style UI gesture), not a manipulation tool
    "core/device_contracts.py": frozenset({"hold"}),
}

FORBIDDEN_DOMAIN_SCHEMA_TOKENS = frozenset({
    "control_pose",
    "gripper",
    "opening_status",
    "measured_opening_m",
    "scratch_snapshot",
    "world_frame",
    "robot_state",
    "native_steps",
    "grasp_acquired",
    "pose_reached",
    "arm_holding",
})

FORBIDDEN_PROMPT_TEMPLATE_SUBSTRINGS = (
    "Historical robot memory",
    "a different robot actor",
    "Update the running robotics notes",
    "expired multimodal robot history",
    "capture_scene",
    "crop_zoom",
)

RUNTIME_TOOL_AGNOSTIC_MODULES = (
    "runtime/tools/selection.py",
    "runtime/tools/presentation.py",
    "runtime/tools/toolkit.py",
    "runtime/context/projection.py",
    "runtime/audit.py",
    "runtime/agents/claude_code/tools.py",
    "runtime/agents/claude_code/model_binding.py",
    "runtime/execution/parallel.py",
    "runtime/execution/serial.py",
    "runtime/execution/scheduler.py",
)


def _docstring_constant_nodes(tree: ast.AST) -> set[ast.AST]:
    docs: set[ast.AST] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                docs.add(node.body[0].value)
    return docs


def _iter_code_strings(tree: ast.AST) -> list[tuple[int, str, bool]]:
    """Return ``(lineno, text, is_fstring)`` for every non-docstring string & f-string literal."""
    docs = _docstring_constant_nodes(tree)
    fstring_children: set[ast.AST] = set()
    results: list[tuple[int, str, bool]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            parts: list[str] = []
            for part in node.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    fstring_children.add(part)
                    parts.append(part.value)
                else:
                    parts.append("{}")
            results.append((node.lineno, "".join(parts), True))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node not in docs
            and node not in fstring_children
        ):
            results.append((node.lineno, node.value, False))
    return results


def _resolve_relative_module(file_path: Path, level: int, module: str | None) -> str:
    rel = file_path.relative_to(PKG_ROOT)
    pkg_parts = list(rel.parts[:-1])  # drop filename
    # level=1 means current package, level=2 means parent, etc.
    up = level - 1
    if up > len(pkg_parts):
        base_parts: list[str] = []
    elif up == 0:
        base_parts = pkg_parts
    else:
        base_parts = pkg_parts[:-up]
    parts = [PKG_NAME, *base_parts]
    if module:
        parts.extend(module.split("."))
    return ".".join(parts)


def _extract_static_import_target(expr: ast.AST) -> str | None:
    """Extract literal module name or prefix from string, f-string, or string concat."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if isinstance(expr, ast.JoinedStr):
        prefix: list[str] = []
        for part in expr.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                prefix.append(part.value)
            else:
                break
        joined = "".join(prefix).rstrip(".")
        return joined or None
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left = _extract_static_import_target(expr.left)
        right = _extract_static_import_target(expr.right)
        if left and right:
            return left + right
        if left:
            return left.rstrip(".") or None
    return None


def _is_dynamic_import_call(node: ast.Call) -> bool:
    fn = node.func
    if isinstance(fn, ast.Name) and fn.id in {"__import__", "import_module"}:
        return True
    if isinstance(fn, ast.Attribute) and fn.attr == "import_module":
        return True
    return False


def _extract_import_module_package(node: ast.Call) -> str | None:
    if len(node.args) >= 2:
        return _extract_static_import_target(node.args[1])
    for kw in node.keywords:
        if kw.arg == "package":
            return _extract_static_import_target(kw.value)
    return None


def _resolve_relative_from_package(package: str, dots: int, remainder: str | None) -> str:
    pkg_parts = package.split(".")
    up = dots - 1
    if up > len(pkg_parts):
        base_parts: list[str] = []
    elif up == 0:
        base_parts = pkg_parts
    else:
        base_parts = pkg_parts[:-up]
    if remainder:
        base_parts.extend(remainder.split("."))
    return ".".join(base_parts)


def _iter_imported_modules_from_tree(tree: ast.AST, file_path: Path) -> list[tuple[int, str]]:
    """Return every static and dynamic imported module name (including TYPE_CHECKING & functions)."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                resolved = _resolve_relative_module(file_path, node.level, node.module)
                found.append((node.lineno, resolved))
                for alias in node.names:
                    if alias.name != "*":
                        found.append((node.lineno, f"{resolved}.{alias.name}"))
            elif node.module:
                found.append((node.lineno, node.module))
                for alias in node.names:
                    if alias.name != "*":
                        found.append((node.lineno, f"{node.module}.{alias.name}"))
        elif isinstance(node, ast.Call) and _is_dynamic_import_call(node) and node.args:
            target = _extract_static_import_target(node.args[0])
            if not target:
                continue
            if target.startswith("."):
                dots = len(target) - len(target.lstrip("."))
                remainder = target.lstrip(".") or None
                explicit_pkg = _extract_import_module_package(node)
                if explicit_pkg:
                    target = _resolve_relative_from_package(explicit_pkg, dots, remainder)
                else:
                    target = _resolve_relative_module(file_path, dots, remainder)
            found.append((node.lineno, target))
    return found


def _iter_imported_modules(file_path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    return _iter_imported_modules_from_tree(tree, file_path)


class LayerBoundaryTests(unittest.TestCase):
    def test_top_level_package_contains_only_five_layers_and_facades(self) -> None:
        unexpected: list[str] = []
        for entry in sorted(PKG_ROOT.iterdir()):
            if entry.is_dir():
                if entry.name not in ALLOWED_TOP_LEVEL_DIRS:
                    unexpected.append(f"unexpected dir: {entry.name}/")
            else:
                if entry.name not in ALLOWED_TOP_LEVEL_FILES:
                    unexpected.append(f"unexpected file: {entry.name}")
        self.assertEqual(unexpected, [], f"Top-level package layout drift: {unexpected}")

    def test_strict_five_layer_unidirectional_dag_and_core_purity(self) -> None:
        violations: list[str] = []
        for layer, layer_rank in LAYER_ORDER.items():
            layer_dir = PKG_ROOT / layer
            self.assertTrue(layer_dir.is_dir(), f"Missing layer directory: {layer}")
            for py_file in sorted(layer_dir.rglob("*.py")):
                if "__pycache__" in py_file.parts:
                    continue
                rel = py_file.relative_to(PKG_ROOT).as_posix()
                for lineno, mod in _iter_imported_modules(py_file):
                    top = mod.split(".")[0]
                    if layer == "core" and top not in CORE_ALLOWED_TOP_LEVEL_IMPORTS:
                        violations.append(f"[CORE-EXT] {rel}:{lineno} imports disallowed {mod}")
                    if mod == PKG_NAME and layer != "interfaces":
                        violations.append(
                            f"[TOP-FACADE] {rel}:{lineno} imports bare top-level {PKG_NAME}"
                        )
                    elif mod.startswith(f"{PKG_NAME}."):
                        sub = mod.split(".")[1]
                        if sub in LAYER_ORDER:
                            if LAYER_ORDER[sub] > layer_rank:
                                violations.append(
                                    f"[UPWARD {layer}->{sub}] {rel}:{lineno} imports {mod}"
                                )
                        elif layer != "interfaces":
                            violations.append(
                                f"[NON-LAYER {layer}->top.{sub}] {rel}:{lineno} imports {mod}"
                            )

        self.assertEqual(
            violations,
            [],
            "Layer boundary violations detected:\n" + "\n".join(sorted(set(violations))),
        )

    def test_runtime_tool_infrastructure_has_zero_hardcoded_embodied_tool_names(self) -> None:
        hits: list[str] = []
        for rel in RUNTIME_TOOL_AGNOSTIC_MODULES:
            path = PKG_ROOT / rel
            self.assertTrue(path.is_file(), f"Missing module: {rel}")
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for lineno, text, _is_fstr in _iter_code_strings(tree):
                lowered = text.lower()
                if lowered in FORBIDDEN_RUNTIME_DOMAIN_TOOL_NAMES:
                    hits.append(f"{rel}:{lineno}: {text!r}")
                else:
                    for sub in FORBIDDEN_RUNTIME_TOOL_SUBSTRINGS:
                        if sub in lowered:
                            hits.append(f"{rel}:{lineno}: substring {sub!r} in {text!r}")
        self.assertEqual(
            hits,
            [],
            "Hardcoded embodied tool names found in Layer-1 runtime modules:\n"
            + "\n".join(hits),
        )

    def test_deleted_legacy_modules_do_not_reappear(self) -> None:
        present = [rel for rel in DELETED_LEGACY_FILES if (PKG_ROOT / rel).exists()]
        self.assertEqual(
            present,
            [],
            f"Deleted legacy modules must not exist in Architecture v2.3: {present}",
        )

    def test_entire_runtime_has_zero_hardcoded_embodied_tool_names(self) -> None:
        hits: list[str] = []
        runtime_dir = PKG_ROOT / "runtime"
        for py_file in sorted(runtime_dir.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            rel = py_file.relative_to(PKG_ROOT).as_posix()
            allowed = RUNTIME_NON_TOOL_STRING_ALLOWLIST.get(rel, frozenset())
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for lineno, text, _is_fstr in _iter_code_strings(tree):
                lowered = text.lower()
                if lowered in FORBIDDEN_RUNTIME_DOMAIN_TOOL_NAMES and lowered not in allowed:
                    hits.append(f"{rel}:{lineno}: {text!r}")
                for sub in FORBIDDEN_RUNTIME_TOOL_SUBSTRINGS:
                    if sub in lowered and sub not in allowed:
                        hits.append(f"{rel}:{lineno}: substring {sub!r} in {text!r}")
                if lowered == "wait_for_tools" and rel != "runtime/tools/jobs.py":
                    hits.append(f"{rel}:{lineno}: 'wait_for_tools' outside runtime/tools/jobs.py")
        self.assertEqual(
            hits,
            [],
            "Hardcoded embodied domain tool names found in Layer-1 runtime/:\n"
            + "\n".join(sorted(set(hits))),
        )

    def test_core_domain_tool_names_strictly_ratcheted(self) -> None:
        hits: list[str] = []
        core_dir = PKG_ROOT / "core"
        for py_file in sorted(core_dir.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            rel = py_file.relative_to(PKG_ROOT).as_posix()
            allowed = CORE_DOMAIN_TOOL_RATCHET.get(rel, frozenset())
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for lineno, text, _is_fstr in _iter_code_strings(tree):
                lowered = text.lower()
                if lowered in FORBIDDEN_RUNTIME_DOMAIN_TOOL_NAMES and lowered not in allowed:
                    hits.append(f"{rel}:{lineno}: {text!r}")
                for sub in FORBIDDEN_RUNTIME_TOOL_SUBSTRINGS:
                    if sub in lowered and sub not in allowed:
                        hits.append(f"{rel}:{lineno}: substring {sub!r} in {text!r}")
        self.assertEqual(
            hits,
            [],
            "Unratcheted embodied domain tool names found in Layer-0 core/:\n"
            + "\n".join(sorted(set(hits))),
        )

    def test_core_and_runtime_have_zero_domain_schema_tokens(self) -> None:
        hits: list[str] = []
        for layer in ("core", "runtime"):
            layer_dir = PKG_ROOT / layer
            for py_file in sorted(layer_dir.rglob("*.py")):
                if "__pycache__" in py_file.parts:
                    continue
                rel = py_file.relative_to(PKG_ROOT).as_posix()
                allowed = CORE_DOMAIN_SCHEMA_RATCHET.get(rel, frozenset()) if layer == "core" else frozenset()
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for lineno, text, _is_fstr in _iter_code_strings(tree):
                    lowered = text.lower()
                    for tok in FORBIDDEN_DOMAIN_SCHEMA_TOKENS:
                        if tok in lowered and tok not in allowed:
                            hits.append(f"{rel}:{lineno}: token {tok!r} in {text!r}")
        self.assertEqual(
            hits,
            [],
            "Hardcoded embodied domain schema tokens found in Layer 0/1 (core/ or runtime/):\n"
            + "\n".join(sorted(set(hits))),
        )

    def test_runtime_has_zero_domain_prompt_template_substrings(self) -> None:
        hits: list[str] = []
        runtime_dir = PKG_ROOT / "runtime"
        for py_file in sorted(runtime_dir.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            rel = py_file.relative_to(PKG_ROOT).as_posix()
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for lineno, text, _is_fstr in _iter_code_strings(tree):
                lowered = text.lower()
                for sub in FORBIDDEN_PROMPT_TEMPLATE_SUBSTRINGS:
                    if sub.lower() in lowered:
                        hits.append(f"{rel}:{lineno}: {sub!r} in {text!r}")
        self.assertEqual(
            hits,
            [],
            "Hardcoded domain prompt template substrings found in Layer-1 runtime/:\n"
            + "\n".join(sorted(set(hits))),
        )

    def test_embodied_presentation_has_no_numpy_or_manipulation_imports(self) -> None:
        pres_file = PKG_ROOT / "embodied" / "presentation.py"
        self.assertTrue(pres_file.is_file(), "Missing embodied/presentation.py")
        violations: list[str] = []
        for lineno, mod in _iter_imported_modules(pres_file):
            top = mod.split(".")[0]
            if top == "numpy":
                violations.append(f"embodied/presentation.py:{lineno} imports {mod}")
            if mod == f"{PKG_NAME}.embodied.manipulation" or mod.startswith(
                f"{PKG_NAME}.embodied.manipulation."
            ):
                violations.append(f"embodied/presentation.py:{lineno} imports {mod}")
        self.assertEqual(
            violations,
            [],
            "embodied/presentation.py must stay lightweight and domain-submodule-free:\n"
            + "\n".join(violations),
        )

    def test_assembly_and_episode_have_no_legacy_guardrail_coupling(self) -> None:
        assembly_src = (PKG_ROOT / "interfaces" / "assembly.py").read_text(encoding="utf-8")
        for forbidden in (
            "_EpisodeGuardrailListener",
            "_SkillReadListener",
            "_check_stagnation_before_motion",
            "submit_subtask",
        ):
            self.assertNotIn(forbidden, assembly_src, f"Legacy coupling {forbidden!r} in assembly.py")

        episode_src = (PKG_ROOT / "embodied" / "episode.py").read_text(encoding="utf-8")
        for forbidden in ("_MOTION_TOOLS", "_OBSERVATION_TOOLS"):
            self.assertNotIn(forbidden, episode_src, f"Legacy hardcoded set {forbidden!r} in episode.py")

    def test_boundary_scanner_detects_dynamic_imports_fstrings_and_substrings(self) -> None:
        snippet = """
import importlib
mod1 = importlib.import_module("pi_rua.embodied.presentation")
mod2 = importlib.import_module(".sub", package="pi_rua.embodied")
mod3 = __import__("pi_rua.__main__")
mod4 = importlib.import_module(f"pi_rua.envs.{name}")
msg = f"Historical Robot Memory {x} with Scratch_Snapshot_Id"
"""
        tree = ast.parse(snippet, filename="<synthetic>")
        fake_path = PKG_ROOT / "runtime" / "fake.py"
        mods = {mod for _, mod in _iter_imported_modules_from_tree(tree, fake_path)}
        self.assertIn("pi_rua.embodied.presentation", mods)
        self.assertIn("pi_rua.embodied.sub", mods)
        self.assertIn("pi_rua.__main__", mods)
        self.assertIn("pi_rua.envs", mods)

        strings = [text.lower() for _, text, _ in _iter_code_strings(tree)]
        self.assertTrue(any("historical robot memory" in s for s in strings))
        self.assertTrue(any("scratch_snapshot" in s for s in strings))


if __name__ == "__main__":
    unittest.main()
