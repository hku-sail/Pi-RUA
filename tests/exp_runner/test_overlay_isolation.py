"""Tests for Phase 0 Thin Overlay Venv build decoupling, isolation, verification, freeze, and safe cleanup."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from exp_runner.config import build_episode_command, clean_env, verify_packages
from exp_runner.orchestrator import _resolve_run_planner_python, prepare_experiment
from exp_runner.overlay import (
    OVERLAY_BINDING_FILENAME,
    OVERLAY_MANIFEST_FILENAME,
    BaseVenvContaminationError,
    OverlayIntegrityError,
    clean_overlays,
    ensure_role_overlay,
    inspect_base_venv,
    is_overlay_python,
    list_overlays,
    overlay_dir_for_python,
    publish_overlay_snapshot,
    resolve_latest_overlay,
)
from exp_runner.run_store import AttemptStore, ManifestIntegrityError
from exp_runner.worklist import WorklistConfig


def _create_clean_base_venv(venv_dir: Path) -> Path:
    """Create a real, clean base venv using the current interpreter's base executable (no network)."""
    uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    base_exec = getattr(sys, "_base_executable", None) or sys.base_executable or sys.executable
    if Path(uv_bin).is_file():
        subprocess.run(
            [uv_bin, "venv", "--python", str(base_exec), str(venv_dir)],
            capture_output=True,
            text=True,
            check=True,
        )
    else:
        subprocess.run([str(base_exec), "-m", "venv", "--without-pip", str(venv_dir)], check=True)
    return venv_dir / "bin" / "python"


def _make_wheel(
    out_dir: Path,
    *,
    dist_name: str,
    version: str,
    pkg_name: str,
    files: dict[str, str],
    extra_packages: dict[str, dict[str, str]] | None = None,
    console_scripts: dict[str, str] | None = None,
) -> Path:
    """Build a valid PEP 427 pure-Python wheel without invoking external build tools."""
    norm_dist = dist_name.replace("-", "_")
    whl_path = out_dir / f"{norm_dist}-{version}-py3-none-any.whl"
    dist_info = f"{norm_dist}-{version}.dist-info"
    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, content in files.items():
            zf.writestr(f"{pkg_name}/{rel}", content)
        for extra_pkg, extra_files in (extra_packages or {}).items():
            for rel, content in extra_files.items():
                zf.writestr(f"{extra_pkg}/{rel}", content)
        zf.writestr(
            f"{dist_info}/METADATA",
            f"Metadata-Version: 2.1\nName: {dist_name}\nVersion: {version}\n",
        )
        zf.writestr(
            f"{dist_info}/WHEEL",
            "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        if console_scripts:
            lines = ["[console_scripts]"] + [f"{k} = {v}" for k, v in console_scripts.items()]
            zf.writestr(f"{dist_info}/entry_points.txt", "\n".join(lines) + "\n")
        zf.writestr(f"{dist_info}/RECORD", "")
    return whl_path


def _seed_fake_workspace(ws: Path, *, tag: str = "v1") -> list[Path]:
    """Populate a minimal workspace with root pyproject.toml, src/{pi_rua,exp_runner} and tools/{dashboard,traj_store}."""
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "pyproject.toml").write_text(
        '[project]\nname = "pi-rua"\nversion = "0.1.1+test"\n',
        encoding="utf-8",
    )
    h_pkg = ws / "src" / "pi_rua"
    h_pkg.mkdir(parents=True, exist_ok=True)
    h_init = f'__version__ = "0.1.1+test"\nBUILD_TAG = {tag!r}\n'
    h_lazy = f'LAZY_TAG = {tag!r}\n'
    (h_pkg / "__init__.py").write_text(h_init, encoding="utf-8")
    (h_pkg / "lazy_mod.py").write_text(h_lazy, encoding="utf-8")

    # exp_runner source (bundled in planner pi-rua wheel, excluded from native pi-rua-runtime wheel)
    er_pkg = ws / "src" / "exp_runner"
    er_pkg.mkdir(parents=True, exist_ok=True)
    er_init = f'RUNNER_TAG = {tag!r}\n'
    er_cli = f'def cli_tag():\n    print({tag!r})\n    return 0\n'
    (er_pkg / "__init__.py").write_text(er_init, encoding="utf-8")
    (er_pkg / "mini_cli.py").write_text(er_cli, encoding="utf-8")

    # tools/dashboard & tools/traj_store (must be decoupled from verify_packages!)
    db_static = ws / "tools" / "dashboard" / "dashboard" / "static"
    db_static.mkdir(parents=True, exist_ok=True)
    (ws / "tools" / "dashboard" / "dashboard" / "__init__.py").write_text('DASH = "v1"\n', encoding="utf-8")
    (db_static / "dashboard.js").write_text("console.log('v1');\n", encoding="utf-8")
    (ws / "tools" / "traj_store").mkdir(parents=True, exist_ok=True)
    (ws / "tools" / "traj_store" / "cli.py").write_text("TRAJ = 'v1'\n", encoding="utf-8")

    whl_dir = ws / f"_wheels_{tag}"
    whl_dir.mkdir(parents=True, exist_ok=True)
    wheels = [
        _make_wheel(
            whl_dir,
            dist_name="pi-rua",
            version="0.1.1+test",
            pkg_name="pi_rua",
            files={"__init__.py": h_init, "lazy_mod.py": h_lazy},
            extra_packages={"exp_runner": {"__init__.py": er_init, "mini_cli.py": er_cli}},
            console_scripts={"pi-rua-test": "exp_runner.mini_cli:cli_tag"},
        ),
        _make_wheel(
            whl_dir,
            dist_name="pi-rua-runtime",
            version="0.1.1+test",
            pkg_name="pi_rua",
            files={"__init__.py": h_init, "lazy_mod.py": h_lazy},
        ),
    ]
    return wheels


class ThinOverlayIsolationTests(unittest.TestCase):
    def test_thin_overlay_import_isolation_clean_env_pth_metadata_and_grandchild(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ov_iso_") as tmp:
            t = Path(tmp)
            ws = t / "ws"
            wheels = _seed_fake_workspace(ws, tag="v1")

            base_planner_py = _create_clean_base_venv(t / "base_planner")
            base_native_py = _create_clean_base_venv(t / "base_native")

            # Seed third-party heavy dep + .pth inside base venvs
            p_sp = inspect_base_venv(base_planner_py).site_packages[0]
            (p_sp / "fake_thirdparty_planner.py").write_text("KIND = 'planner_dep'\n", encoding="utf-8")
            pth_target = p_sp / "_editable_thirdparty"
            pth_target.mkdir()
            (pth_target / "from_base_pth.py").write_text("FROM_PTH = 123\n", encoding="utf-8")
            (p_sp / "thirdparty.pth").write_text(str(pth_target) + "\n", encoding="utf-8")

            n_sp = inspect_base_venv(base_native_py).site_packages[0]
            (n_sp / "fake_robosuite.py").write_text("ROBOSUITE_VER = '1.4.0'\n", encoding="utf-8")

            ov_root = t / "overlays"
            pub = publish_overlay_snapshot(
                ws,
                wheels=wheels,
                overlay_root=ov_root,
                planner_base_python=base_planner_py,
            )
            ov_dir = Path(pub["overlay_dir"])
            ov_planner = Path(pub["planner_python"])
            ov_native = ensure_role_overlay(ov_dir, role="native", base_python=base_native_py, label="libero")

            self.assertTrue(is_overlay_python(ov_planner))
            self.assertTrue(is_overlay_python(ov_native))
            self.assertEqual(overlay_dir_for_python(ov_planner), ov_dir.resolve())
            self.assertEqual(overlay_dir_for_python(ov_native), ov_dir.resolve())
            self.assertEqual(resolve_latest_overlay(ov_root), ov_dir.resolve())

            # Console script shebang must point to final published path, NOT .tmp
            script_path = ov_planner.parent / "pi-rua-test"
            self.assertTrue(script_path.is_file())
            first_line = script_path.read_text(encoding="utf-8").splitlines()[0]
            self.assertNotIn(".tmp", first_line)
            self.assertIn(str(ov_planner), first_line)

            # Verify under clean_env() (PYTHONPATH="", PYTHONNOUSERSITE="1") + grandchild inheritance
            probe = (
                "import importlib.metadata as m, json, subprocess, sys; "
                "import pi_rua, exp_runner, fake_thirdparty_planner, from_base_pth; "
                "child = subprocess.check_output("
                "[sys.executable, '-c', 'import pi_rua, sys; print(pi_rua.BUILD_TAG, sys.prefix)'], "
                "text=True).strip(); "
                "print(json.dumps({"
                "'tag': pi_rua.BUILD_TAG, "
                "'dist_ver': m.version('pi-rua'), "
                "'er': exp_runner.RUNNER_TAG, "
                "'dep': fake_thirdparty_planner.KIND, "
                "'pth': from_base_pth.FROM_PTH, "
                "'prefix': sys.prefix, "
                "'child': child}))"
            )
            out = subprocess.check_output([str(ov_planner), "-c", probe], cwd="/", env=clean_env(), text=True)
            data = json.loads(out)
            self.assertEqual(data["tag"], "v1")
            self.assertEqual(data["dist_ver"], "0.1.1+test")
            self.assertEqual(data["er"], "v1")
            self.assertEqual(data["dep"], "planner_dep")
            self.assertEqual(data["pth"], 123)
            self.assertEqual(data["child"], f"v1 {data['prefix']}")

            # Native overlay sees fake_robosuite + pi_rua_runtime, NOT planner-only exp_runner
            native_out = subprocess.check_output(
                [
                    str(ov_native),
                    "-c",
                    "import importlib.metadata as m, importlib.util, json, pi_rua, fake_robosuite; "
                    "print(json.dumps({'tag': pi_rua.BUILD_TAG, 'rs': fake_robosuite.ROBOSUITE_VER, "
                    "'rt_ver': m.version('pi-rua-runtime'), "
                    "'has_exp_runner': importlib.util.find_spec('exp_runner') is not None}))",
                ],
                cwd="/",
                env=clean_env(),
                text=True,
            )
            ndata = json.loads(native_out)
            self.assertEqual(ndata["tag"], "v1")
            self.assertEqual(ndata["rs"], "1.4.0")
            self.assertEqual(ndata["rt_ver"], "0.1.1+test")
            self.assertFalse(ndata["has_exp_runner"])

            # site-packages & overlay_manifest.json must be read-only frozen
            bind_doc = json.loads((ov_planner.parent.parent / OVERLAY_BINDING_FILENAME).read_text())
            sp_dir = ov_planner.parent.parent / "lib" / bind_doc["py_subdir"] / "site-packages"
            self.assertEqual(stat.S_IMODE(sp_dir.stat().st_mode) & 0o222, 0)
            self.assertEqual(stat.S_IMODE((ov_dir / OVERLAY_MANIFEST_FILENAME).stat().st_mode) & 0o222, 0)

    def test_live_v1_process_unaffected_by_rebuild_v2_and_concurrent_lazy_bind(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ov_conc_") as tmp:
            t = Path(tmp)
            ws = t / "ws"
            ov_root = t / "overlays"
            base_planner = _create_clean_base_venv(t / "base_planner")
            base_native = _create_clean_base_venv(t / "base_native")

            wheels_v1 = _seed_fake_workspace(ws, tag="v1")
            pub_v1 = publish_overlay_snapshot(
                ws, wheels=wheels_v1, overlay_root=ov_root, planner_base_python=base_planner
            )
            ov_v1_dir = Path(pub_v1["overlay_dir"])
            ov_v1_py = Path(pub_v1["planner_python"])

            # Start a live background process pinned to V1 that waits for gate_file before lazy-importing lazy_mod
            ready_file = t / "v1_ready"
            gate_file = t / "release_v1"
            live_script = (
                "import json, pathlib, time, pi_rua\n"
                f"pathlib.Path({str(ready_file)!r}).write_text(pi_rua.BUILD_TAG)\n"
                f"while not pathlib.Path({str(gate_file)!r}).exists():\n"
                "    time.sleep(0.02)\n"
                "from pi_rua import lazy_mod\n"
                "print(json.dumps({'init': pi_rua.BUILD_TAG, 'lazy': lazy_mod.LAZY_TAG}))\n"
            )
            proc = subprocess.Popen(
                [str(ov_v1_py), "-c", live_script],
                cwd="/",
                env=clean_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                deadline = time.monotonic() + 10.0
                while not ready_file.is_file() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(ready_file.is_file(), "V1 live process failed to start")

                # Rebuild V2 while V1 process is actively running!
                wheels_v2 = _seed_fake_workspace(ws, tag="v2")
                pub_v2 = publish_overlay_snapshot(
                    ws, wheels=wheels_v2, overlay_root=ov_root, planner_base_python=base_planner
                )
                ov_v2_dir = Path(pub_v2["overlay_dir"])
                self.assertNotEqual(ov_v1_dir, ov_v2_dir)
                self.assertEqual(resolve_latest_overlay(ov_root), ov_v2_dir.resolve())

                # Concurrent lazy bind of native overlay across 6 threads must be race-free
                with ThreadPoolExecutor(max_workers=6) as pool:
                    futs = [
                        pool.submit(ensure_role_overlay, ov_v2_dir, role="native", base_python=base_native, label="libero")
                        for _ in range(6)
                    ]
                    results = [f.result() for f in futs]
                self.assertEqual(len(set(results)), 1)

                # Release V1 process and confirm it finishes cleanly with 100% V1 code (even lazy imports!)
                gate_file.write_text("go")
                out, err = proc.communicate(timeout=10.0)
                self.assertEqual(proc.returncode, 0, f"V1 process failed: {err}")
                payload = json.loads(out)
                self.assertEqual(payload, {"init": "v1", "lazy": "v1"})

                # Meanwhile V2 overlay executes V2 code
                v2_out = subprocess.check_output(
                    [str(pub_v2["planner_python"]), "-c", "import pi_rua; print(pi_rua.BUILD_TAG)"],
                    cwd="/",
                    env=clean_env(),
                    text=True,
                ).strip()
                self.assertEqual(v2_out, "v2")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()

    def test_base_venv_contamination_rejected_by_default_and_allowed_on_opt_in(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ov_contam_") as tmp:
            t = Path(tmp)
            ws = t / "ws"
            wheels = _seed_fake_workspace(ws, tag="v1")
            ov_root = t / "overlays"
            base_py = _create_clean_base_venv(t / "dirty_base")
            sp = inspect_base_venv(base_py).site_packages[0]

            # Plant residual self-developed package & dist-info in base venv
            (sp / "pi_rua").mkdir()
            (sp / "pi_rua" / "__init__.py").write_text('BUILD_TAG = "stale_base"\n')
            (sp / "pi_rua-0.0.1.dist-info").mkdir()

            with self.assertRaises(BaseVenvContaminationError) as ctx:
                publish_overlay_snapshot(ws, wheels=wheels, overlay_root=ov_root, planner_base_python=base_py)
            self.assertIn("pi_rua", str(ctx.exception))
            self.assertIn("uv pip uninstall", str(ctx.exception))
            self.assertIn("pi-rua pi-rua-runtime", str(ctx.exception))
            self.assertIn("uni-robot-agent uni-robot-agent-runtime", str(ctx.exception))

            # Explicit transition opt-in succeeds and overlay shadows base on sys.path
            pub = publish_overlay_snapshot(
                ws,
                wheels=wheels,
                overlay_root=ov_root,
                planner_base_python=base_py,
                allow_base_residuals=True,
            )
            tag = subprocess.check_output(
                [str(pub["planner_python"]), "-c", "import pi_rua; print(pi_rua.BUILD_TAG)"],
                cwd="/",
                env=clean_env(),
                text=True,
            ).strip()
            self.assertEqual(tag, "v1")

    def test_legacy_uni_robot_agent_base_venv_contamination_still_rejected(self) -> None:
        from unittest.mock import patch

        from exp_runner.overlay import _clean_probe_env

        with tempfile.TemporaryDirectory(prefix="ov_legacy_contam_") as tmp:
            t = Path(tmp)
            ws = t / "ws"
            wheels = _seed_fake_workspace(ws, tag="v1")
            ov_root = t / "overlays"

            # Legacy planner base venv containing uni_robot_agent + dist-info
            legacy_planner = _create_clean_base_venv(t / "legacy_planner")
            sp_p = inspect_base_venv(legacy_planner).site_packages[0]
            (sp_p / "uni_robot_agent").mkdir()
            (sp_p / "uni_robot_agent" / "__init__.py").write_text('BUILD_TAG = "legacy"\n')
            (sp_p / "uni_robot_agent-0.1.1.dist-info").mkdir()

            with self.assertRaises(BaseVenvContaminationError) as ctx_p:
                publish_overlay_snapshot(ws, wheels=wheels, overlay_root=ov_root, planner_base_python=legacy_planner)
            self.assertIn("uni_robot_agent", str(ctx_p.exception))
            self.assertIn("uni-robot-agent uni-robot-agent-runtime", str(ctx_p.exception))
            self.assertIn("pi-rua pi-rua-runtime", str(ctx_p.exception))

            # Legacy native base venv containing uni_robot_agent_runtime dist-info
            clean_planner = _create_clean_base_venv(t / "clean_planner")
            pub = publish_overlay_snapshot(ws, wheels=wheels, overlay_root=ov_root, planner_base_python=clean_planner)
            legacy_native = _create_clean_base_venv(t / "legacy_native")
            sp_n = inspect_base_venv(legacy_native).site_packages[0]
            (sp_n / "uni_robot_agent_runtime-0.1.1.dist-info").mkdir()

            with self.assertRaises(BaseVenvContaminationError) as ctx_n:
                ensure_role_overlay(pub["overlay_dir"], role="native", base_python=legacy_native, label="legacy")
            self.assertIn("uni_robot_agent_runtime-0.1.1.dist-info", str(ctx_n.exception))

            # Both clean_env() and _clean_probe_env() strip PI_RUA_* and legacy UNI_ROBOT_AGENT_* vars
            with patch.dict(
                os.environ,
                {"PI_RUA_API_KEY": "secret-new", "UNI_ROBOT_AGENT_API_KEY": "secret-old", "KEEP_ME": "1"},
            ):
                ce = clean_env()
                pe = _clean_probe_env()
            for env_map in (ce, pe):
                self.assertNotIn("PI_RUA_API_KEY", env_map)
                self.assertNotIn("UNI_ROBOT_AGENT_API_KEY", env_map)
                self.assertEqual(env_map.get("KEEP_ME"), "1")

    def test_verify_packages_decouples_dashboard_and_traj_store_and_detects_core_drift(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ov_verify_") as tmp:
            t = Path(tmp)
            ws = t / "ws"
            wheels = _seed_fake_workspace(ws, tag="v1")
            ov_root = t / "overlays"
            base_py = _create_clean_base_venv(t / "base_planner")
            publish_overlay_snapshot(ws, wheels=wheels, overlay_root=ov_root, planner_base_python=base_py)

            rt_cfg = {"planner_python": str(base_py), "overlay_root": str(ov_root)}
            bm_cfg = {"name": "libero", "verify_native_harness": True, "native_python": str(base_py)}

            ev = verify_packages(ws, rt_cfg, bm_cfg)
            self.assertEqual(ev["mode"], "thin_overlay")

            # Editing tools/dashboard JS/py and traj_store must NOT fail simulation verify_packages()
            (ws / "tools" / "dashboard" / "dashboard" / "static" / "dashboard.js").write_text("console.log('edited');\n")
            (ws / "tools" / "dashboard" / "dashboard" / "__init__.py").write_text('DASH = "edited"\n')
            (ws / "tools" / "traj_store" / "cli.py").write_text("TRAJ = 'edited'\n")
            ev2 = verify_packages(ws, rt_cfg, bm_cfg)
            self.assertEqual(ev2["overlay_id"], ev["overlay_id"])

            # Editing simulation-critical src/pi_rua MUST fail verify_packages()
            (ws / "src" / "pi_rua" / "lazy_mod.py").write_text('LAZY_TAG = "drifted"\n')
            with self.assertRaises(OverlayIntegrityError) as ctx:
                verify_packages(ws, rt_cfg, bm_cfg)
            self.assertIn("src/pi_rua", str(ctx.exception))

    def test_batch_freeze_and_resume_locked_to_original_overlay_after_source_drift(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ov_freeze_") as tmp:
            t = Path(tmp)
            ws = t / "ws"
            ov_root = t / "overlays"
            lock_dir = t / "locks"
            scratch_root = t / "scratch"
            base_planner = _create_clean_base_venv(t / "base_planner")
            base_native = _create_clean_base_venv(t / "base_native")

            wheels_v1 = _seed_fake_workspace(ws, tag="v1")
            pub_v1 = publish_overlay_snapshot(
                ws, wheels=wheels_v1, overlay_root=ov_root, planner_base_python=base_planner
            )
            ov_v1_dir = Path(pub_v1["overlay_dir"])
            ov_v1_id = pub_v1["overlay_id"]

            # Seed minimal configs/ and experiments/ for prepare_experiment()
            (ws / "configs" / "benchmarks").mkdir(parents=True)
            (ws / "configs" / "tasksets").mkdir(parents=True)
            (ws / "configs" / "protocols").mkdir(parents=True)
            (ws / "configs" / "models").mkdir(parents=True)
            (ws / "experiments").mkdir(parents=True)

            (ws / "configs" / "runtime.local.yaml").write_text(
                yaml.safe_dump(
                    {
                        "planner_python": str(base_planner),
                        "overlay_root": str(ov_root),
                        "cache_dir": str(t / "cache"),
                        "scratch_root": str(scratch_root),
                        "lock_dir": str(lock_dir),
                        "work_dirs": str(ws / "work_dirs"),
                    }
                )
            )
            (ws / "configs" / "benchmarks" / "libero.yaml").write_text(
                yaml.safe_dump(
                    {
                        "name": "libero",
                        "integration": "robouse",
                        "runtime_profile": "libero",
                        "native_python": str(base_native),
                        "verify_native_harness": True,
                        "cameras": ["agentview"],
                    }
                )
            )
            (ws / "configs" / "tasksets" / "tiny.yaml").write_text(
                yaml.safe_dump(
                    {
                        "name": "tiny",
                        "benchmark": "libero",
                        "mode": "seed_grid",
                        "seeds": [0],
                        "tasks": [{"id": "libero-goal-0", "suite": "libero_goal"}],
                    }
                )
            )
            (ws / "configs" / "protocols" / "v2_proto.yaml").write_text(
                yaml.safe_dump(
                    {
                        "schema_version": 2,
                        "name": "v2_proto",
                        "skills": {"enabled": False},
                        "sensors": {"cameras": ["agentview", "robot0_eye_in_hand"]},
                    }
                )
            )
            (ws / "configs" / "models" / "dummy_model.yaml").write_text(
                yaml.safe_dump(
                    {
                        "name": "dummy_model",
                        "model": "dummy-v1",
                        "provider_profile": "passthrough.responses",
                        "provider_url": "http://127.0.0.1:1/v1",
                        "api_key_env": "DUMMY_KEY",
                        "api_key_default": "EMPTY",
                    }
                )
            )
            spec_path = ws / "experiments" / "dyn_test.yaml"
            spec_path.write_text(
                yaml.safe_dump(
                    {
                        "name": "dyn_test",
                        "benchmark": "libero",
                        "taskset": "tiny",
                        "protocol": "v2_proto",
                        "model": "dummy_model",
                        "execution": {"scheduler": "dynamic_worklist", "concurrency": 1, "repeats": 1, "gpus": [0]},
                    }
                )
            )

            from exp_runner.config import resolve_experiment

            from pi_rua.core.spec import EpisodeRunSpec

            resolved = resolve_experiment(spec_path, offline=True, root=ws)
            run_dir = prepare_experiment(resolved, output_dir=ws / "work_dirs" / "libero" / "run_v1")

            manifest = json.loads((run_dir / "manifest.json").read_text())
            exp_doc = json.loads((run_dir / "experiment.json").read_text())
            self.assertEqual(manifest["runtime"]["overlay_id"], ov_v1_id)
            self.assertEqual(exp_doc["overlay_id"], ov_v1_id)
            self.assertTrue(is_overlay_python(manifest["runtime"]["planner_python"]))
            self.assertTrue(is_overlay_python(manifest["benchmark"]["native_python"]))
            self.assertEqual(overlay_dir_for_python(manifest["runtime"]["planner_python"]), ov_v1_dir.resolve())
            self.assertEqual(overlay_dir_for_python(manifest["benchmark"]["native_python"]), ov_v1_dir.resolve())

            # Now mutate live src/ to V2 AND publish a brand new Overlay V2 (LATEST -> V2)
            wheels_v2 = _seed_fake_workspace(ws, tag="v2")
            pub_v2 = publish_overlay_snapshot(
                ws, wheels=wheels_v2, overlay_root=ov_root, planner_base_python=base_planner
            )
            self.assertNotEqual(pub_v2["overlay_id"], ov_v1_id)

            # Resume / recovery of run_v1 MUST still pass and remain pinned to V1 (NOT V2!)
            store = AttemptStore(run_dir, lock_dir=lock_dir)
            owner = store.acquire_owner(verify_frozen_assets=True)
            try:
                report = store.recover(owner, verify_frozen_assets=True)
                self.assertEqual(report.manifest["runtime"]["overlay_id"], ov_v1_id)
            finally:
                owner.release()

            self.assertEqual(_resolve_run_planner_python(run_dir, ws), manifest["runtime"]["planner_python"])
            cmd = build_episode_command(
                root=ws,
                runtime_cfg=manifest["runtime"],
                benchmark_cfg=manifest["benchmark"],
                protocol_cfg=manifest["protocol"],
                model_cfg=manifest["model"],
                unit=manifest["units"][0],
                gpu=0,
                port=19500,
                output_runs_dir=t / "runs_out" / "runs",
                harness_bundle_path=Path(manifest["harness_bundle_path"]),
            )
            self.assertEqual(cmd[0], manifest["runtime"]["planner_python"])
            ep_spec = EpisodeRunSpec.model_validate_json(Path(cmd[4]).read_text(encoding="utf-8"))
            self.assertEqual(ep_spec.deploy.runtime_python, manifest["benchmark"]["native_python"])

            # Tampering with frozen overlay manifest read-only bit is caught on resume
            os.chmod(ov_v1_dir / OVERLAY_MANIFEST_FILENAME, 0o644)
            with self.assertRaises(ManifestIntegrityError):
                store.acquire_owner(verify_frozen_assets=True)

    def test_clean_overlays_protects_active_locks_resumable_runs_and_latest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ov_clean_") as tmp:
            t = Path(tmp)
            ws = t / "ws"
            ov_root = t / "overlays"
            lock_dir = t / "locks"
            lock_dir.mkdir()
            work_dirs = ws / "work_dirs"
            work_dirs.mkdir(parents=True)
            base_planner = _create_clean_base_venv(t / "base_planner")

            ov_ids: list[str] = []
            for idx in range(1, 5):
                wheels = _seed_fake_workspace(ws, tag=f"v{idx}")
                pub = publish_overlay_snapshot(
                    ws,
                    wheels=wheels,
                    overlay_root=ov_root,
                    planner_base_python=base_planner,
                    overlay_id=f"build_20261122T00000{idx}Z_tag{idx}",
                )
                ov_ids.append(pub["overlay_id"])
            # ov_ids[0]=build_1 (active lock), [1]=build_2 (resumable), [2]=build_3 (completed), [3]=build_4 (LATEST)

            # 1. Active locked run referencing build_1
            run_active = work_dirs / "libero" / "run_active"
            run_active.mkdir(parents=True)
            (run_active / "experiment.json").write_text(
                json.dumps({"scheduler": "dynamic_worklist", "layout_version": 2, "run_id": "run_active_id", "overlay_id": ov_ids[0]})
            )
            (run_active / "manifest.json").write_text(
                json.dumps(
                    {
                        "scheduler": "dynamic_worklist",
                        "layout_version": 2,
                        "run_id": "run_active_id",
                        "runtime": {"overlay_id": ov_ids[0], "lock_dir": str(lock_dir)},
                    }
                )
            )
            (run_active / "run_control.json").write_text(json.dumps({"control_state": "completed"}))

            # 2. Resumable (interrupted) run referencing build_2
            run_resumable = work_dirs / "libero" / "run_resumable"
            run_resumable.mkdir(parents=True)
            (run_resumable / "experiment.json").write_text(
                json.dumps({"scheduler": "dynamic_worklist", "layout_version": 2, "run_id": "run_resumable_id", "overlay_id": ov_ids[1]})
            )
            (run_resumable / "manifest.json").write_text(
                json.dumps(
                    {
                        "scheduler": "dynamic_worklist",
                        "layout_version": 2,
                        "run_id": "run_resumable_id",
                        "runtime": {"overlay_id": ov_ids[1], "lock_dir": str(lock_dir)},
                    }
                )
            )
            (run_resumable / "run_control.json").write_text(json.dumps({"control_state": "interrupted"}))

            # 3. Completed run referencing build_3 (safe to prune when outside keep=1)
            run_done = work_dirs / "libero" / "run_done"
            run_done.mkdir(parents=True)
            (run_done / "experiment.json").write_text(
                json.dumps({"scheduler": "dynamic_worklist", "layout_version": 2, "run_id": "run_done_id", "overlay_id": ov_ids[2]})
            )
            (run_done / "manifest.json").write_text(
                json.dumps(
                    {
                        "scheduler": "dynamic_worklist",
                        "layout_version": 2,
                        "run_id": "run_done_id",
                        "runtime": {"overlay_id": ov_ids[2], "lock_dir": str(lock_dir)},
                    }
                )
            )
            (run_done / "run_control.json").write_text(json.dumps({"control_state": "completed"}))
            (run_done / "worklist_state.json").write_text(
                json.dumps({"counts": {"pending_jobs": 0, "running_jobs": 0, "archive_pending": 0}})
            )

            # Hold an active flock on run_active_id.lock from a child process (flock is per-open-file-desc)
            lock_file = lock_dir / "run_active_id.lock"
            hold_ready = t / "lock_ready"
            hold_release = t / "lock_release"
            holder = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import fcntl, os, pathlib, time\n"
                    f"fd = os.open({str(lock_file)!r}, os.O_CREAT | os.O_RDWR, 0o644)\n"
                    "fcntl.flock(fd, fcntl.LOCK_EX)\n"
                    f"pathlib.Path({str(hold_ready)!r}).write_text('locked')\n"
                    f"while not pathlib.Path({str(hold_release)!r}).exists():\n"
                    "    time.sleep(0.02)\n",
                ]
            )
            try:
                deadline = time.monotonic() + 5.0
                while not hold_ready.is_file() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(hold_ready.is_file())

                dry = clean_overlays(ws, overlay_root=ov_root, keep=1, dry_run=True, work_dirs=work_dirs, lock_dir=lock_dir)
                self.assertEqual(dry["deleted"], [ov_ids[2]])
                self.assertIn(ov_ids[0], dry["protected"])
                self.assertIn(ov_ids[1], dry["protected"])
                self.assertIn(ov_ids[3], dry["protected"])
                self.assertTrue((ov_root / ov_ids[2]).is_dir())

                real = clean_overlays(ws, overlay_root=ov_root, keep=1, dry_run=False, work_dirs=work_dirs, lock_dir=lock_dir)
                self.assertEqual(real["deleted"], [ov_ids[2]])
                self.assertFalse((ov_root / ov_ids[2]).exists())
                for kept_id in (ov_ids[0], ov_ids[1], ov_ids[3]):
                    self.assertTrue((ov_root / kept_id).is_dir(), f"Protected overlay {kept_id} was deleted!")

                listed = [r["overlay_id"] for r in list_overlays(ws, overlay_root=ov_root)]
                self.assertEqual(listed, [ov_ids[0], ov_ids[1], ov_ids[3]])
            finally:
                hold_release.write_text("done")
                holder.wait(timeout=5.0)

    def test_long_path_console_script_trampoline_uv_and_pure_python_fallback(self) -> None:

        with tempfile.TemporaryDirectory(prefix="ov_long_") as tmp:
            # Force >135-char overlay python path so uv emits #!/bin/sh '''exec' trampoline
            deep_root = Path(tmp) / ("nested_directory_segment_" * 4) / "overlays"
            ws = Path(tmp) / "ws"
            wheels = _seed_fake_workspace(ws, tag="v_long")
            base_py = _create_clean_base_venv(Path(tmp) / "base_p")

            pub_uv = publish_overlay_snapshot(ws, wheels=wheels, overlay_root=deep_root, planner_base_python=base_py)
            script_uv = Path(pub_uv["planner_python"]).parent / "pi-rua-test"
            self.assertGreater(len(str(pub_uv["planner_python"])), 125)
            content_uv = script_uv.read_text(encoding="utf-8")
            self.assertNotIn(".tmp", content_uv)
            out_uv = subprocess.check_output([str(script_uv)], cwd="/", env=clean_env(), text=True).strip()
            self.assertEqual(out_uv, "v_long")

            # Also verify pure-Python wheel unpacker fallback under long paths
            pub_py = publish_overlay_snapshot(
                ws,
                wheels=wheels,
                overlay_root=deep_root,
                planner_base_python=base_py,
                overlay_id="build_20261122T120099Z_purepy",
                find_uv_fn=lambda: None,
            )
            script_py = Path(pub_py["planner_python"]).parent / "pi-rua-test"
            self.assertIn("#!/bin/sh", script_py.read_text(encoding="utf-8"))
            out_py = subprocess.check_output([str(script_py)], cwd="/", env=clean_env(), text=True).strip()
            self.assertEqual(out_py, "v_long")

    def test_corrupt_role_binding_fails_loudly_never_upgrades_to_latest_and_worker_python_bound(self) -> None:
        from exp_runner.cli import _maybe_reexec_frozen_overlay
        from exp_runner.config import resolve_experiment
        from exp_runner.overlay import OverlayError, _rmtree_readonly
        from exp_runner.worker import run_prepared_worker

        with tempfile.TemporaryDirectory(prefix="ov_failclosed_") as tmp:
            t = Path(tmp)
            ws = t / "ws"
            ov_root = t / "overlays"
            lock_dir = t / "locks"
            base_planner = _create_clean_base_venv(t / "base_planner")
            base_native = _create_clean_base_venv(t / "base_native")
            base_worker = _create_clean_base_venv(t / "base_worker")

            wheels_v1 = _seed_fake_workspace(ws, tag="v1")
            pub_v1 = publish_overlay_snapshot(ws, wheels=wheels_v1, overlay_root=ov_root, planner_base_python=base_planner)
            ov_v1_dir = Path(pub_v1["overlay_dir"])

            for sub in ("benchmarks", "tasksets", "protocols", "models"):
                (ws / "configs" / sub).mkdir(parents=True)
            (ws / "experiments").mkdir(parents=True)
            (ws / "configs" / "runtime.local.yaml").write_text(
                yaml.safe_dump(
                    {
                        "planner_python": str(base_planner),
                        "overlay_root": str(ov_root),
                        "cache_dir": str(t / "cache"),
                        "scratch_root": str(t / "scratch"),
                        "lock_dir": str(lock_dir),
                        "work_dirs": str(ws / "work_dirs"),
                    }
                )
            )
            (ws / "configs" / "benchmarks" / "ms.yaml").write_text(
                yaml.safe_dump(
                    {
                        "name": "ms",
                        "integration": "robouse",
                        "runtime_profile": "maniskill_gpu",
                        "native_python": str(base_native),
                        "worker_python": str(base_worker),
                        "verify_native_harness": True,
                        "cameras": ["scene"],
                    }
                )
            )
            (ws / "configs" / "tasksets" / "tiny.yaml").write_text(
                yaml.safe_dump({"name": "tiny", "benchmark": "ms", "mode": "seed_grid", "seeds": [0], "tasks": [{"id": "t0"}]})
            )
            (ws / "configs" / "protocols" / "p1.yaml").write_text(
                yaml.safe_dump(
                    {
                        "schema_version": 2,
                        "name": "p1",
                        "skills": {"enabled": False},
                        "mcp_tools": {"locate": {"enabled": False}},
                        "sensors": {"cameras": ["scene"]},
                    }
                )
            )
            (ws / "configs" / "models" / "m1.yaml").write_text(
                yaml.safe_dump(
                    {
                        "name": "m1",
                        "model": "m1",
                        "provider_profile": "passthrough.responses",
                        "provider_url": "http://127.0.0.1:1/v1",
                        "api_key_env": "M1_KEY",
                        "api_key_default": "EMPTY",
                    }
                )
            )

            # Prepare both a dynamic run and a legacy worker run with worker_python bound!
            spec_dyn = ws / "experiments" / "dyn_ms.yaml"
            spec_dyn.write_text(
                yaml.safe_dump(
                    {
                        "name": "dyn_ms",
                        "benchmark": "ms",
                        "taskset": "tiny",
                        "protocol": "p1",
                        "model": "m1",
                        "execution": {"scheduler": "dynamic_worklist", "concurrency": 1, "repeats": 1, "gpus": [0]},
                    }
                )
            )
            dyn_dir = prepare_experiment(resolve_experiment(spec_dyn, offline=True, root=ws), output_dir=ws / "work_dirs" / "ms" / "dyn")
            dyn_man = json.loads((dyn_dir / "manifest.json").read_text())
            self.assertTrue(is_overlay_python(dyn_man["benchmark"]["worker_python"]))
            self.assertEqual(overlay_dir_for_python(dyn_man["benchmark"]["worker_python"]), ov_v1_dir.resolve())
            # Execute grandchild worker_python under PYTHONPATH="" and confirm it imports pi_rua V1!
            w_tag = subprocess.check_output(
                [dyn_man["benchmark"]["worker_python"], "-c", "import pi_rua; print(pi_rua.BUILD_TAG)"],
                cwd="/",
                env=clean_env(),
                text=True,
            ).strip()
            self.assertEqual(w_tag, "v1")

            spec_leg = ws / "experiments" / "leg_ms.yaml"
            spec_leg.write_text(
                yaml.safe_dump(
                    {
                        "name": "leg_ms",
                        "benchmark": "ms",
                        "taskset": "tiny",
                        "protocol": "p1",
                        "model": "m1",
                        "execution": {"scheduler": "legacy_static", "concurrency": 1, "repeats": 1, "gpus": [0]},
                    }
                )
            )
            leg_dir = prepare_experiment(resolve_experiment(spec_leg, offline=True, root=ws), output_dir=ws / "work_dirs" / "ms" / "leg")
            wdir = next(leg_dir.glob("worker_*"))

            # Publish V2 so LATEST points to V2
            wheels_v2 = _seed_fake_workspace(ws, tag="v2")
            publish_overlay_snapshot(ws, wheels=wheels_v2, overlay_root=ov_root, planner_base_python=base_planner)

            # Now delete V1's planner/ role binding while leaving V1's overlay_manifest.json intact
            _rmtree_readonly(ov_v1_dir / "planner")

            # ALL four entry points MUST fail closed rather than silently upgrading to V2 LATEST!
            with self.assertRaises(OverlayIntegrityError):
                _resolve_run_planner_python(dyn_dir, ws)
            with self.assertRaises(OverlayIntegrityError):
                _maybe_reexec_frozen_overlay(dyn_dir, ws, allow_reexec=False)
            with self.assertRaises(ManifestIntegrityError):
                AttemptStore(dyn_dir, lock_dir=lock_dir).acquire_owner(verify_frozen_assets=True)
            with self.assertRaises(OverlayError):
                run_prepared_worker(wdir, root=ws)

    def test_wheel_drift_rejected_residual_variants_caught_and_concurrent_publish_and_planner_alt(self) -> None:
        from exp_runner.overlay import OverlayError, inspect_base_venv_residuals

        with tempfile.TemporaryDirectory(prefix="ov_edge_") as tmp:
            t = Path(tmp)
            ws = t / "ws"
            ov_root = t / "overlays"
            base_a = _create_clean_base_venv(t / "base_a")
            base_b = _create_clean_base_venv(t / "base_b")

            # 1. Stale wheel content vs live src/ rejected by publish_overlay_snapshot()
            wheels_v1 = _seed_fake_workspace(ws, tag="v1")
            (ws / "src" / "pi_rua" / "lazy_mod.py").write_text('LAZY_TAG = "mutated_mid_build"\n')
            with self.assertRaises(OverlayIntegrityError):
                publish_overlay_snapshot(ws, wheels=wheels_v1, overlay_root=ov_root, planner_base_python=base_a)

            # 2. Residual checks catch hyphenated .egg-info (both pi-rua & legacy uni-robot-agent), .egg-link,
            #    editable .pth, robot_dashboard, and ignore unrelated .pth filenames
            dirty_py = _create_clean_base_venv(t / "dirty_variants")
            sp = inspect_base_venv(dirty_py).site_packages[0]
            (sp / "pi-rua.egg-info").mkdir()
            (sp / "uni-robot-agent.egg-info").mkdir()
            (sp / "robot-exp-runner.egg-link").write_text("/nonexistent\n")
            (sp / "robot_dashboard-0.2.0.dist-info").mkdir()
            (sp / "foo_model_adapter_ext.pth").write_text(str(t / "unrelated_dir") + "\n")
            (t / "unrelated_dir").mkdir()
            (t / "unrelated_dir" / "other_pkg.py").write_text("X = 1\n")
            editable_target = t / "custom_checkout"
            (editable_target / "model_adapter").mkdir(parents=True)
            (sp / "custom_dev.pth").write_text(str(editable_target) + "\n")

            res_planner = inspect_base_venv_residuals(inspect_base_venv(dirty_py), role="planner")
            self.assertIn("pi-rua.egg-info", res_planner)
            self.assertIn("uni-robot-agent.egg-info", res_planner)
            self.assertIn("robot-exp-runner.egg-link", res_planner)
            self.assertIn("robot_dashboard-0.2.0.dist-info", res_planner)
            self.assertIn("custom_dev.pth", res_planner)
            self.assertNotIn("foo_model_adapter_ext.pth", res_planner)

            # 3. Concurrent publish_overlay_snapshot() + concurrent distinct-base planner lazy bind
            wheels_ok = _seed_fake_workspace(ws, tag="v_ok")
            with ThreadPoolExecutor(max_workers=4) as pool:
                pubs = list(
                    pool.map(
                        lambda _: publish_overlay_snapshot(ws, wheels=wheels_ok, overlay_root=ov_root),
                        range(4),
                    )
                )
            self.assertEqual(len({p["overlay_id"] for p in pubs}), 4)

            ov_dir = Path(pubs[0]["overlay_dir"])
            with ThreadPoolExecutor(max_workers=4) as pool:
                f_a = [pool.submit(ensure_role_overlay, ov_dir, role="planner", base_python=base_a) for _ in range(2)]
                f_b = [pool.submit(ensure_role_overlay, ov_dir, role="planner", base_python=base_b) for _ in range(2)]
                py_a = {f.result() for f in f_a}
                py_b = {f.result() for f in f_b}
            self.assertEqual(len(py_a), 1)
            self.assertEqual(len(py_b), 1)
            self.assertNotEqual(py_a, py_b)

            # 4. Cross-overlay chaining is refused
            ov2_dir = Path(pubs[1]["overlay_dir"])
            with self.assertRaises(OverlayError):
                ensure_role_overlay(ov2_dir, role="planner", base_python=next(iter(py_a)), allow_base_residuals=True)

            # 5. Explicit missing overlay_dir raises OverlayIntegrityError instead of falling back to inplace
            with self.assertRaises(OverlayIntegrityError):
                verify_packages(ws, {"overlay_dir": str(t / "missing_ov"), "planner_python": str(base_a)}, {"name": "x"})

    def test_clean_overlays_respects_registered_paths_legacy_worker_lock_and_env_lock_dir(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ov_reg_") as tmp:
            t = Path(tmp)
            ws = t / "ws"
            ov_root = t / "overlays"
            env_lock_dir = t / "env_locks"
            env_lock_dir.mkdir()
            work_dirs = ws / "work_dirs"
            work_dirs.mkdir(parents=True)
            base_py = _create_clean_base_venv(t / "base_p")

            wheels = _seed_fake_workspace(ws, tag="v1")
            ov_ext = publish_overlay_snapshot(
                ws, wheels=wheels, overlay_root=ov_root, planner_base_python=base_py, overlay_id="build_20261122T010001Z_ext"
            )["overlay_id"]
            ov_leg = publish_overlay_snapshot(
                ws, wheels=wheels, overlay_root=ov_root, planner_base_python=base_py, overlay_id="build_20261122T010002Z_leg"
            )["overlay_id"]
            ov_latest = publish_overlay_snapshot(
                ws, wheels=wheels, overlay_root=ov_root, planner_base_python=base_py, overlay_id="build_20261122T010003Z_lat"
            )["overlay_id"]

            # External run outside work_dirs registered via work_dirs/registered_paths.json using ROBOT_EXP_LOCK_DIR
            ext_run = t / "custom_out" / "ext_run"
            ext_run.mkdir(parents=True)
            (ext_run / "experiment.json").write_text(
                json.dumps({"scheduler": "dynamic_worklist", "layout_version": 2, "run_id": "ext_run_id", "overlay_id": ov_ext})
            )
            (ext_run / "manifest.json").write_text(
                json.dumps({"scheduler": "dynamic_worklist", "layout_version": 2, "run_id": "ext_run_id", "runtime": {"overlay_id": ov_ext}})
            )
            (ext_run / "run_control.json").write_text(json.dumps({"control_state": "completed"}))
            (work_dirs / "registered_paths.json").write_text(json.dumps({"paths": [str(ext_run)]}))

            # Legacy run with active worker_00/.lock
            leg_run = work_dirs / "libero" / "leg_run"
            leg_w = leg_run / "worker_00"
            leg_w.mkdir(parents=True)
            (leg_run / "experiment.json").write_text(json.dumps({"overlay_id": ov_leg}))
            (leg_run / "exit_codes.json").write_text("[0]")
            (leg_w / "live_index.json").write_text(json.dumps({"state": "finished"}))

            lock_a = env_lock_dir / "ext_run_id.lock"
            lock_b = leg_w / ".lock"
            ready_f = t / "both_locked"
            rel_f = t / "both_release"
            holder = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import fcntl, os, pathlib, time\n"
                    f"fa = os.open({str(lock_a)!r}, os.O_CREAT | os.O_RDWR, 0o644)\n"
                    f"fb = os.open({str(lock_b)!r}, os.O_CREAT | os.O_RDWR, 0o644)\n"
                    "fcntl.flock(fa, fcntl.LOCK_EX); fcntl.flock(fb, fcntl.LOCK_EX)\n"
                    f"pathlib.Path({str(ready_f)!r}).write_text('ok')\n"
                    f"while not pathlib.Path({str(rel_f)!r}).exists():\n"
                    "    time.sleep(0.02)\n",
                ]
            )
            old_env = os.environ.get("ROBOT_EXP_LOCK_DIR")
            try:
                deadline = time.monotonic() + 5.0
                while not ready_f.is_file() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(ready_f.is_file())
                os.environ["ROBOT_EXP_LOCK_DIR"] = str(env_lock_dir)
                report = clean_overlays(ws, overlay_root=ov_root, keep=1, dry_run=False, work_dirs=work_dirs)
                self.assertEqual(report["deleted"], [])
                self.assertIn(ov_ext, report["protected"])
                self.assertIn(ov_leg, report["protected"])
                self.assertIn(ov_latest, report["protected"])
            finally:
                if old_env is None:
                    os.environ.pop("ROBOT_EXP_LOCK_DIR", None)
                else:
                    os.environ["ROBOT_EXP_LOCK_DIR"] = old_env
                rel_f.write_text("go")
                holder.wait(timeout=5.0)

    def test_rebuild_wheels_sh_bootstraps_clean_base_venv_without_warnings(self) -> None:
        ws = Path(__file__).resolve().parents[2]
        script = ws / "scripts" / "rebuild_wheels.sh"
        if not script.is_file():
            self.skipTest("Not running inside full workspace checkout")
        with tempfile.TemporaryDirectory(prefix="ov_rebuild_clean_") as tmp:
            t = Path(tmp)
            clean_base = _create_clean_base_venv(t / "clean_planner_base")
            ov_root = t / "overlays"
            env = clean_env()
            env["BUILD_PY"] = sys.executable
            res = subprocess.run(
                [
                    "bash",
                    str(script),
                    "--overlay-root",
                    str(ov_root),
                    "--planner-base-python",
                    str(clean_base),
                ],
                cwd=ws,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"rebuild_wheels.sh failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            self.assertNotIn("RuntimeWarning", res.stderr)
            self.assertFalse((ws / "dist").exists())
            latest = resolve_latest_overlay(ov_root)
            self.assertIsNotNone(latest)
            assert latest is not None
            # Workspace builds 3 wheels: pure pi_rua + native pi_rua_runtime + planner-only robot_exp_runner
            wheel_names = sorted(w.name for w in (latest / "wheels").glob("*.whl"))
            self.assertFalse(any(n.startswith("robot_dashboard-") for n in wheel_names), wheel_names)
            self.assertEqual(len(wheel_names), 3, wheel_names)
            pi_rua_whl = next(w for w in (latest / "wheels").glob("pi_rua-*.whl") if not w.name.startswith("pi_rua_runtime-"))
            runtime_whl = next(w for w in (latest / "wheels").glob("pi_rua_runtime-*.whl"))
            exp_runner_whl = next(w for w in (latest / "wheels").glob("robot_exp_runner-*.whl"))
            with zipfile.ZipFile(pi_rua_whl, "r") as zf:
                self.assertFalse(any(n.startswith("exp_runner/") for n in zf.namelist()))
            with zipfile.ZipFile(runtime_whl, "r") as zf:
                self.assertFalse(any(n.startswith("exp_runner/") for n in zf.namelist()))
            with zipfile.ZipFile(exp_runner_whl, "r") as zf:
                self.assertTrue(any(n.startswith("exp_runner/") for n in zf.namelist()))
            # Verify published overlay works under clean_env() on clean base venv (no third-party deps needed)
            out = subprocess.check_output(
                [
                    str(latest / "planner" / "bin" / "python"),
                    "-c",
                    "import importlib.metadata as m, importlib.util, pi_rua, sys; "
                    "spec = importlib.util.find_spec('exp_runner'); "
                    "assert spec is not None and spec.origin and spec.origin.startswith(sys.prefix), spec; "
                    "print(pi_rua.__version__, m.version('pi-rua'), sys.prefix)",
                ],
                cwd="/",
                env=clean_env(),
                text=True,
            ).strip()
            import tomllib
            expected_ver = tomllib.loads((ws / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
            self.assertIn(str(latest / "planner"), out)
            self.assertIn(expected_ver, out)

    def test_verify_packages_inplace_mode_also_decouples_dashboard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ov_inplace_") as tmp:
            t = Path(tmp)
            ws = t / "ws"
            wheels = _seed_fake_workspace(ws, tag="v_in")
            base_py = _create_clean_base_venv(t / "inplace_venv")
            # Install wheels directly into inplace_venv (without dashboard) to simulate legacy inplace mode
            uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
            subprocess.run(
                [uv_bin, "pip", "install", "--python", str(base_py), "--no-deps", *[str(w) for w in wheels if "runtime" not in w.name]],
                env={**clean_env(), "UV_LINK_MODE": "copy"},
                check=True,
                capture_output=True,
            )
            rt_cfg = {"planner_python": str(base_py), "use_overlays": False}
            bm_cfg = {"name": "libero", "verify_native_harness": False}
            ev = verify_packages(ws, rt_cfg, bm_cfg)
            self.assertEqual(ev["mode"], "inplace")
            # Modify tools/dashboard source -> inplace verify_packages() must STILL pass
            (ws / "tools" / "dashboard" / "dashboard" / "static" / "dashboard.js").write_text("console.log('changed');\n")
            ev2 = verify_packages(ws, rt_cfg, bm_cfg)
            self.assertEqual(ev2["mode"], "inplace")

    def test_thin_overlay_with_trajectory_store_and_docker_backend_dynamic_worklist(self) -> None:
        from exp_runner.config import resolve_experiment

        with tempfile.TemporaryDirectory(prefix="ov_traj_docker_") as tmp:
            t = Path(tmp)
            ws = t / "ws"
            ov_root = t / "overlays"
            lock_dir = t / "locks"
            scratch_root = t / "scratch"
            base_planner = _create_clean_base_venv(t / "base_planner")
            fake_traj_py = t / "fake_traj_python"
            fake_traj_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_traj_py.chmod(0o755)

            wheels_v1 = _seed_fake_workspace(ws, tag="v1")
            pub_v1 = publish_overlay_snapshot(
                ws, wheels=wheels_v1, overlay_root=ov_root, planner_base_python=base_planner
            )
            ov_v1_dir = Path(pub_v1["overlay_dir"])
            ov_v1_id = pub_v1["overlay_id"]

            for sub in ("benchmarks", "tasksets", "protocols", "models"):
                (ws / "configs" / sub).mkdir(parents=True)
            (ws / "experiments").mkdir(parents=True)
            (ws / "configs" / "runtime.local.yaml").write_text(
                yaml.safe_dump(
                    {
                        "planner_python": str(base_planner),
                        "traj_tools_python": str(t / "missing_traj_py"),
                        "default_scheduler": "dynamic_worklist",
                        "overlay_root": str(ov_root),
                        "cache_dir": str(t / "cache"),
                        "scratch_root": str(scratch_root),
                        "lock_dir": str(lock_dir),
                        "work_dirs": str(ws / "work_dirs"),
                    }
                )
            )
            (ws / "configs" / "benchmarks" / "calvin_docker.yaml").write_text(
                yaml.safe_dump(
                    {
                        "name": "calvin_docker",
                        "integration": "calvin",
                        "backend": "docker",
                        "docker_image": "robot-gpt/calvin:test",
                        "verify_native_harness": True,
                        "cameras": ["rgb_static", "rgb_gripper"],
                    }
                )
            )
            (ws / "configs" / "tasksets" / "tiny.yaml").write_text(
                yaml.safe_dump(
                    {
                        "name": "tiny",
                        "benchmark": "calvin_docker",
                        "mode": "seed_grid",
                        "seeds": [0],
                        "tasks": [{"id": "chain_0"}],
                    }
                )
            )
            (ws / "configs" / "protocols" / "p1.yaml").write_text(
                yaml.safe_dump(
                    {
                        "schema_version": 2,
                        "name": "p1",
                        "skills": {"enabled": False},
                        "sensors": {"cameras": ["rgb_static", "rgb_gripper"]},
                    }
                )
            )
            (ws / "configs" / "models" / "m1.yaml").write_text(
                yaml.safe_dump(
                    {
                        "name": "m1",
                        "model": "m1",
                        "provider_profile": "passthrough.responses",
                        "provider_url": "http://127.0.0.1:1/v1",
                        "api_key_env": "M1_KEY",
                        "api_key_default": "EMPTY",
                    }
                )
            )
            spec_path = ws / "experiments" / "docker_traj.yaml"
            spec_path.write_text(
                yaml.safe_dump(
                    {
                        "name": "docker_traj",
                        "benchmark": "calvin_docker",
                        "taskset": "tiny",
                        "protocol": "p1",
                        "model": "m1",
                        "execution": {"concurrency": 1, "repeats": 1, "gpus": [0]},
                        "trajectory_store": {
                            "enabled": True,
                            "outputs": ["raw", "atif"],
                            "required_outputs": ["raw"],
                        },
                    }
                )
            )

            # 1. Missing traj_tools_python fails BEFORE creating output_dir (zero orphan dir)
            out_fail = ws / "work_dirs" / "calvin_docker" / "should_not_exist"
            resolved_bad = resolve_experiment(spec_path, offline=True, root=ws)
            self.assertEqual(resolved_bad.scheduler, "dynamic_worklist")
            with self.assertRaises(FileNotFoundError):
                prepare_experiment(resolved_bad, output_dir=out_fail)
            self.assertFalse(out_fail.exists())

            # 2. Valid traj_tools_python freezes BOTH Thin Overlay & trajectory_store, skips host native bind for docker
            rt_doc = yaml.safe_load((ws / "configs" / "runtime.local.yaml").read_text())
            rt_doc["traj_tools_python"] = str(fake_traj_py)
            (ws / "configs" / "runtime.local.yaml").write_text(yaml.safe_dump(rt_doc))

            resolved_ok = resolve_experiment(spec_path, offline=True, root=ws)
            out_ok = ws / "work_dirs" / "calvin_docker" / "run_ok"
            run_dir = prepare_experiment(resolved_ok, output_dir=out_ok)

            manifest = json.loads((run_dir / "manifest.json").read_text())
            exp_doc = json.loads((run_dir / "experiment.json").read_text())
            self.assertEqual(manifest["runtime"]["overlay_id"], ov_v1_id)
            self.assertEqual(exp_doc["overlay_id"], ov_v1_id)
            self.assertTrue(manifest["trajectory_store"]["enabled"])
            self.assertTrue(exp_doc["trajectory_store"]["enabled"])
            self.assertEqual(manifest["benchmark"]["backend"], "docker")
            self.assertFalse((ov_v1_dir / "native").exists())

            # 3. build_episode_command writes docker LocalDeploySpec without runtime_python
            from pi_rua.core.spec import EpisodeRunSpec

            cmd = build_episode_command(
                root=ws,
                runtime_cfg=manifest["runtime"],
                benchmark_cfg=manifest["benchmark"],
                protocol_cfg=manifest["protocol"],
                model_cfg=manifest["model"],
                unit=manifest["units"][0],
                gpu=0,
                port=19500,
                output_runs_dir=t / "runs_docker" / "runs",
                harness_bundle_path=Path(manifest["harness_bundle_path"]),
            )
            ep_spec = EpisodeRunSpec.model_validate_json(Path(cmd[4]).read_text(encoding="utf-8"))
            self.assertIsNone(ep_spec.deploy.runtime_python)
            self.assertEqual(ep_spec.deploy.backend, "docker")
            self.assertEqual(ep_spec.deploy.docker_image, "robot-gpt/calvin:test")
            self.assertEqual(ep_spec.deploy.overlay_dir, str(ov_v1_dir.resolve()))

            # 4. AttemptStore resume verification succeeds even after live src/ drifts
            _seed_fake_workspace(ws, tag="v2_drifted")
            store = AttemptStore(run_dir, lock_dir=lock_dir)
            owner = store.acquire_owner(verify_frozen_assets=True)
            try:
                report = store.recover(owner, verify_frozen_assets=True)
                self.assertEqual(report.manifest["runtime"]["overlay_id"], ov_v1_id)
                self.assertTrue(report.manifest["trajectory_store"]["enabled"])
            finally:
                owner.release()

    def test_docker_orphan_container_discovery_cleanup_and_recovery_guard(self) -> None:
        import asyncio

        from exp_runner.run_store import ActiveOrphanProcessError, write_json_durable
        from exp_runner.slot_runner import (
            _discover_owned_service_from_deployment,
            _terminate_owned_process_group,
        )

        with tempfile.TemporaryDirectory(prefix="ov_docker_orphan_") as tmp:
            t = Path(tmp)
            scratch = t / "scratch"
            dep_dir = scratch / "runs" / "ep1"
            dep_dir.mkdir(parents=True)
            (dep_dir / "deployment.json").write_text(
                json.dumps(
                    {
                        "owned": True,
                        "closed": False,
                        "backend": "docker",
                        "container_name": "robot_gpt_orphan_test_1",
                        "state": "ready",
                    }
                ),
                encoding="utf-8",
            )

            # 1. Discovery latches Docker container_name from unclosed deployment.json
            slot_state: dict = {"service_pid": None, "service_container_name": None}
            self.assertTrue(_discover_owned_service_from_deployment(scratch, slot_state))
            self.assertEqual(slot_state["service_container_name"], "robot_gpt_orphan_test_1")

            # 2. _terminate_owned_process_group removes live container (forced=True, confirmed=True)
            removed_calls: list[str] = []

            def _rm_ok(name: str, **_kw: object) -> tuple[bool, bool]:
                removed_calls.append(name)
                return True, True

            res_ok = asyncio.run(
                _terminate_owned_process_group(
                    proc=None,
                    pgid=None,
                    service_container_name="robot_gpt_orphan_test_1",
                    escalate=True,
                    remove_docker_fn=_rm_ok,
                )
            )
            self.assertEqual(removed_calls, ["robot_gpt_orphan_test_1"])
            self.assertTrue(res_ok.confirmed)
            self.assertTrue(res_ok.forced)

            # 3. Failed container removal fails closed (confirmed=False) so port lease is NOT released prematurely
            res_bad = asyncio.run(
                _terminate_owned_process_group(
                    proc=None,
                    pgid=None,
                    service_container_name="robot_gpt_orphan_test_1",
                    escalate=True,
                    remove_docker_fn=lambda _name, **_kw: (False, True),
                )
            )
            self.assertFalse(res_bad.confirmed)
            self.assertIn("robot_gpt_orphan_test_1", res_bad.detail or "")

            # 4. AttemptStore.recover() detects live orphan Docker container via unclosed deployment.json AND status.json
            run_dir = t / "run_docker_rec"
            lock_dir = t / "locks"
            store, manifest, _ = AttemptStore.prepare_dynamic_run(
                run_dir=run_dir,
                exp_name="docker_rec",
                description="test",
                tags=[],
                runtime_cfg={"planner_python": sys.executable, "scratch_root": str(t / "sc_root"), "lock_dir": str(lock_dir)},
                benchmark_cfg={"name": "calvin", "integration": "calvin", "backend": "docker"},
                taskset_cfg={"name": "tiny", "mode": "seed_grid"},
                protocol_cfg={"name": "p1"},
                model_cfg={"model": "m1", "api_key_env": "K", "api_key_default": "EMPTY"},
                units=[{"unit_key": "u0", "id": "u0", "suite": "s", "seed": 0}],
                repeats=1,
                gpus=[0],
                base_port=19500,
                requested_concurrency=1,
                worklist_config=WorklistConfig(concurrency=1),
                evidence={},
                allow_unadapted_harness=True,
                lock_dir=lock_dir,
            )
            job_id = manifest["jobs"][0]["id"]
            att_dir = run_dir / "episodes" / job_id / "attempt_001"
            att_dir.mkdir(parents=True)
            write_json_durable(
                att_dir / "status.json",
                {
                    "schema_version": 2,
                    "run_id": manifest["run_id"],
                    "job_id": job_id,
                    "attempt_id": "attempt_001",
                    "attempt_number": 1,
                    "run_generation": 1,
                    "slot_id": "slot_00",
                    "gpu": 0,
                    "state": "running",
                    "scratch": str(scratch),
                    "required_archive_outputs": ["raw"],
                },
            )
            owner = store.acquire_owner(verify_frozen_assets=False)
            try:
                from exp_runner.run_store import SystemLivenessProbe

                probe = SystemLivenessProbe(docker_running_fn=lambda _: True)
                with self.assertRaises(ActiveOrphanProcessError) as ctx:
                    store.recover(owner, verify_frozen_assets=False, liveness_probe=probe)
                self.assertIn("robot_gpt_orphan_test_1", str(ctx.exception))
            finally:
                owner.release()


if __name__ == "__main__":
    unittest.main()
