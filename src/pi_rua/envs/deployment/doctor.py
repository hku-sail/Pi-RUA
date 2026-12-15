"""6-step pure-local environment health check reusing Deployment & EnvironmentClient (zero LLM calls)."""

from __future__ import annotations

import io
import logging
import math
import os
import shutil
import socket
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, Protocol

import numpy as np
from PIL import Image

from pi_rua.core.contracts import (
    ArmCommand,
    CaptureRequest,
    FinishRequest,
    JointCommand,
    JointTarget,
    Pose,
    PoseCommand,
    StepRequest,
)
from pi_rua.embodied.perception.calibration import validate_pinhole_calibration
from pi_rua.envs.services.environment.client import EnvironmentClient
from pi_rua.runtime.artifacts.run import write_json_atomic

from .config import adapter_for, validate_deployment
from .manager import Deployment
from .process import gpu_environment, require_free_port
from .registry import EnvRecipeSpec, resolve_env_spec
from .runtime import cache_root, check_python, read_runtime
from .setup import file_hash

logger = logging.getLogger(__name__)


@dataclass
class DoctorStepResult:
    name: str
    status: str  # "passed" | "failed" | "skipped"
    elapsed_s: float
    detail: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "status": self.status,
            "elapsed_s": round(self.elapsed_s, 4),
            "detail": self.detail,
        }
        if self.error is not None:
            out["error"] = self.error
        return out


@dataclass(frozen=True)
class DoctorOptions:
    cache_dir: Path | None = None
    image_size: int | tuple[int, int] | None = None
    expected_camera_sizes: dict[str, tuple[int, int]] | None = None
    keep_artifacts: bool = False
    runtime_python: Path | None = None
    native_root: Path | None = None
    overlay_binder: Callable[[Path, str], Path] | None = None
    task: str | None = None
    task_dir: Path | None = None
    cameras: list[str] | None = None
    startup_timeout_s: float = 180.0
    shutdown_timeout_s: float = 30.0
    report_path: Path | None = None
    deployment_factory: Callable[..., Deployment] | None = None
    docker_image: str | None = None
    docker_bin: str | None = None
    overlay_dir: Path | None = None
    assets_dir: Path | None = None


@dataclass
class DoctorContext:
    spec: EnvRecipeSpec
    backend: Literal["local_venv", "docker"]
    artifacts_dir: Path
    gpu: int
    options: DoctorOptions
    adapter: Any = None
    runtime: Any = None
    launch_python: Path | None = None
    launch_worker_python: Path | None = None
    deployment: Deployment | None = None
    deploy_url: str | None = None
    deploy_pid: int | None = None

    def effective_report_path(self) -> Path:
        opts = self.options
        if opts.report_path is not None:
            return opts.report_path.expanduser().resolve()
        if opts.keep_artifacts:
            return self.artifacts_dir / "doctor_report.json"
        rt_root = getattr(self.runtime, "root", None)
        if rt_root not in (None, self.artifacts_dir):
            root_path = Path(rt_root)
            if root_path.is_dir():
                return root_path / "doctor_report.json"
        croot = cache_root(opts.cache_dir)
        return croot / "doctor_reports" / f"{self.spec.alias}_doctor_report.json"


class DoctorStage(Protocol):
    name: str
    stop_on_failure: bool

    def run(self, ctx: DoctorContext) -> dict[str, Any]: ...


def _check_expected_image_size(
    actual_hw: tuple[int, int],
    expected_size: int | tuple[int, int] | None,
    *,
    camera_name: str,
) -> None:
    if expected_size is None:
        return
    if isinstance(expected_size, bool):
        raise ValueError(f"Camera {camera_name!r}: expected_size cannot be bool")
    exp_h, exp_w = (expected_size, expected_size) if isinstance(expected_size, int) else expected_size
    if actual_hw != (int(exp_h), int(exp_w)):
        raise ValueError(
            f"Camera {camera_name!r}: image size mismatch: expected ({exp_h}, {exp_w}), got {actual_hw}"
        )


def validate_capture_frame_and_calibration(
    rgb: np.ndarray,
    *,
    camera_name: str = "camera",
    expected_size: int | tuple[int, int] | None = None,
    intrinsic_K: Any = None,
    extrinsics_T: Any = None,
    has_calibration: bool = True,
    require_extrinsics: bool = False,
    calibration_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate RGB frame dimensions, non-degeneracy, invertible K, and valid right-handed SE(3) extrinsics."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Camera {camera_name!r}: expected RGB (H, W, 3), got shape {arr.shape}")
    if arr.dtype != np.uint8:
        raise ValueError(f"Camera {camera_name!r}: expected uint8 RGB, got dtype {arr.dtype}")

    h, w = int(arr.shape[0]), int(arr.shape[1])
    _check_expected_image_size((h, w), expected_size, camera_name=camera_name)

    min_v = int(arr.min())
    max_v = int(arr.max())
    std_v = float(arr.astype(np.float32).std())
    if max_v == 0:
        raise ValueError(f"Camera {camera_name!r}: rendered frame is all-black (max=0)")
    if min_v == 255:
        raise ValueError(f"Camera {camera_name!r}: rendered frame is all-white (min=255)")
    if not math.isfinite(std_v) or std_v < 1e-3:
        raise ValueError(f"Camera {camera_name!r}: rendered frame is constant/degenerate (std={std_v:.6g})")

    metrics: dict[str, Any] = {
        "camera": camera_name,
        "shape": [h, w, 3],
        "min": min_v,
        "max": max_v,
        "std": round(std_v, 4),
        "has_calibration": bool(has_calibration),
    }

    if has_calibration:
        if intrinsic_K is None:
            raise ValueError(f"Camera {camera_name!r}: has_calibration=True but intrinsic_K is missing")
        _, _, cal = validate_pinhole_calibration(
            intrinsic_K,
            extrinsics_T,
            camera_name=camera_name,
            require_extrinsics=require_extrinsics,
            image_shape_hw=(h, w),
            calibration_metadata=calibration_metadata,
        )
        metrics["det_K"] = round(cal.det_K, 4)
        if cal.det_R is not None:
            metrics["det_R"] = round(cal.det_R, 6)
        if cal.ortho_err is not None:
            metrics["ortho_err"] = round(cal.ortho_err, 6)
    else:
        intrinsics_only = (
            isinstance(calibration_metadata, Mapping)
            and calibration_metadata.get("status") == "intrinsics_only"
        )
        if extrinsics_T is not None or (intrinsic_K is not None and not intrinsics_only):
            raise ValueError(
                f"Camera {camera_name!r}: has_calibration=False but leaked calibration matrices"
            )

    return metrics


def _allocate_ephemeral_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _probe_gpu_and_rendering(gpu: int, runtime_env: dict[str, str]) -> dict[str, Any]:
    # Reuse gpu_environment() so negative indices and CUDA_VISIBLE_DEVICES bounds match runtime semantics.
    gpu_env = gpu_environment(gpu)
    detail: dict[str, Any] = {
        "requested_gpu": gpu,
        "selected_cuda_device": gpu_env["CUDA_VISIBLE_DEVICES"],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "mujoco_gl": runtime_env.get("MUJOCO_GL") or os.environ.get("MUJOCO_GL"),
        "pyopengl_platform": runtime_env.get("PYOPENGL_PLATFORM") or os.environ.get("PYOPENGL_PLATFORM"),
        "vk_icd_filenames": runtime_env.get("VK_ICD_FILENAMES") or os.environ.get("VK_ICD_FILENAMES"),
    }
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        res = subprocess.run(
            [nvidia_smi, "--query-gpu=index,name,memory.free", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0:
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            detail["nvidia_smi_gpus"] = lines
            if detail["cuda_visible_devices"] is None and gpu >= len(lines):
                raise RuntimeError(f"Requested GPU {gpu} is out of range (visible nvidia-smi GPUs: {len(lines)})")
        else:
            detail["nvidia_smi_error"] = res.stderr.strip() or f"exit {res.returncode}"
    else:
        detail["nvidia_smi_gpus"] = []

    vk_icd = detail["vk_icd_filenames"]
    if vk_icd:
        missing_icds = [p for p in str(vk_icd).split(os.pathsep) if p and not Path(p).is_file()]
        if missing_icds:
            raise FileNotFoundError(f"Configured VK_ICD_FILENAMES entry missing: {', '.join(missing_icds)}")

    egl_vendor_dirs = [Path("/usr/share/glvnd/egl_vendor.d"), Path("/etc/glvnd/egl_vendor.d")]
    egl_files = [str(p) for d in egl_vendor_dirs if d.is_dir() for p in sorted(d.glob("*.json"))]
    detail["egl_vendor_files"] = egl_files
    return detail


def _check_assets(spec: EnvRecipeSpec, runtime: Any, adapter: Any) -> dict[str, Any]:
    verify_assets = getattr(adapter, "verify_assets", None)
    if callable(verify_assets):
        verified = verify_assets(runtime)
        if isinstance(verified, Mapping):
            return {str(k): v for k, v in verified.items()}
        return {"result": verified}
    detail: dict[str, Any] = {"recipe_name": spec.recipe_name, "checks": []}
    settings = spec.recipe.settings
    for asset in settings.get("assets") or ():
        name = asset.get("name", "asset")
        digest = asset.get("sha256")
        step_marker = runtime.root / "steps" / f"asset-{name}.json"
        dl_zip = runtime.root / "downloads" / f"{digest}.zip" if digest else None
        marker_ok = step_marker.is_file()
        dl_ok = bool(dl_zip and dl_zip.is_file())
        if dl_ok and digest and dl_zip is not None and file_hash(dl_zip) != digest:
            raise ValueError(f"Downloaded asset {name!r} SHA256 mismatch at {dl_zip}")
        if not marker_ok and not dl_ok:
            raise FileNotFoundError(
                f"Required asset {name!r} for {spec.recipe_name} is missing under {runtime.root}; "
                f"run './exp env install {spec.alias} --force'"
            )
        detail["checks"].append(
            {
                "asset": name,
                "step_marker_exists": marker_ok,
                "download_exists": dl_ok,
            }
        )
    return detail


def _build_safe_smoke_step(info: Any, snapshot: dict[str, Any]) -> StepRequest:
    """Construct a safe minimal StepRequest (0.1mm delta pose or hold joints) from current state."""
    state = snapshot.get("state") or {}
    arms_state = state.get("arms") or {}
    state_ver = int(state.get("state_version", snapshot.get("state_version", 0)))

    if info.environment.action_binding == "discrete_navigation":
        from pi_rua.core.contracts import NativeCommand

        return StepRequest(command=NativeCommand(values=[2.0]), expected_state_version=state_ver)

    use_pose = True
    pose_solver = "native"
    for arm_desc in info.environment.arms:
        if arm_desc.control is not None:
            if "pose" not in arm_desc.control.commands:
                use_pose = False
                break
            if arm_desc.control.pose_solver == "dls":
                pose_solver = "dls"

    if use_pose:
        arm_cmds: dict[str, ArmCommand | JointTarget] = {}
        for arm_desc in info.environment.arms:
            st = arms_state.get(arm_desc.name)
            if not isinstance(st, dict):
                raise ValueError(f"Snapshot state missing arm {arm_desc.name!r}")
            cp = st["control_pose"]
            pos = cp["position"]
            quat = cp["quaternion"]
            if (
                arm_desc.control is not None
                and arm_desc.control.rotation == "fixed"
                and arm_desc.control.rotation_reference == "target"
            ):
                target_q = (st.get("metadata") or {}).get("target_quaternion")
                if isinstance(target_q, (list, tuple)) and len(target_q) == 4:
                    quat = target_q
            grip = min(1.0, max(0.0, float(st.get("gripper_command", st.get("gripper", 0.0)))))
            arm_cmds[arm_desc.name] = ArmCommand(
                pose=Pose(
                    position=(float(pos[0]) + 1e-4, float(pos[1]), float(pos[2])),
                    quaternion=(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
                ),
                gripper=grip,
            )
        return StepRequest(command=PoseCommand(arms=arm_cmds, solver=pose_solver), expected_state_version=state_ver)

    joint_cmds: dict[str, JointTarget] = {}
    for arm_desc in info.environment.arms:
        st = arms_state.get(arm_desc.name)
        if not isinstance(st, dict) or not st.get("joints"):
            raise ValueError(f"Snapshot state missing joints for arm {arm_desc.name!r}")
        grip = min(1.0, max(0.0, float(st.get("gripper_command", st.get("gripper", 0.0)))))
        joint_cmds[arm_desc.name] = JointTarget(joints=[float(j) for j in st["joints"]], gripper=grip)
    return StepRequest(command=JointCommand(arms=joint_cmds), expected_state_version=state_ver)


def _pid_still_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


class InterpreterAndImportsStage:
    """Stage 1: Resolve runtime interpreter & verify declared imports (or Docker CLI + image)."""

    name = "interpreter_and_imports"
    stop_on_failure = True

    def _base_args(self, ctx: DoctorContext) -> SimpleNamespace:
        opts = ctx.options
        return SimpleNamespace(
            command="setup",
            service="env",
            integration=ctx.spec.integration,
            runtime_profile=ctx.spec.runtime_profile,
            cache_dir=opts.cache_dir,
            runtime_python=opts.runtime_python,
            runtime_env=[],
            deploy_gpu=ctx.gpu,
            startup_timeout_s=opts.startup_timeout_s,
            shutdown_timeout_s=opts.shutdown_timeout_s,
            backend=ctx.backend,
            docker_image=opts.docker_image,
        )

    def _run_docker(self, ctx: DoctorContext, base_args: SimpleNamespace) -> dict[str, Any]:
        from .launchers import resolve_docker_binary, resolve_docker_image

        opts = ctx.options
        dbin = resolve_docker_binary(opts.docker_bin)
        image = resolve_docker_image(base_args, ctx.spec.recipe)
        insp = subprocess.run(
            [dbin, "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if insp.returncode != 0:
            raise RuntimeError(
                f"Docker image {image!r} is unavailable ({insp.stderr.strip() or f'exit {insp.returncode}'}); "
                f"build via './exp env install {ctx.spec.alias} --backend docker'"
            )
        data: dict[str, Any] = {"profile": ctx.spec.runtime_profile, "base_venv_only": True}
        if opts.native_root is not None:
            data["native_root"] = str(opts.native_root.expanduser().resolve())
        if opts.assets_dir is not None:
            data["assets_dir"] = str(opts.assets_dir.expanduser().resolve())
        ctx.runtime = SimpleNamespace(
            name=ctx.spec.recipe_name,
            python="/opt/env/bin/python",
            recipe_digest=ctx.spec.recipe.digest,
            root=ctx.artifacts_dir,
            data=data,
            environment={},
        )
        return {
            "alias": ctx.spec.alias,
            "recipe_name": ctx.spec.recipe_name,
            "backend": "docker",
            "docker_bin": dbin,
            "docker_image": image,
            "overlay_dir": str(opts.overlay_dir.expanduser().resolve()) if opts.overlay_dir is not None else None,
        }

    def _resolve_explicit_python(self, ctx: DoctorContext, base_args: SimpleNamespace) -> None:
        opts = ctx.options
        if opts.runtime_python is None:
            raise RuntimeError("Explicit runtime_python is missing")
        py_path = opts.runtime_python.expanduser().absolute()
        if not py_path.is_file():
            raise FileNotFoundError(f"--runtime-python not found: {py_path}")
        ext_data: dict[str, Any] = {"profile": ctx.spec.runtime_profile, "base_venv_only": False}
        ext_env: dict[str, str] = {}
        ext_root = ctx.artifacts_dir
        prepared = None
        try:
            prepared = read_runtime(base_args, ctx.spec.recipe)
            ext_data = {**dict(prepared.data), "base_venv_only": False}
            ext_env = dict(prepared.environment or {})
            ext_root = prepared.root
        except ValueError:
            pass
        if opts.native_root is not None:
            ext_data["native_root"] = str(opts.native_root.expanduser().resolve())
        if opts.assets_dir is not None:
            ext_data["assets_dir"] = str(opts.assets_dir.expanduser().resolve())
        ctx.runtime = SimpleNamespace(
            name=ctx.spec.recipe_name,
            python=str(py_path),
            recipe_digest=ctx.spec.recipe.digest,
            root=ext_root,
            data=ext_data,
            environment=ext_env,
        )
        ctx.launch_python = py_path
        ctx.launch_worker_python = self._resolve_explicit_worker_python(ctx, prepared, ext_data, py_path)

    def _resolve_explicit_worker_python(
        self,
        ctx: DoctorContext,
        prepared: Any,
        ext_data: Mapping[str, Any],
        launch_python: Path,
    ) -> Path | None:
        raw_wp = ext_data.get("worker_python")
        if raw_wp:
            if prepared is not None and os.path.abspath(str(raw_wp)) == os.path.abspath(str(prepared.python)):
                return launch_python
            if (
                prepared is not None
                and bool(prepared.data.get("base_venv_only", False))
                and ctx.options.overlay_binder is not None
            ):
                return ctx.options.overlay_binder(Path(raw_wp), f"{ctx.spec.alias}_worker")
            return Path(raw_wp)
        if ctx.spec.integration == "robouse" and ctx.spec.runtime_profile not in (None, "mujoco"):
            return launch_python
        return None

    def _resolve_prepared_runtime(self, ctx: DoctorContext, base_args: SimpleNamespace) -> None:
        resolved = read_runtime(base_args, ctx.spec.recipe)
        ctx.runtime = resolved
        base_only = bool(resolved.data.get("base_venv_only", False))
        py_path = Path(resolved.python)
        raw_wp = resolved.data.get("worker_python")
        if not base_only:
            ctx.launch_python = py_path
            ctx.launch_worker_python = Path(raw_wp) if raw_wp else None
            return
        binder = ctx.options.overlay_binder
        if binder is None:
            raise RuntimeError(
                f"Runtime {ctx.spec.alias!r} is a clean base venv without workspace packages and no Thin Overlay is available. "
                "Run './exp rebuild' first or pass --runtime-python."
            )
        ctx.launch_python = binder(py_path, ctx.spec.alias)
        if raw_wp:
            wp_path = Path(raw_wp)
            ctx.launch_worker_python = (
                ctx.launch_python
                if os.path.abspath(str(wp_path)) == os.path.abspath(str(py_path))
                else binder(wp_path, f"{ctx.spec.alias}_worker")
            )

    def run(self, ctx: DoctorContext) -> dict[str, Any]:
        base_args = self._base_args(ctx)
        ctx.adapter = adapter_for(base_args)
        if ctx.backend == "docker":
            return self._run_docker(ctx, base_args)
        if ctx.options.runtime_python is not None:
            self._resolve_explicit_python(ctx, base_args)
        else:
            self._resolve_prepared_runtime(ctx, base_args)
        imports = list(ctx.spec.recipe.settings.get("imports", []))
        py_info = check_python(
            ctx.launch_python,
            imports,
            environment=ctx.runtime.environment,
            require_harness=True,
        )
        return {
            "alias": ctx.spec.alias,
            "recipe_name": ctx.spec.recipe_name,
            "python": str(ctx.launch_python),
            "worker_python": str(ctx.launch_worker_python) if ctx.launch_worker_python is not None else None,
            "python_version": py_info.get("python"),
            "package_version": py_info.get("package_version"),
            "base_venv_only": bool(ctx.runtime.data.get("base_venv_only", False)),
            "imports": imports,
        }


class GpuAndRenderingStage:
    """Stage 2: GPU / EGL / Vulkan rendering probe."""

    name = "gpu_and_rendering"
    stop_on_failure = True

    def run(self, ctx: DoctorContext) -> dict[str, Any]:
        env = dict(getattr(ctx.runtime, "environment", {}) or {})
        return _probe_gpu_and_rendering(ctx.gpu, env)


class AssetsIntegrityStage:
    """Stage 3: Verify required environment assets on host or Docker mounts."""

    name = "assets_integrity"
    stop_on_failure = True

    def run(self, ctx: DoctorContext) -> dict[str, Any]:
        opts = ctx.options
        if ctx.backend == "docker":
            if opts.assets_dir is None and opts.native_root is None:
                return {"recipe_name": ctx.spec.recipe_name, "backend": "docker", "assets_source": "container_image"}
            checked: dict[str, Any] = {"recipe_name": ctx.spec.recipe_name, "backend": "docker"}
            if opts.assets_dir is not None:
                ad = opts.assets_dir.expanduser().resolve()
                if not ad.is_dir() or not any(ad.iterdir()):
                    raise FileNotFoundError(f"Host --assets-dir for Docker mount is missing or empty: {ad}")
                checked["assets_dir"] = str(ad)
            if opts.native_root is not None:
                nr = opts.native_root.expanduser().resolve()
                if not nr.is_dir():
                    raise FileNotFoundError(f"Host --native-root for Docker mount does not exist: {nr}")
                checked["native_root"] = str(nr)
            return checked
        return _check_assets(ctx.spec, ctx.runtime, ctx.adapter)


class ServiceLaunchStage:
    """Stage 4: Launch the environment service via the unified Deployment lifecycle."""

    name = "service_launch"
    stop_on_failure = True

    def _resolve_smoke_task(self, ctx: DoctorContext) -> tuple[str | None, Path | None, dict[str, Any]]:
        opts = ctx.options
        smoke_task = opts.task
        smoke_task_dir = opts.task_dir.expanduser().resolve() if opts.task_dir is not None else None
        extra_args: dict[str, Any] = {}
        doctor_task_fn = getattr(ctx.adapter, "doctor_task", None)
        if callable(doctor_task_fn):
            dt = doctor_task_fn(ctx.runtime)
            if isinstance(dt, dict):
                if smoke_task is None:
                    smoke_task = dt.get("task")
                if smoke_task_dir is None and dt.get("task_dir"):
                    smoke_task_dir = Path(dt["task_dir"])
                extra_args = {k: v for k, v in dt.items() if k not in {"task", "task_dir"}}
            elif isinstance(dt, str) and smoke_task is None:
                smoke_task = dt
        elif smoke_task is None and smoke_task_dir is None:
            tasks = ctx.runtime.data.get("tasks")
            if isinstance(tasks, dict) and tasks:
                smoke_task = sorted(tasks)[0]
        return smoke_task, smoke_task_dir, extra_args

    def _build_deploy_args(
        self,
        ctx: DoctorContext,
        *,
        smoke_task: str | None,
        smoke_task_dir: Path | None,
        extra_args: Mapping[str, Any],
        port: int,
    ) -> SimpleNamespace:
        opts = ctx.options
        rt_data = ctx.runtime.data
        is_int_size = isinstance(opts.image_size, int) and not isinstance(opts.image_size, bool)
        deploy_kwargs: dict[str, Any] = {
            "seed": 0,
            "depth": False,
            "camera_calibration": None,
            "camera_extrinsics": None,
            "layout": None,
            "layout_sha256": None,
            "cameras": None,
            "native_root": None,
            "assets_dir": None,
            "image_size": None,
            **extra_args,
            "command": "deploy",
            "service": "env",
            "integration": ctx.spec.integration,
            "runtime_profile": ctx.spec.runtime_profile,
            "cache_dir": opts.cache_dir,
            "runtime_python": ctx.launch_python,
            "worker_python": ctx.launch_worker_python,
            "runtime_env": [f"{k}={v}" for k, v in (ctx.runtime.environment or {}).items()],
            "task": smoke_task,
            "task_dir": smoke_task_dir,
            "host": "127.0.0.1",
            "port": port,
            "deploy_gpu": ctx.gpu,
            "startup_timeout_s": opts.startup_timeout_s,
            "shutdown_timeout_s": opts.shutdown_timeout_s,
            "backend": ctx.backend,
            "docker_image": opts.docker_image,
            "docker_bin": opts.docker_bin,
            "overlay_dir": opts.overlay_dir.expanduser().resolve() if opts.overlay_dir is not None else None,
            "strict_image_size_check": is_int_size,
            "_harness_bundle_dict": (
                {"resolved": {"sensors": {"image_size": opts.image_size, "strict_image_size_check": True}}}
                if is_int_size
                else None
            ),
        }
        if rt_data.get("native_root"):
            deploy_kwargs["native_root"] = Path(rt_data["native_root"])
        if rt_data.get("assets_dir"):
            deploy_kwargs["assets_dir"] = Path(rt_data["assets_dir"])
        if opts.image_size is not None:
            deploy_kwargs["image_size"] = opts.image_size if is_int_size else None
        if opts.cameras is not None:
            deploy_kwargs["cameras"] = opts.cameras
        return SimpleNamespace(**deploy_kwargs)

    def run(self, ctx: DoctorContext) -> dict[str, Any]:
        smoke_task, smoke_task_dir, extra_args = self._resolve_smoke_task(ctx)
        port = _allocate_ephemeral_port("127.0.0.1")
        deploy_args = self._build_deploy_args(
            ctx,
            smoke_task=smoke_task,
            smoke_task_dir=smoke_task_dir,
            extra_args=extra_args,
            port=port,
        )
        validate_deployment(deploy_args)
        run_id = f"doctor_{ctx.spec.alias}_{int(time.time())}"
        factory = ctx.options.deployment_factory or Deployment
        deployment = factory(deploy_args, ctx.adapter, ctx.artifacts_dir / "deployment", run_id)
        ctx.deployment = deployment
        deployment.start()
        ctx.deploy_url = deployment.url
        raw_pid = deployment.record.get("pid")
        ctx.deploy_pid = raw_pid if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else None
        return {
            "url": ctx.deploy_url,
            "pid": ctx.deploy_pid,
            "container_name": deployment.record.get("container_name"),
            "backend": ctx.backend,
            "task": smoke_task,
            "info_integration": (deployment.info or {}).get("integration"),
        }


class EpisodeContractSmokeStage:
    """Stage 5: Exercise /info -> /captures -> /steps -> /finish over EnvironmentClient."""

    name = "episode_contract_smoke"
    stop_on_failure = False

    def _validate_cameras(
        self,
        ctx: DoctorContext,
        client: EnvironmentClient,
        info: Any,
        cap: dict[str, Any],
    ) -> dict[str, Any]:
        cam_descs = {c.name: c for c in info.environment.cameras}
        cap_cams = cap.get("cameras") or {}
        if not cap_cams:
            raise ValueError("/captures returned zero cameras")
        opts = ctx.options
        cam_checks: dict[str, Any] = {}
        for cam_name, cam_entry in cap_cams.items():
            rgb_ref = cam_entry.get("rgb") or {}
            art_id = rgb_ref.get("artifact_id")
            if not art_id:
                raise ValueError(f"Camera {cam_name!r}: missing rgb artifact_id in capture response")
            raw_img = client.artifact_bytes(art_id)
            rgb_arr = np.asarray(Image.open(io.BytesIO(raw_img)).convert("RGB"), dtype=np.uint8)
            desc = cam_descs.get(cam_name)
            has_cal = bool(desc.has_calibration) if desc is not None else (cam_entry.get("intrinsic_K") is not None)
            exp_sz: int | tuple[int, int] | None = (
                opts.expected_camera_sizes[cam_name]
                if opts.expected_camera_sizes and cam_name in opts.expected_camera_sizes
                else opts.image_size
            )
            cal_meta = cam_entry.get("calibration")
            cam_checks[cam_name] = validate_capture_frame_and_calibration(
                rgb_arr,
                camera_name=cam_name,
                expected_size=exp_sz,
                intrinsic_K=cam_entry.get("intrinsic_K"),
                extrinsics_T=cam_entry.get("T_world_from_optical"),
                has_calibration=has_cal,
                require_extrinsics=has_cal,
                calibration_metadata=cal_meta if isinstance(cal_meta, Mapping) else None,
            )
        return cam_checks

    @staticmethod
    def _extract_finish_status(finish_reply: Any) -> Any:
        if not isinstance(finish_reply, dict):
            return None
        outcome_obj = finish_reply.get("outcome")
        if isinstance(outcome_obj, dict):
            return outcome_obj.get("status")
        return finish_reply.get("status")

    def run(self, ctx: DoctorContext) -> dict[str, Any]:
        if ctx.deploy_url is None:
            raise RuntimeError("Service launch did not produce a deploy URL")
        client = EnvironmentClient(ctx.deploy_url, timeout_s=min(120.0, ctx.options.startup_timeout_s))
        try:
            info = client.connect()
            cap = client.capture(CaptureRequest(cameras=ctx.options.cameras, high_resolution=True))
            cam_checks = self._validate_cameras(ctx, client, info, cap)
            reply = client.step(_build_safe_smoke_step(info, cap))
            before_v = int(reply.state_before.state_version)
            after_v = int(reply.state_after.state_version)
            if after_v <= before_v:
                raise ValueError(
                    f"POST /steps did not increment state_version (before={before_v}, after={after_v})"
                )
            if reply.artifact_error:
                raise RuntimeError(f"POST /steps failed to publish its artifacts: {reply.artifact_error}")
            finish_reply = client.finish(FinishRequest(reason="doctor_smoke_passed", status="success"))
            outcome = client.outcome()
            return {
                "episode_id": info.episode_id,
                "integration": info.integration,
                "capabilities": list(info.capabilities),
                "cameras_checked": cam_checks,
                "state_version_before": before_v,
                "state_version_after": after_v,
                "finish_status": self._extract_finish_status(finish_reply),
                "outcome_keys": sorted(outcome.keys()) if isinstance(outcome, dict) else [],
            }
        finally:
            client.close()


class CleanupAndPortReleaseStage:
    """Stage 6: Verify clean process/container shutdown and port release."""

    name = "cleanup_and_port_release"
    stop_on_failure = False

    def _verify_container_removed(self, ctx: DoctorContext, container_name: Any) -> bool | None:
        if ctx.backend != "docker" or not container_name:
            return None
        from .launchers import resolve_docker_binary

        dbin = resolve_docker_binary(ctx.options.docker_bin)
        insp = subprocess.run(
            [dbin, "inspect", str(container_name)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if insp.returncode == 0:
            raise RuntimeError(f"Docker container {container_name!r} still exists after deployment.close()")
        return True

    @staticmethod
    def _wait_for_port_release(deploy_url: str | None) -> None:
        if deploy_url is None:
            return
        deadline = time.monotonic() + 5.0
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            try:
                require_free_port(deploy_url)
                return
            except RuntimeError as exc:
                last_err = exc
                time.sleep(0.05)
        if last_err is not None:
            raise last_err

    def run(self, ctx: DoctorContext) -> dict[str, Any]:
        if ctx.deployment is None:
            raise RuntimeError("Deployment was not created before cleanup")
        ctx.deployment.close()
        if ctx.deploy_pid is not None and _pid_still_alive(ctx.deploy_pid):
            raise RuntimeError(f"Service process pid={ctx.deploy_pid} is still alive after deployment.close()")
        container_removed = self._verify_container_removed(ctx, ctx.deployment.record.get("container_name"))
        self._wait_for_port_release(ctx.deploy_url)
        result: dict[str, Any] = {
            "closed": bool(ctx.deployment.record.get("closed", True)),
            "forced_cleanup": bool(ctx.deployment.record.get("forced_cleanup", False)),
            "port_released": True,
        }
        if container_removed is not None:
            result["container_removed"] = container_removed
        return result


_DOCTOR_STAGES: tuple[DoctorStage, ...] = (
    InterpreterAndImportsStage(),
    GpuAndRenderingStage(),
    AssetsIntegrityStage(),
    ServiceLaunchStage(),
    EpisodeContractSmokeStage(),
    CleanupAndPortReleaseStage(),
)


def _execute_stage(stage: DoctorStage, ctx: DoctorContext, steps: list[DoctorStepResult]) -> bool:
    t0 = time.monotonic()
    try:
        detail = stage.run(ctx)
        steps.append(DoctorStepResult(name=stage.name, status="passed", elapsed_s=time.monotonic() - t0, detail=detail))
        return True
    except Exception as exc:
        steps.append(
            DoctorStepResult(
                name=stage.name,
                status="failed",
                elapsed_s=time.monotonic() - t0,
                error=f"{type(exc).__name__}: {exc}",
            )
        )
        return False


def _as_optional_path(value: Path | str | None) -> Path | None:
    return Path(value) if value is not None else None


def run_doctor(
    env_name: str,
    *,
    cache_dir: Path | str | None = None,
    gpu: int = 0,
    backend: str = "local_venv",
    image_size: int | tuple[int, int] | None = None,
    expected_camera_sizes: dict[str, tuple[int, int]] | None = None,
    keep_artifacts: bool = False,
    runtime_python: Path | str | None = None,
    native_root: Path | str | None = None,
    overlay_binder: Callable[[Path, str], Path] | None = None,
    task: str | None = None,
    task_dir: Path | str | None = None,
    cameras: list[str] | None = None,
    startup_timeout_s: float = 180.0,
    shutdown_timeout_s: float = 30.0,
    report_path: Path | str | None = None,
    deployment_factory: Callable[..., Deployment] | None = None,
    docker_image: str | None = None,
    docker_bin: str | None = None,
    overlay_dir: Path | str | None = None,
    assets_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Execute the 6-step pure-local environment health check (Local or Docker) and emit ``doctor_report.json``."""
    t_all = time.monotonic()
    steps: list[DoctorStepResult] = []
    spec = resolve_env_spec(env_name)

    if backend not in ("local_venv", "docker"):
        raise ValueError(f"Unsupported doctor backend {backend!r}; expected 'local_venv' or 'docker'")
    typed_backend: Literal["local_venv", "docker"] = "docker" if backend == "docker" else "local_venv"

    artifacts_dir = Path(tempfile.mkdtemp(prefix=f"robot-gpt-doctor-{spec.alias}-"))
    options = DoctorOptions(
        cache_dir=_as_optional_path(cache_dir),
        image_size=image_size,
        expected_camera_sizes=expected_camera_sizes,
        keep_artifacts=keep_artifacts,
        runtime_python=_as_optional_path(runtime_python),
        native_root=_as_optional_path(native_root),
        overlay_binder=overlay_binder,
        task=task,
        task_dir=_as_optional_path(task_dir),
        cameras=cameras,
        startup_timeout_s=startup_timeout_s,
        shutdown_timeout_s=shutdown_timeout_s,
        report_path=_as_optional_path(report_path),
        deployment_factory=deployment_factory,
        docker_image=docker_image,
        docker_bin=docker_bin,
        overlay_dir=_as_optional_path(overlay_dir),
        assets_dir=_as_optional_path(assets_dir),
    )
    ctx = DoctorContext(
        spec=spec,
        backend=typed_backend,
        artifacts_dir=artifacts_dir,
        gpu=gpu,
        options=options,
    )

    try:
        for stage in _DOCTOR_STAGES:
            ok = _execute_stage(stage, ctx, steps)
            if not ok and stage.stop_on_failure:
                break
    finally:
        if ctx.deployment is not None:
            try:
                ctx.deployment.close()
            except Exception as exc:
                # Best-effort teardown in finally; preserve any primary doctor error.
                logger.debug("Best-effort deployment.close() failed during doctor cleanup: %s", exc)

    return _finalize_doctor_report(
        spec,
        typed_backend,
        steps,
        t_all,
        artifacts_dir,
        keep_artifacts=keep_artifacts,
        report_path=ctx.effective_report_path(),
    )


def _finalize_doctor_report(
    spec: EnvRecipeSpec,
    backend: str,
    steps: list[DoctorStepResult],
    started_mono: float,
    artifacts_dir: Path,
    *,
    keep_artifacts: bool,
    report_path: Path | None,
) -> dict[str, Any]:
    passed = len(steps) == 6 and all(s.status == "passed" for s in steps)
    written_report: str | None = None
    report: dict[str, Any] = {
        "schema_version": 1,
        "env_name": spec.alias,
        "recipe_name": spec.recipe_name,
        "integration": spec.integration,
        "runtime_profile": spec.runtime_profile,
        "backend": backend,
        "passed": passed,
        "elapsed_s": round(time.monotonic() - started_mono, 4),
        "steps": [s.to_dict() for s in steps],
        "artifacts_dir": str(artifacts_dir) if keep_artifacts else None,
        "report_path": None,
    }
    if report_path is not None:
        rp = Path(report_path).expanduser().resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        written_report = str(rp)
        report["report_path"] = written_report
        write_json_atomic(rp, report)
    if keep_artifacts:
        art_rep = artifacts_dir / "doctor_report.json"
        if written_report != str(art_rep.resolve()):
            write_json_atomic(art_rep, report)
    else:
        shutil.rmtree(artifacts_dir, ignore_errors=True)
    return report
