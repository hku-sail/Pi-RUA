"""Resolve RoboUse tasks into isolated backend runtimes and existing workers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pi_rua.envs.adapters._shared.deployment_helpers import (
    connect_host,
    default_port_for,
    extract_sensor_flags,
    validate_calibration_depth_coupling,
)
from pi_rua.envs.deployment.config import LaunchPlan, Recipe
from pi_rua.envs.deployment.runtime import check_python, query_python, runtime_root

PROFILES = ("mujoco", "maniskill_cpu", "maniskill_gpu", "genesis", "factory")
RETIRED_PROFILES = frozenset({"libero", "robocasa"})
_RETIRED_PROFILE_MSG = "Use --integration libero or --integration robocasa directly."

CAMERAS: dict[str, list[str]] = {
    "tabletop": ["front", "top"],
    "metaworld": ["corner", "topview"],
    "gymrobotics": ["default"],
    "kitchen": ["front"],
    "robosuite": ["agentview"],
    "menagerie": ["workspace", "top"],
    "components": ["overview"],
    "maniskill": ["render_camera", "base_camera"],
}

_PKG = __package__ or "pi_rua.envs.adapters.robouse"


def _check_not_retired(profile: str | None) -> None:
    if profile in RETIRED_PROFILES:
        raise ValueError(f"RoboUse profile {profile!r} has been retired. {_RETIRED_PROFILE_MSG}")


def profile_for(spec: dict[str, Any]) -> str | None:
    backend = spec["backend"]
    if backend in RETIRED_PROFILES:
        return None
    if backend == "gpu":
        return {"maniskill": "maniskill_gpu", "genesis": "genesis", "isaaclab": "factory"}[spec["sim"]]
    return {"maniskill": "maniskill_cpu"}.get(backend, "mujoco")


def recipe(args: Any) -> Recipe:
    profile = getattr(args, "runtime_profile", None)
    _check_not_retired(profile)
    if not profile and getattr(args, "command", None) != "setup":
        matches: list[str] = []
        for candidate in PROFILES:
            item = Recipe.load(_PKG, f"recipes/{candidate}.toml")
            manifest = runtime_root(args, item) / "runtime.json"
            if manifest.is_file():
                tasks = json.loads(manifest.read_text())["data"].get("tasks", {})
                if getattr(args, "task", None) in tasks:
                    matches.append(candidate)
        if len(matches) == 1:
            profile = matches[0]
        elif len(matches) > 1:
            raise ValueError("Ambiguous task runtime; select --runtime-profile")
    profile = profile or "mujoco"
    if profile not in PROFILES:
        raise ValueError(f"Unknown RoboUse runtime profile: {profile}")
    return Recipe.load(_PKG, f"recipes/{profile}.toml")


def validate(args: Any) -> None:
    if getattr(args, "assets_dir", None):
        raise ValueError("RoboUse does not accept --assets-dir; use ROBOUSE_CACHE_DIR or setup asset cache")
    validate_calibration_depth_coupling(
        depth=bool(getattr(args, "depth", False)),
        camera_calibration=getattr(args, "camera_calibration", None) is not False,
        camera_extrinsics=getattr(args, "camera_extrinsics", None) is not False,
    )
    runtime_profile = getattr(args, "runtime_profile", None)
    _check_not_retired(runtime_profile)
    if runtime_profile and runtime_profile not in PROFILES:
        raise ValueError(f"--runtime-profile must be one of {PROFILES}")
    if getattr(args, "command", None) != "setup" and not (
        getattr(args, "task", None) or getattr(args, "task_dir", None)
    ):
        raise ValueError("RoboUse local deployment requires --task or --task-dir")
    if getattr(args, "layout", None):
        raise ValueError("RoboUse initial state belongs to its task specification, not --layout")


def doctor_task(runtime: Any) -> dict[str, str] | None:
    """Return a default admitted bundled smoke task ID for ``./exp env doctor``."""
    profile = runtime.data.get("profile") or "mujoco"
    _check_not_retired(profile)
    tasks = runtime.data.get("tasks") or {}
    defaults = {
        "mujoco": "tabletop-pick-cube",
    }
    preferred = defaults.get(profile)
    if preferred and (not tasks or preferred in tasks):
        return {"task": preferred}
    if tasks:
        return {"task": sorted(tasks)[0]}
    return None


def verify_assets(runtime: Any) -> dict[str, Any]:
    """Verify profile-specific RoboUse assets and step markers."""
    from pi_rua.envs.deployment.setup import file_hash

    profile = runtime.data.get("profile") or "mujoco"
    _check_not_retired(profile)
    recipe_obj = Recipe.load(_PKG, f"recipes/{profile}.toml")
    settings = recipe_obj.settings
    detail: dict[str, Any] = {"recipe_name": recipe_obj.name, "profile": profile, "checks": []}

    for asset in settings.get("assets", []):
        name = asset.get("name", "asset")
        digest = asset.get("sha256")
        step_marker = runtime.root / "steps" / f"asset-{name}.json"
        dl_zip = runtime.root / "downloads" / f"{digest}.zip" if digest else None
        marker_ok = step_marker.is_file()
        dl_ok = bool(dl_zip and dl_zip.is_file())
        if dl_ok and digest and dl_zip is not None:
            actual = file_hash(dl_zip)
            if actual != digest:
                raise ValueError(f"Downloaded asset {name!r} SHA256 mismatch at {dl_zip}")
        if not marker_ok:
            raise FileNotFoundError(
                f"Required asset {name!r} for {recipe_obj.name} has not finished extraction under {runtime.root}; "
                f"run './exp env install {profile} --force'"
            )
        detail["checks"].append(
            {
                "asset": name,
                "sha256": digest,
                "step_marker_exists": marker_ok,
                "download_exists": dl_ok,
                "extracted_ok": None,
            }
        )
    return detail


def external_data(args: Any) -> dict[str, Any]:
    profile = getattr(args, "runtime_profile", None) or "mujoco"
    _check_not_retired(profile)
    return {
        "profile": profile,
        "worker_python": str(args.worker_python.expanduser().absolute()) if args.worker_python else None,
    }


def prepare(context: Any) -> None:
    settings = context.recipe.settings
    if settings.get("torch"):
        context.step("torch", lambda: context.pip(*settings["torch"], options=["--index-url", settings["torch_index"]]))
    context.step(
        "dependencies",
        lambda: context.pip(
            *settings["packages"],
            options=["--extra-index-url", "https://pypi.nvidia.com"] if settings["profile"] == "factory" else (),
        ),
    )
    profile = settings["profile"]
    _check_not_retired(profile)
    context.data.update(profile=profile, worker_python=str(context.python) if profile != "mujoco" else None)
    context.environment.update(
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        ROBOUSE_CACHE_DIR=str(context.root / "assets"),
    )
    # Native packages own their asset discovery; all acquisition stays in setup.
    if profile == "mujoco":
        context.step(
            "robot-assets",
            lambda: context.command(
                [
                    str(context.python.parent / "robouse"),
                    "fetch-assets",
                    "--robot",
                    "franka_emika_panda",
                    "--robot",
                    "aloha",
                ]
            ),
        )


def catalog(runtime: Any) -> dict[str, Any]:
    base_only = bool(runtime.data.get("base_venv_only", False))
    if base_only:
        code = """import importlib.util, json, sys, types
from pathlib import Path
from robouse.tasks import bundled_tasks_root
pkg_dir = Path(sys.argv[1])
pkg = types.ModuleType('_robouse_tasks_pkg')
pkg.__path__ = [str(pkg_dir)]
sys.modules['_robouse_tasks_pkg'] = pkg
for mod_name in ('worker_tasks', 'tasks'):
    spec = importlib.util.spec_from_file_location(f'_robouse_tasks_pkg.{mod_name}', pkg_dir / f'{mod_name}.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
load = sys.modules['_robouse_tasks_pkg.tasks'].load
result = {}
for path in sorted(bundled_tasks_root().rglob('task.md')):
    try:
        task, instruction, digest = load(path.parent)
        result[task.id] = dict(path=str(path.parent), spec=task.spec, digest=digest)
    except (ValueError, KeyError, ImportError):
        continue
print(json.dumps(result))
"""
        return query_python(runtime.python, code, Path(__file__).resolve().parent, environment=runtime.environment)
    code = """import json
from robouse.tasks import bundled_tasks_root
from pi_rua.envs.adapters.robouse.tasks import load
result={}
for path in sorted(bundled_tasks_root().rglob('task.md')):
    try:
        task, instruction, digest=load(path.parent)
        result[task.id]=dict(path=str(path.parent),spec=task.spec,digest=digest)
    except (ValueError, KeyError, ImportError):
        continue
print(json.dumps(result))
"""
    return query_python(runtime.python, code, environment=runtime.environment)


def verify(runtime: Any) -> dict[str, Any]:
    require_harness = not bool(runtime.data.get("base_venv_only", False))
    info = check_python(
        runtime.python,
        ["robouse", "scipy"],
        environment=runtime.environment,
        require_harness=require_harness,
    )
    profile = runtime.data["profile"]
    _check_not_retired(profile)
    recipe_settings = Recipe.load(_PKG, f"recipes/{profile}.toml").settings
    info.update(
        check_python(
            runtime.data.get("worker_python") or runtime.python,
            recipe_settings.get("imports", []),
            environment=runtime.environment,
            require_harness=require_harness,
        )
    )
    tasks = {key: value for key, value in catalog(runtime).items() if profile_for(value["spec"]) == profile}
    runtime.data["tasks"] = tasks
    info["task_count"] = len(tasks)
    return info


def _append_sensor_cli(command: list[str], args: Any) -> None:
    sensors = extract_sensor_flags(args)
    if not sensors.camera_calibration:
        command.append("--no-camera-calibration")
    if not sensors.camera_extrinsics:
        command.append("--no-camera-extrinsics")
    if sensors.image_size is not None:
        command.extend(["--image-size", str(sensors.image_size)])
    if sensors.strict_image_size_check:
        command.append("--strict-image-size-check")


def plan(args: Any, runtime: Any, output: Path, run_id: str) -> LaunchPlan:
    port = args.port or default_port_for("robouse")
    resolved_connect_host = connect_host(args.host)
    if getattr(args, "backend", "local_venv") == "docker":
        profile = runtime.data.get("profile") or getattr(args, "runtime_profile", None) or "mujoco"
        _check_not_retired(profile)
        sim_map = {"maniskill_gpu": "maniskill", "genesis": "genesis", "factory": "isaaclab"}
        sim = sim_map.get(profile)
        backend = "gpu" if sim else "maniskill" if profile == "maniskill_cpu" else None
        cameras = args.cameras or (
            ["scene", "close"]
            if sim == "isaaclab"
            else ["scene", "front"]
            if backend == "gpu"
            else CAMERAS[backend]
            if backend in CAMERAS
            else ["front", "top"]
        )
        command = [runtime.python, "-m", "pi_rua.envs.adapters.robouse.environment.server"]
        if getattr(args, "task_dir", None) is not None:
            command.extend(["--task-dir", str(Path(args.task_dir).expanduser().resolve())])
        else:
            command.extend(["--task", str(args.task)])
        if backend is not None:
            command.extend(["--backend", backend])
        command.extend(
            [
                "--output-dir",
                str(output / "environment"),
                "--run-id",
                run_id,
                "--host",
                args.host,
                "--port",
                str(port),
                "--cameras",
                *cameras,
                "--depth" if args.depth else "--no-depth",
            ]
        )
        _append_sensor_cli(command, args)
        if sim:
            command.extend(["--sim", sim])
        if runtime.data.get("worker_python"):
            command.extend(["--worker-python", runtime.data["worker_python"]])
        if args.seed is not None:
            command.extend(["--seed", str(args.seed)])
        expected: dict[str, Any] = {"integration": "robouse", "episode_id": run_id}
        if args.task:
            expected["metadata.task_id"] = str(args.task)
        return LaunchPlan(tuple(command), f"http://{resolved_connect_host}:{port}", expected, runtime.environment, output)

    path = args.task_dir
    if path is None:
        tasks = runtime.data.get("tasks") or catalog(runtime)
        item = tasks.get(args.task)
        if item is None:
            raise ValueError(f"Unknown bundled RoboUse task {args.task!r}; supply --task-dir for external tasks")
        path = Path(item["path"])
    path = path.expanduser().resolve()
    code = (
        "import json,sys; from pi_rua.envs.adapters.robouse.tasks import load; "
        "task,instruction,digest=load(sys.argv[1]); "
        "print(json.dumps(dict(id=task.id,spec=task.spec,digest=digest)))"
    )
    task = query_python(runtime.python, code, path, environment=runtime.environment)
    spec = task["spec"]
    if args.task and args.task != task["id"]:
        raise ValueError("--task does not match --task-dir")
    resolved_profile = profile_for(spec)
    if resolved_profile is None:
        raise ValueError(f"RoboUse backend {spec['backend']!r} has been retired. {_RETIRED_PROFILE_MSG}")
    if resolved_profile != runtime.data["profile"]:
        raise ValueError(f"Task requires --runtime-profile {resolved_profile}")
    backend = spec["backend"]
    cameras = args.cameras or (
        ["scene", "close"]
        if spec.get("sim") == "isaaclab"
        else ["scene", "front"]
        if backend == "gpu"
        else CAMERAS[backend]
    )
    command = [
        runtime.python,
        "-m",
        "pi_rua.envs.adapters.robouse.environment.server",
        "--task-dir",
        str(path),
        "--backend",
        backend,
        "--output-dir",
        str(output / "environment"),
        "--run-id",
        run_id,
        "--host",
        args.host,
        "--port",
        str(port),
        "--cameras",
        *cameras,
        "--depth" if args.depth else "--no-depth",
    ]
    _append_sensor_cli(command, args)
    if spec.get("sim"):
        command.extend(["--sim", spec["sim"]])
    if runtime.data.get("worker_python"):
        command.extend(["--worker-python", runtime.data["worker_python"]])
    if args.seed is not None:
        command.extend(["--seed", str(args.seed)])
    return LaunchPlan(
        tuple(command),
        f"http://{resolved_connect_host}:{port}",
        {
            "integration": "robouse",
            "episode_id": run_id,
            "metadata.task_id": task["id"],
            "metadata.task_sha256": task["digest"],
        },
        runtime.environment,
        output,
    )
