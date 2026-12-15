"""Shared deployment helpers, global default ports, sensor flag extraction, and EGL/NVIDIA env setup."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Global conflict-free port table across all environment and perception services (D3 §4.1.1).
DEFAULT_PORTS: dict[str, int] = {
    "robodojo": 18760,
    "perception_sam3": 18762,
    "robolab": 18770,
    "robouse": 18780,
    "libero_plus": 18781,
    "libero_pro": 18782,
    "robotwin": 18783,
    "habitat": 18784,
    "calvin": 18785,
    "libero": 18786,
    "robocasa": 18787,
}


def default_port_for(name: str) -> int:
    """Return the canonical conflict-free default port for an integration or service."""
    key = str(name).strip()
    if key not in DEFAULT_PORTS:
        raise KeyError(f"Unknown service/integration port key {name!r}; known: {sorted(DEFAULT_PORTS)}")
    return DEFAULT_PORTS[key]


def connect_host(bind_host: str | None) -> str:
    """Translate a server bind address (such as 0.0.0.0) into a client-connectable host."""
    host = str(bind_host or "127.0.0.1").strip() or "127.0.0.1"
    if host in {"0.0.0.0", "::", "[::]"}:
        return "127.0.0.1"
    return host


@dataclass(frozen=True, slots=True)
class ResolvedSensorFlags:
    """Normalized sensor flags merged from CLI args and optional verified harness bundle."""

    image_size: int | None = None
    strict_image_size_check: bool = False
    depth: bool = False
    camera_calibration: bool = True
    camera_extrinsics: bool = True


def extract_sensor_flags(args: Any) -> ResolvedSensorFlags:
    """Extract sensor flags from CLI args with verified harness bundle sensor overrides."""
    image_size = getattr(args, "image_size", None)
    strict_check = bool(getattr(args, "strict_image_size_check", False))
    depth = bool(getattr(args, "depth", False))

    cal_attr = getattr(args, "camera_calibration", None)
    if cal_attr is None:
        cal_attr = getattr(args, "calibration", None)
    camera_calibration = True if cal_attr is None else bool(cal_attr)

    ext_attr = getattr(args, "camera_extrinsics", None)
    if ext_attr is None:
        ext_attr = getattr(args, "extrinsics", None)
    camera_extrinsics = True if ext_attr is None else bool(ext_attr)

    bundle_dict = getattr(args, "_harness_bundle_dict", None)
    if isinstance(bundle_dict, Mapping):
        resolved = bundle_dict.get("resolved")
        sensors = resolved.get("sensors") if isinstance(resolved, Mapping) else None
        if isinstance(sensors, Mapping):
            if sensors.get("image_size") is not None:
                image_size = int(sensors["image_size"])
            if sensors.get("strict_image_size_check"):
                strict_check = True
            if sensors.get("depth") is not None:
                depth = bool(sensors["depth"])
            if sensors.get("camera_calibration") is not None:
                camera_calibration = bool(sensors["camera_calibration"])
            if sensors.get("camera_extrinsics") is not None:
                camera_extrinsics = bool(sensors["camera_extrinsics"])

    return ResolvedSensorFlags(
        image_size=int(image_size) if image_size is not None else None,
        strict_image_size_check=strict_check,
        depth=depth,
        camera_calibration=camera_calibration,
        camera_extrinsics=camera_extrinsics,
    )


def validate_calibration_depth_coupling(
    *,
    depth: bool,
    camera_calibration: bool = True,
    camera_extrinsics: bool = True,
) -> None:
    """Reject depth capture when camera calibration or extrinsics are disabled."""
    if (not camera_calibration or not camera_extrinsics) and depth:
        raise ValueError("Disabling camera calibration requires depth to be disabled")


def validate_positive_int(value: Any, flag_name: str) -> int | None:
    """Validate that an optional CLI integer flag is a positive non-bool integer."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{flag_name} must be a positive integer")
    return int(value)


def validate_nonneg_int(value: Any, flag_name: str) -> int | None:
    """Validate that an optional CLI integer flag is a nonnegative non-bool integer."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{flag_name} must be a nonnegative integer")
    return int(value)


def configure_nvidia_icd_env(
    runtime_env: Mapping[str, str],
    *,
    bundle_env_var: str,
    icd_env_vars: Sequence[str],
    bundle_label: str,
    create_xdg_runtime_dir: bool = False,
    host_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Populate NVIDIA EGL/Vulkan ICD and LD_LIBRARY_PATH from a configured bundle directory."""
    source_env = os.environ if host_env is None else host_env
    env = dict(runtime_env)
    path = env.get(bundle_env_var) or source_env.get(bundle_env_var)
    if not path or not Path(path).is_dir():
        return env
    directory = Path(path).resolve()
    icd = directory / "nvidia-egl-icd.json"
    libraries = directory / "usr/lib/x86_64-linux-gnu"
    if not icd.is_file() or not (libraries / "nvidia/current/libEGL_nvidia.so.0").is_file():
        raise FileNotFoundError(f"Incomplete {bundle_label} bundle in {directory}")
    inherited = env.get("LD_LIBRARY_PATH", source_env.get("LD_LIBRARY_PATH"))
    paths = [str(libraries / "nvidia/current"), str(libraries)]
    if inherited:
        paths.append(inherited)
    for var_name in icd_env_vars:
        env[var_name] = str(icd)
    env["LD_LIBRARY_PATH"] = ":".join(paths)
    if create_xdg_runtime_dir:
        runtime_dir = directory / "runtime"
        runtime_dir.mkdir(mode=0o700, exist_ok=True)
        env["XDG_RUNTIME_DIR"] = str(runtime_dir)
    return env


__all__ = [
    "DEFAULT_PORTS",
    "ResolvedSensorFlags",
    "configure_nvidia_icd_env",
    "connect_host",
    "default_port_for",
    "extract_sensor_flags",
    "validate_calibration_depth_coupling",
    "validate_nonneg_int",
    "validate_positive_int",
]
