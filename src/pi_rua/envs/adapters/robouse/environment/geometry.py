"""Capture RGB and optional metric depth on one owner thread, without physics."""
from pi_rua.envs.adapters._shared.mujoco_camera import CameraCapture, optical_calibration


def resolve_cameras(backend, kind, model, names):
    """Resolve explicit script choices. Free viewpoints retain upstream camera setup."""
    result = {}
    for name in names:
        if kind == "kitchen" and name == "front":
            result[name] = backend.record_camera()
        elif kind == "gymrobotics" and name == "default":
            backend.render()
            result[name] = backend._cam
        else:
            model.camera(name)  # Reject unknown names before starting the service.
            result[name] = name
    return result


__all__ = ["CameraCapture", "optical_calibration", "resolve_cameras"]
