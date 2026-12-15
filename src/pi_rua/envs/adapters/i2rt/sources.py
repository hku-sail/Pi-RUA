"""Capture sources. Recorded mode never imports camera or CAN libraries."""

import json
from pathlib import Path

import numpy as np
from PIL import Image


def load_capture(path):
    path = Path(path)
    manifest = json.loads((path / "snapshot.json").read_text())
    images = {n: np.asarray(Image.open(path / f"{n}-rectified.png").convert("RGB")) for n in manifest["cameras"]}
    return manifest, images


class RecordedSource:
    mode = "recorded"

    def __init__(self, path):
        self.path = Path(path)

    def read(self):
        return load_capture(self.path)


class SupportedCaptureSource:
    """Explicit opt-in to the existing supported-arm capture, never a servo source.

    Construction has no hardware effects. Only read() acquires images and sends
    previously documented disable-feedback queries; requires reliable arm support.
    """

    mode = "supported_capture"

    def __init__(self, config, config_dir, output, *, supported_arms=False, max_captures=3):
        if supported_arms is not True:
            raise ValueError("Live capture requires explicit supported-arms disable-feedback selection")
        self.config, self.config_dir, self.output = config, Path(config_dir), Path(output)
        if not 1 <= max_captures <= 3:
            raise ValueError("Supported capture limit must be 1..3")
        self.limit, self.count = max_captures, 0

    def read(self):
        from pi_rua.core.contracts import RequestRejected

        if self.count >= self.limit:
            raise RequestRejected("Supported capture budget exhausted")
        from pi_rua.envs.adapters.i2rt.commission import acquire

        path = self.output / f"capture-{self.count:03d}"
        self.count += 1  # Failed attempts also consume the bounded hardware budget.
        acquire(self.config, self.config_dir, path, seconds=3, read_joints=True, joint_mode="disable-feedback")
        return load_capture(path)
