"""Run the actual RUA SceneTools on a persisted, read-only commissioning snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from pi_rua.core.contracts import RequestRejected
from pi_rua.embodied.perception.provider import SceneTools
from pi_rua.runtime.artifacts.mirror import RemoteArtifactMirror
from pi_rua.runtime.artifacts.store import ArtifactStore


class RecordedScene:
    def __init__(self, run: Path):
        self.run = run
        self.manifest = json.loads((run / "snapshot.json").read_text())
        self.artifacts = ArtifactStore(run)
        self.env = self
        self.artifact_mirror = RemoteArtifactMirror(self, self.artifacts)
        self.state = SimpleNamespace(state_version=self.manifest["state_version"])
        cameras = [
            SimpleNamespace(
                name=n, has_calibration=f["T_world_from_optical"] is not None, has_depth=f["depth_m"] is not None
            )
            for n, f in self.manifest["cameras"].items()
        ]
        self.description = SimpleNamespace(
            protocol_version="4", environment=SimpleNamespace(cameras=cameras, metadata={})
        )
        self.tools = SceneTools(self, allowed_locate_methods=["triangulate", "epipolar", "project"], raw_outputs=True)

    def artifact_bytes(self, artifact_id):
        return self.artifacts.read_bytes(artifact_id)

    def snapshot(self, snapshot_id):
        if snapshot_id != self.manifest["snapshot_id"]:
            raise LookupError("Snapshot does not belong to this capture")
        return self.manifest

    def capture(self, request):
        if request.cameras and any(n not in self.manifest["cameras"] for n in request.cameras):
            raise RequestRejected("Unknown camera")
        return self.manifest

    def record(self, index=-1):
        if index not in (-1, 0):
            raise LookupError("One recorded snapshot is available")
        return dict(self.manifest, record_index=0)

    def locate(self, **arguments):
        # Source-pixel validity is part of the real camera adapter, not a semantic geometry guess.
        points = [(o["camera"], o["pixel"]) for o in arguments.get("observations", [])]
        if arguments.get("point") is not None:
            points.append((arguments["camera"], arguments["point"]))
        for name, pixel in points:
            if name not in self.manifest["cameras"]:
                raise RequestRejected("Unknown camera")
            mask = np.asarray(Image.open(self.run / f"{name}-valid.png"))
            if len(pixel) != 2 or any(isinstance(x, bool) or not isinstance(x, int) for x in pixel):
                raise RequestRejected("Pixels must be integer [row,col]")
            row, col = pixel
            if not (0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]) or not mask[row, col]:
                raise RequestRejected("Pixel is outside the rectified camera valid region")
        return self.tools.locate(snapshot_id=self.manifest["snapshot_id"], **arguments)

    def close(self):
        self.artifacts.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--arguments", type=Path, required=True, help="locate arguments JSON, excluding snapshot_id")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    scene = RecordedScene(args.run)
    try:
        result = scene.locate(**json.loads(args.arguments.read_text()))
        args.output.write_text(json.dumps(result.extra, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result.extra, indent=2))
    finally:
        scene.close()


if __name__ == "__main__":
    main()
