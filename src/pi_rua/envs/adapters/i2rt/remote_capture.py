"""Read-only camera subscription for managed episodes; camera owner lives in the station."""

import base64
import io

import httpx
import numpy as np
from PIL import Image


class RemoteCaptureSource:
    mode = "controller_capture"

    def __init__(self, url, token):
        self.url, self.token = url, token

    def read(self):
        with httpx.Client(trust_env=False, timeout=60) as client:
            response = client.post(
                self.url + "/api/internal/capture", headers={"Authorization": "Bearer " + self.token}
            )
            response.raise_for_status()
            value = response.json()
        return value["metadata"], {
            n: np.asarray(Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB"))
            for n, data in value["images"].items()
        }

    def close(self):
        pass  # subscription only; never close the station's CameraRig
