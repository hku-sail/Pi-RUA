"""Restore exact image bytes before replaying an externalized request artifact."""

import base64
import gzip
import json
from pathlib import Path
from typing import Any

from pi_rua.core.constants import IMAGE_REF_KEYS


def load_recorded_request(path: Path) -> dict[str, Any]:
    root = path.resolve().parents[2]

    def restore(value: Any) -> Any:
        if isinstance(value, dict):
            image_ref_key = next((key for key in IMAGE_REF_KEYS if key in value), None)
            if image_ref_key is not None:
                image = (root / value[image_ref_key]).resolve()
                if not image.is_relative_to(root):
                    raise ValueError("Image artifact escapes the recorded session")
                data = image.read_bytes()
                if len(data) != value["size"]:
                    raise ValueError("Image artifact size mismatch")
                return f"data:{value['media_type']};base64," + base64.b64encode(data).decode()
            return {key: restore(item) for key, item in value.items()}
        if isinstance(value, list):
            return [restore(item) for item in value]
        return value

    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    return restore(json.loads(raw))
