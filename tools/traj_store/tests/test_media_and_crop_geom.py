"""Phase 1 tests: MediaBlob vs ImageObservation separation, raw PNG fidelity, and crop_zoom K_crop geometry."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image
from traj_store.media import MediaError, MediaRegistry, derive_crop_calibration


def _make_png_bytes(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_media_blob_deduplication_and_observation_separation(tmp_path: Path) -> None:
    png_bytes = _make_png_bytes(64, 48, (12, 34, 56))
    p1 = tmp_path / "img1.png"
    p2 = tmp_path / "img2_identical.png"
    p1.write_bytes(png_bytes)
    p2.write_bytes(png_bytes)

    reg = MediaRegistry()
    b1 = reg.register_file(p1)
    b2 = reg.register_file(p2)

    # Identical PNG bytes deduplicate to one MediaBlob with zero transcoding
    assert b1.blob_id == b2.blob_id == "blob_0000"
    assert len(reg.blobs) == 1
    assert b1.data == png_bytes
    assert b1.width == 64 and b1.height == 48
    assert b1.media_type == "image/png"
    assert b1.size_bytes == len(png_bytes)

    # Two distinct ImageObservations pointing at the same blob_id with independent metadata
    obs1 = reg.add_observation(
        blob_id=b1.blob_id,
        source_role="tool_output",
        step_id=3,
        tool_call_id="call_1",
        camera="agentview",
        snapshot_id="a" * 64,
        short_snapshot_id="s1",
        calibration_precision="float64_raw",
        calibration_dict={"intrinsic_K": [[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]]},
    )
    obs2 = reg.add_observation(
        blob_id=b2.blob_id,
        source_role="tool_output",
        step_id=5,
        tool_call_id="call_2",
        camera="agentview",
        snapshot_id="b" * 64,
        short_snapshot_id="s2",
        calibration_precision="float64_raw",
        calibration_dict={"intrinsic_K": [[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]]},
    )

    assert len(reg.observations) == 2
    assert obs1.obs_id != obs2.obs_id
    assert obs1.blob_id == obs2.blob_id == "blob_0000"
    assert obs1.snapshot_id != obs2.snapshot_id
    assert obs1.short_snapshot_id == "s1"
    assert obs2.short_snapshot_id == "s2"


def test_derive_crop_calibration_projection_exactness_and_fallbacks() -> None:
    parent_k = [
        [386.2741689898184, 0.0, 160.0],
        [0.0, 386.2741689898184, 160.0],
        [0.0, 0.0, 1.0],
    ]
    parent_t = [
        [0.0, 0.6, -0.8, 0.65],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -0.8, -0.6, 1.61],
        [0.0, 0.0, 0.0, 1.0],
    ]
    parent_cal = {
        "image_size": [320, 320],
        "intrinsic_K": parent_k,
        "T_world_from_optical": parent_t,
    }
    crop_box = [190, 120, 310, 285]  # crop_w = 120, crop_h = 165
    out_w, out_h = 233, 320

    derived, precision = derive_crop_calibration(
        parent_cal,
        crop_box,
        output_width=out_w,
        output_height=out_h,
    )
    assert precision == "derived_crop"
    assert derived is not None
    k_crop = derived["intrinsic_K"]
    assert derived["T_world_from_optical"] == parent_t
    assert derived["image_size"] == [out_h, out_w]

    # Must NEVER equal parent K verbatim
    assert k_crop != parent_k

    # Verify exact 3D -> 2D projection equivalence across camera-frame points
    sx = out_w / (310.0 - 190.0)
    sy = out_h / (285.0 - 120.0)
    test_points_cam = [
        (0.05, -0.02, 0.8),
        (0.12, 0.04, 1.15),
        (-0.01, 0.08, 0.95),
        (0.20, 0.15, 1.50),
    ]
    for x, y, z in test_points_cam:
        # Project with parent K
        u = (parent_k[0][0] * x + parent_k[0][1] * y + parent_k[0][2] * z) / z
        v = (parent_k[1][0] * x + parent_k[1][1] * y + parent_k[1][2] * z) / z
        expected_u_crop = sx * (u - crop_box[0])
        expected_v_crop = sy * (v - crop_box[1])

        # Project directly with derived K_crop
        u_crop = (k_crop[0][0] * x + k_crop[0][1] * y + k_crop[0][2] * z) / z
        v_crop = (k_crop[1][0] * x + k_crop[1][1] * y + k_crop[1][2] * z) / z
        assert abs(u_crop - expected_u_crop) < 1e-12
        assert abs(v_crop - expected_v_crop) < 1e-12

    # Missing parent calibration or invalid/non-finite/bool crop box -> NEVER copies parent K, returns unavailable
    assert derive_crop_calibration(None, crop_box, output_width=out_w, output_height=out_h) == (
        None,
        "unavailable",
    )
    assert derive_crop_calibration(parent_cal, [200, 100, 200, 200], output_width=100, output_height=100) == (
        None,
        "unavailable",
    )
    assert derive_crop_calibration(parent_cal, [0, 0, float("nan"), 10], output_width=100, output_height=100) == (
        None,
        "unavailable",
    )
    assert derive_crop_calibration(parent_cal, [0, 0, float("inf"), 10], output_width=100, output_height=100) == (
        None,
        "unavailable",
    )
    assert derive_crop_calibration(parent_cal, [False, 0, True, 10], output_width=100, output_height=100) == (
        None,
        "unavailable",
    )
    assert derive_crop_calibration(parent_cal, crop_box) == (None, "unavailable")

    # scale_xy fallback + parent_calibration_precision provenance
    derived_scale, prec_scale = derive_crop_calibration(
        parent_cal, crop_box, scale_xy=[2.0, 2.0], parent_calibration_precision="v1_quantized"
    )
    assert prec_scale == "derived_crop"
    assert derived_scale is not None
    assert derived_scale["calibration"]["parent_calibration_precision"] == "v1_quantized"
    assert abs(derived_scale["intrinsic_K"][0][0] - 2.0 * parent_k[0][0]) < 1e-12
    assert json.loads(json.dumps(derived_scale))["scale_xy"] == [2.0, 2.0]


def test_media_registry_rejects_corrupted_images(tmp_path: Path) -> None:
    reg = MediaRegistry()
    with pytest.raises(MediaError):
        reg.register_bytes(b"")
    with pytest.raises(MediaError):
        reg.register_bytes(b"not a valid png")
    with pytest.raises(MediaError):
        reg.register_file(tmp_path / "missing.png")
