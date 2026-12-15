#!/usr/bin/env python3
"""Read-only visual inspection & single-ray fallback helper over scratch/latest_snapshot.json.

Strictly standalone (stdlib + numpy + Pillow; zero harness or simulator imports).
Reads only the model-visible snapshot manifest already stored beside this script.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

DEFAULT_SNAPSHOT = Path(__file__).resolve().parent / "latest_snapshot.json"
DEFAULT_SHEET_OUT = Path(__file__).resolve().parent / "sheet.png"

_COLORS = (
    (0, 255, 255),
    (255, 64, 255),
    (80, 255, 80),
    (255, 160, 0),
    (255, 80, 80),
    (120, 180, 255),
)


def _emit(payload: dict[str, Any], *, code: int = 0) -> None:
    print(json.dumps(payload, ensure_ascii=False))
    raise SystemExit(code)


def _fail(message: str, **extra: Any) -> None:
    _emit({"ok": False, "error": message, **extra}, code=1)


def _round_list(values: Any, digits: int = 5) -> list[float]:
    return [round(float(v), digits) or 0.0 for v in values]


def _load_snapshot(path: Path) -> dict[str, Any]:
    if not path.is_file():
        _fail(
            f"Snapshot manifest not found at {path}; call capture_scene or a motion tool first.",
            snapshot_path=str(path),
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _fail(f"Failed to read snapshot manifest {path}: {exc}")
    if not isinstance(data, dict):
        _fail(f"Invalid snapshot manifest format in {path}")
    return data


def _load_calibration(entry: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and polar-reorthogonalize compact-safe pinhole calibration (K, R, t)."""
    cal_meta = entry.get("calibration")
    if isinstance(cal_meta, dict) and cal_meta.get("status") not in (None, "valid"):
        raise ValueError(f"calibration status is {cal_meta.get('status')!r}")
    raw_k = entry.get("intrinsic_K")
    raw_t = entry.get("T_world_from_optical")
    if raw_k is None or raw_t is None:
        raise ValueError("missing intrinsic_K or T_world_from_optical")
    try:
        k = np.asarray(raw_k, dtype=np.float64)
        t = np.asarray(raw_t, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"non-numeric intrinsic_K or T_world_from_optical: {exc}") from exc
    if (
        k.shape != (3, 3)
        or t.shape != (4, 4)
        or not np.isfinite(k).all()
        or not np.isfinite(t).all()
        or k[0, 0] <= 0.0
        or k[1, 1] <= 0.0
        or abs(float(np.linalg.det(k))) < 1e-12
        or not np.allclose(k[2], [0.0, 0.0, 1.0], atol=1e-5)
        or not np.allclose(t[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5)
    ):
        raise ValueError("invalid pinhole intrinsic_K or T_world_from_optical shape/values")
    rot = t[:3, :3]
    det = float(np.linalg.det(rot))
    if not np.allclose(rot.T @ rot, np.eye(3), atol=2e-3) or not math.isclose(det, 1.0, abs_tol=2e-3):
        raise ValueError("rotation block of T_world_from_optical is not orthonormal")
    u, _, vt = np.linalg.svd(rot)
    rot_clean = u @ vt
    if float(np.linalg.det(rot_clean)) <= 0.0:
        raise ValueError("reorthogonalized rotation has non-positive determinant")
    return k, rot_clean, t[:3, 3].copy()


def _try_calibration(entry: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    try:
        return _load_calibration(entry)
    except ValueError:
        return None


def _project_point(
    point_xyz: np.ndarray,
    k: np.ndarray,
    rot: np.ndarray,
    origin: np.ndarray,
    width: int,
    height: int,
) -> dict[str, Any]:
    optical = rot.T @ (point_xyz - origin)
    depth = float(optical[2])
    if not math.isfinite(depth) or depth <= 1e-6:
        return {
            "xy": None,
            "depth_m": round(depth, 5) if math.isfinite(depth) else None,
            "in_front": False,
            "in_bounds": False,
        }
    proj = k @ optical
    x = float(proj[0] / proj[2])
    y = float(proj[1] / proj[2])
    in_bounds = bool(0.0 <= x < float(width) and 0.0 <= y < float(height))
    return {
        "xy": [round(x, 2), round(y, 2)],
        "depth_m": round(depth, 5) or 0.0,
        "in_front": True,
        "in_bounds": in_bounds,
    }


def _parse_float(token: str, name: str) -> float:
    try:
        value = float(token)
    except ValueError:
        _fail(f"Expected finite number for {name}, got {token!r}")
    if not math.isfinite(value):
        _fail(f"Expected finite number for {name}, got {token!r}")
    return value


def _parse_xyz_spec(token: str, default_label: str) -> tuple[str, np.ndarray]:
    if ":" in token:
        label, coords = token.split(":", 1)
        label = label.strip() or default_label
    else:
        label, coords = default_label, token
    parts = coords.split(",")
    if len(parts) != 3:
        _fail(f"Invalid --xyz spec {token!r}; expected [label:]x,y,z")
    xyz = np.array([_parse_float(p.strip(), "xyz") for p in parts], dtype=np.float64)
    return label, xyz


def _parse_crop_spec(token: str) -> tuple[str, tuple[int, int, int, int]]:
    if ":" not in token:
        _fail(f"Invalid --crops spec {token!r}; expected cam:x0,y0,x1,y1")
    cam, box = token.split(":", 1)
    parts = box.split(",")
    if len(parts) != 4:
        _fail(f"Invalid --crops box in {token!r}; expected cam:x0,y0,x1,y1")
    x0, y0, x1, y1 = (int(round(_parse_float(p.strip(), "crop bound"))) for p in parts)
    return cam.strip(), (x0, y0, x1, y1)


def _split_eq_flags(args: list[str], single_opts: set[str]) -> list[str]:
    """Normalize --opt=value tokens for known single-value options into ['--opt', 'value']."""
    out: list[str] = []
    for tok in args:
        if tok.startswith("--") and "=" in tok:
            opt, val = tok.split("=", 1)
            if opt in single_opts:
                out.extend((opt, val))
                continue
        out.append(tok)
    return out


def _auto_grid_step(span: int) -> int:
    if span <= 60:
        return 10
    if span <= 140:
        return 20
    if span <= 360:
        return 40
    if span <= 720:
        return 80
    return 160


def _save_png_atomic(image: Image.Image, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".sheet_", suffix=".png", dir=str(out_path.parent))
    try:
        os.close(fd)
        image.save(tmp_name, format="PNG")
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _cmd_info(args: list[str]) -> None:
    args = _split_eq_flags(args, {"--snapshot"})
    snapshot_path = DEFAULT_SNAPSHOT
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--snapshot":
            if i + 1 >= len(args):
                _fail("--snapshot requires a path")
            snapshot_path = Path(args[i + 1])
            i += 2
        else:
            _fail(f"Unknown argument for info: {tok!r}")
    snap = _load_snapshot(snapshot_path)
    state = snap.get("state")
    state_summary: dict[str, Any] = {}
    if isinstance(state, dict):
        if state.get("kind") == "devices":
            devices = state.get("devices")
            state_summary = {
                "kind": "devices",
                "devices": sorted(devices.keys()) if isinstance(devices, dict) else [],
                "ended": state.get("ended"),
            }
        else:
            arms_summary: dict[str, Any] = {}
            arms = state.get("arms")
            if isinstance(arms, dict):
                for arm_name, arm in arms.items():
                    if not isinstance(arm, dict):
                        continue
                    item: dict[str, Any] = {}
                    if "pose" in arm:
                        item["pose"] = arm["pose"]
                    elif "control_pose" in arm:
                        item["control_pose"] = arm["control_pose"]
                    if "gripper" in arm:
                        item["gripper"] = arm["gripper"]
                    if "gripper_command" in arm:
                        item["gripper_command"] = arm["gripper_command"]
                    arms_summary[arm_name] = item
            state_summary = {
                "arms": arms_summary,
                "native_steps": state.get("native_steps"),
                "ended": state.get("ended"),
            }
    raw_cals = snap.get("camera_calibration")
    cameras: dict[str, Any] = {}
    if isinstance(raw_cals, dict):
        for cam_name, entry in raw_cals.items():
            if not isinstance(entry, dict):
                continue
            cameras[cam_name] = {
                "image_size_wh": entry.get("image_size_wh"),
                "image_path": entry.get("image_path"),
                "calibrated": _try_calibration(entry) is not None,
            }
    _emit({
        "ok": True,
        "snapshot_id": snap.get("snapshot_id"),
        "state_version": snap.get("state_version"),
        "tool_name": snap.get("tool_name"),
        "state": state_summary,
        "cameras": cameras,
    })


@dataclass(frozen=True)
class _SheetArgs:
    snapshot_path: Path
    out_path: Path
    crop_tokens: list[str]
    xyz_points: list[tuple[str, np.ndarray]]
    explicit_grid: int | None
    explicit_scale: float | None


def _parse_sheet_args(args: list[str]) -> _SheetArgs:
    args = _split_eq_flags(args, {"--snapshot", "--out", "--grid", "--scale", "--crops", "--xyz"})
    snapshot_path = DEFAULT_SNAPSHOT
    out_path = DEFAULT_SHEET_OUT
    crop_tokens: list[str] = []
    xyz_tokens: list[str] = []
    grid_arg = "auto"
    scale_arg = "auto"

    known_opts = {"--snapshot", "--crops", "--xyz", "--grid", "--scale", "--out"}
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--snapshot":
            if i + 1 >= len(args):
                _fail("--snapshot requires a path")
            snapshot_path = Path(args[i + 1])
            i += 2
        elif tok == "--out":
            if i + 1 >= len(args):
                _fail("--out requires a path")
            out_path = Path(args[i + 1])
            i += 2
        elif tok == "--grid":
            if i + 1 >= len(args):
                _fail("--grid requires auto or an integer")
            grid_arg = args[i + 1]
            i += 2
        elif tok == "--scale":
            if i + 1 >= len(args):
                _fail("--scale requires auto or a positive number")
            scale_arg = args[i + 1]
            i += 2
        elif tok == "--crops":
            i += 1
            start = i
            while i < len(args) and args[i] not in known_opts and not args[i].startswith("--"):
                crop_tokens.append(args[i])
                i += 1
            if i == start:
                _fail("--crops requires at least one cam:x0,y0,x1,y1 spec")
        elif tok == "--xyz":
            i += 1
            start = i
            while i < len(args) and args[i] not in known_opts and not args[i].startswith("--"):
                xyz_tokens.append(args[i])
                i += 1
            if i == start:
                _fail("--xyz requires at least one [label:]x,y,z spec")
        else:
            _fail(f"Unknown argument for sheet: {tok!r}")

    explicit_grid: int | None = None
    if grid_arg != "auto":
        try:
            explicit_grid = int(grid_arg)
        except ValueError:
            _fail(f"Invalid --grid value {grid_arg!r}; expected auto or non-negative integer")
        if explicit_grid < 0:
            _fail(f"--grid must be >= 0, got {explicit_grid}")

    explicit_scale: float | None = None
    if scale_arg != "auto":
        explicit_scale = _parse_float(scale_arg, "--scale")
        if explicit_scale <= 0.0:
            _fail(f"--scale must be > 0, got {explicit_scale}")

    raw_xyz_points = [_parse_xyz_spec(tok, f"p{idx}") for idx, tok in enumerate(xyz_tokens, 1)]
    # Disambiguate duplicate labels so both PNG text and JSON dict retain every point.
    seen_labels: dict[str, int] = {}
    xyz_points: list[tuple[str, np.ndarray]] = []
    for label, xyz in raw_xyz_points:
        count = seen_labels.get(label, 0) + 1
        seen_labels[label] = count
        unique_label = label if count == 1 else f"{label}#{count}"
        while unique_label in seen_labels and count > 1:
            count += 1
            unique_label = f"{label}#{count}"
        seen_labels[unique_label] = max(seen_labels.get(unique_label, 0), 1)
        xyz_points.append((unique_label, xyz))

    return _SheetArgs(
        snapshot_path=snapshot_path,
        out_path=out_path,
        crop_tokens=crop_tokens,
        xyz_points=xyz_points,
        explicit_grid=explicit_grid,
        explicit_scale=explicit_scale,
    )


def _render_crop_panel(
    cam: str,
    entry: dict[str, Any],
    req_box: tuple[int, int, int, int] | None,
    *,
    explicit_scale: float | None,
    header_h: int,
) -> tuple[Image.Image, tuple[int, int, int, int], tuple[int, int], float, float, float]:
    img_path_str = entry.get("image_path")
    if not isinstance(img_path_str, str) or not Path(img_path_str).is_file():
        _fail(f"Image file missing for camera {cam!r}: {img_path_str!r}")
    try:
        with Image.open(img_path_str) as src_raw:
            src = src_raw.convert("RGB")
    except (OSError, ValueError) as exc:
        _fail(f"Cannot read image for camera {cam!r} ({img_path_str!r}): {exc}")
    width, height = src.size
    if req_box is None:
        x0, y0, x1, y1 = 0, 0, width, height
        is_crop = False
    else:
        x0, y0, x1, y1 = req_box
        x0 = max(0, min(width, x0))
        x1 = max(0, min(width, x1))
        y0 = max(0, min(height, y0))
        y1 = max(0, min(height, y1))
        if x1 - x0 < 4 or y1 - y0 < 4:
            _fail(f"Crop {cam}:{req_box} is too small or outside image bounds [0..{width}, 0..{height}]")
        is_crop = not (x0 == 0 and y0 == 0 and x1 == width and y1 == height)

    crop_w, crop_h = x1 - x0, y1 - y0
    span = max(crop_h, crop_w)
    if explicit_scale is not None:
        scale = explicit_scale
    elif is_crop:
        scale = max(1.0, min(6.0, 320.0 / float(span)))
    elif span > 480:
        scale = 480.0 / float(span)
    else:
        scale = 1.0
    out_w = max(8, int(round(crop_w * scale)))
    out_h = max(8, int(round(crop_h * scale)))
    crop_img = src.crop((x0, y0, x1, y1))
    if (out_w, out_h) != (crop_w, crop_h):
        crop_img = crop_img.resize((out_w, out_h), Image.Resampling.BICUBIC)

    panel = Image.new("RGB", (out_w, out_h + header_h), (24, 24, 24))
    panel.paste(crop_img, (0, header_h))
    draw = ImageDraw.Draw(panel)
    title = f"{cam} [{x0}:{x1},{y0}:{y1}]" if is_crop else f"{cam} ({width}x{height})"
    draw.text((4, 3), title, fill=(240, 240, 240))
    return panel, (x0, y0, x1, y1), (width, height), scale, out_w / float(crop_w), out_h / float(crop_h)


def _draw_grid_and_markers(
    panel: Image.Image,
    *,
    crop_box: tuple[int, int, int, int],
    image_size_wh: tuple[int, int],
    sx: float,
    sy: float,
    header_h: int,
    explicit_grid: int | None,
    cal: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    xyz_points: list[tuple[str, np.ndarray]],
) -> tuple[int, dict[str, Any] | None]:
    x0, y0, x1, y1 = crop_box
    width, height = image_size_wh
    out_w = panel.width
    out_h = panel.height - header_h
    draw = ImageDraw.Draw(panel)
    step = _auto_grid_step(max(x1 - x0, y1 - y0)) if explicit_grid is None else explicit_grid
    if step > 0:
        first_x = ((x0 + step - 1) // step) * step
        for x_orig in range(first_x, x1, step):
            x = int(round((x_orig - x0) * sx))
            draw.line([(x, header_h), (x, header_h + out_h - 1)], fill=(255, 230, 0), width=1)
            draw.text((x + 2, header_h + 2), f"x{x_orig}", fill=(255, 230, 0))
        first_y = ((y0 + step - 1) // step) * step
        for y_orig in range(first_y, y1, step):
            y = header_h + int(round((y_orig - y0) * sy))
            draw.line([(0, y), (out_w - 1, y)], fill=(255, 230, 0), width=1)
            draw.text((2, max(header_h, y - 11)), f"y{y_orig}", fill=(255, 230, 0))

    if not xyz_points:
        return step, None
    if cal is None:
        return step, {"calibrated": False}
    k, rot, origin = cal
    cam_proj: dict[str, Any] = {"calibrated": True, "points": {}}
    for p_idx, (label, xyz) in enumerate(xyz_points):
        proj = _project_point(xyz, k, rot, origin, width, height)
        in_crop = False
        if proj["in_front"] and proj["xy"] is not None:
            px_orig, py_orig = proj["xy"]
            in_crop = bool(x0 <= px_orig < x1 and y0 <= py_orig < y1)
            if in_crop:
                px = int(round((px_orig - x0) * sx))
                py = header_h + int(round((py_orig - y0) * sy))
                color = _COLORS[p_idx % len(_COLORS)]
                draw.line([(px - 7, py), (px + 7, py)], fill=color, width=2)
                draw.line([(px, py - 7), (px, py + 7)], fill=color, width=2)
                draw.ellipse([(px - 4, py - 4), (px + 4, py + 4)], outline=color, width=1)
                draw.text((px + 6, max(header_h, py - 10)), label, fill=color)
        proj["in_crop"] = in_crop
        cam_proj["points"][label] = proj
    return step, cam_proj


def _compose_contact_sheet(panels: list[Image.Image], *, sep: int = 4) -> Image.Image:
    total_w = sum(p.width for p in panels) + sep * max(0, len(panels) - 1)
    total_h = max(p.height for p in panels)
    sheet = Image.new("RGB", (total_w, total_h), (16, 16, 16))
    x_cursor = 0
    for panel in panels:
        sheet.paste(panel, (x_cursor, 0))
        x_cursor += panel.width + sep
    return sheet


def _cmd_sheet(args: list[str]) -> None:
    parsed = _parse_sheet_args(args)
    snap = _load_snapshot(parsed.snapshot_path)
    snapshot_id = snap.get("snapshot_id")
    raw_cals = snap.get("camera_calibration")
    if not snapshot_id or not isinstance(raw_cals, dict) or not raw_cals:
        _fail(
            "No active snapshot images in latest_snapshot.json; call capture_scene or a motion tool first.",
            snapshot_id=snapshot_id,
        )

    panel_specs: list[tuple[str, tuple[int, int, int, int] | None]] = []
    if parsed.crop_tokens:
        for tok in parsed.crop_tokens:
            panel_specs.append(_parse_crop_spec(tok))
    else:
        ordered = snap.get("image_cameras")
        cam_names = (
            [c for c in ordered if c in raw_cals]
            if isinstance(ordered, list) and ordered
            else []
        )
        if not cam_names:
            cam_names = list(raw_cals.keys())
        for cam in cam_names:
            panel_specs.append((cam, None))

    rendered_panels: list[Image.Image] = []
    panels_meta: list[dict[str, Any]] = []
    projections_out: dict[str, dict[str, Any]] = {}
    header_h = 18

    for panel_idx, (cam, req_box) in enumerate(panel_specs):
        entry = raw_cals.get(cam)
        if not isinstance(entry, dict):
            _fail(f"Camera {cam!r} is not in latest_snapshot.json", available=list(raw_cals.keys()))
        panel, crop_box, image_size_wh, scale, sx, sy = _render_crop_panel(
            cam, entry, req_box, explicit_scale=parsed.explicit_scale, header_h=header_h,
        )
        cal = _try_calibration(entry)
        step, cam_proj = _draw_grid_and_markers(
            panel,
            crop_box=crop_box,
            image_size_wh=image_size_wh,
            sx=sx,
            sy=sy,
            header_h=header_h,
            explicit_grid=parsed.explicit_grid,
            cal=cal,
            xyz_points=parsed.xyz_points,
        )
        if cam_proj is not None:
            panel_key = cam if cam not in projections_out else f"{cam}#{panel_idx}"
            projections_out[panel_key] = cam_proj
        rendered_panels.append(panel)
        panels_meta.append({
            "index": panel_idx,
            "camera": cam,
            "crop_xyxy": list(crop_box),
            "image_size_wh": list(image_size_wh),
            "grid_step": step,
            "scale": round(scale, 3),
            "calibrated": cal is not None,
        })

    sheet = _compose_contact_sheet(rendered_panels)
    try:
        _save_png_atomic(sheet, parsed.out_path)
    except OSError as exc:
        _fail(f"Failed to write contact sheet {str(parsed.out_path)!r}: {exc}")
    payload: dict[str, Any] = {
        "ok": True,
        "snapshot_id": snapshot_id,
        "output_path": str(parsed.out_path.resolve()),
        "output_size_wh": [sheet.width, sheet.height],
        "panels": panels_meta,
    }
    if parsed.xyz_points:
        payload["projections"] = projections_out
    _emit(payload)


def _cmd_ray(args: list[str]) -> None:
    args = _split_eq_flags(args, {"--snapshot", "--z"})
    snapshot_path = DEFAULT_SNAPSHOT
    cam_pixel_tok: str | None = None
    z_value: float | None = None

    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--snapshot":
            if i + 1 >= len(args):
                _fail("--snapshot requires a path")
            snapshot_path = Path(args[i + 1])
            i += 2
        elif tok == "--z":
            if i + 1 >= len(args):
                _fail("--z requires a numeric world height in metres")
            z_value = _parse_float(args[i + 1], "--z")
            i += 2
        elif tok.startswith("--"):
            _fail(f"Unknown argument for ray: {tok!r}")
        elif cam_pixel_tok is None:
            cam_pixel_tok = tok
            i += 1
        else:
            _fail(f"Unexpected positional argument for ray: {tok!r}")

    if cam_pixel_tok is None or z_value is None:
        _fail("Usage: snap_tools.py ray <camera>:<x>,<y> --z <height_m>")
    if ":" not in cam_pixel_tok:
        _fail(f"Invalid camera:x,y spec {cam_pixel_tok!r}")
    cam, pix_str = cam_pixel_tok.split(":", 1)
    cam = cam.strip()
    parts = pix_str.split(",")
    if len(parts) != 2:
        _fail(f"Invalid pixel coordinate {pix_str!r}; expected x,y")
    x = _parse_float(parts[0].strip(), "x")
    y = _parse_float(parts[1].strip(), "y")

    snap = _load_snapshot(snapshot_path)
    snapshot_id = snap.get("snapshot_id")
    raw_cals = snap.get("camera_calibration")
    if not snapshot_id or not isinstance(raw_cals, dict) or cam not in raw_cals:
        _fail(
            f"Camera {cam!r} is unavailable in active latest_snapshot.json",
            snapshot_id=snapshot_id,
            available=list(raw_cals.keys()) if isinstance(raw_cals, dict) else [],
        )
    entry = raw_cals[cam]
    if not isinstance(entry, dict):
        _fail(f"Invalid calibration entry for camera {cam!r}")
    # Pixel convention matches geometry._pixels_xy: model-facing [x, y] = [col, row]
    # with strict half-open bounds 0.0 <= x < width and 0.0 <= y < height.
    img_size_wh = entry.get("image_size_wh")
    if isinstance(img_size_wh, list) and len(img_size_wh) == 2:
        w, h = float(img_size_wh[0]), float(img_size_wh[1])
        if not (0.0 <= x < w and 0.0 <= y < h):
            _fail(
                f"Pixel [{x}, {y}] is outside [0..{int(w) - 1}, 0..{int(h) - 1}] "
                f"(image_size_wh [{int(w)}, {int(h)}]) for camera {cam!r}"
            )

    try:
        k, rot, origin = _load_calibration(entry)
    except ValueError as exc:
        _fail(f"Camera {cam!r} calibration is invalid: {exc}")

    ray_opt = np.linalg.solve(k, np.array([x, y, 1.0], dtype=np.float64))
    ray_world = rot @ ray_opt
    ray_world = ray_world / float(np.linalg.norm(ray_world))
    if abs(float(ray_world[2])) <= 1e-6:
        _fail(
            f"Camera ray for {cam}:[{x},{y}] is nearly parallel to horizontal plane z={z_value}",
            ray_world=_round_list(ray_world),
        )
    t_param = (z_value - float(origin[2])) / float(ray_world[2])
    point = origin + t_param * ray_world
    optical = rot.T @ (point - origin)
    depth_m = float(optical[2])
    in_front = bool(t_param > 1e-6 and depth_m > 1e-6)
    _emit({
        "ok": True,
        "snapshot_id": snapshot_id,
        "camera": cam,
        "pixel_xy": [round(x, 2), round(y, 2)],
        "plane_z": round(z_value, 5) or 0.0,
        "in_front": in_front,
        "depth_m": round(depth_m, 5) or 0.0,
        "point_xyz": _round_list(point) if in_front else None,
    })


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        _emit({
            "ok": True,
            "usage": [
                "snap_tools.py info [--snapshot PATH]",
                "snap_tools.py sheet [--crops cam:x0,y0,x1,y1 ...] [--xyz [label:]x,y,z ...] [--grid auto|N] [--scale auto|S] [--out PATH]",
                "snap_tools.py ray cam:x,y --z <height_m> [--snapshot PATH]",
            ],
            "note": "Reads sibling latest_snapshot.json automatically. Use MCP locate(method='triangulate') for two-view 3D localization.",
        })
    cmd, rest = args[0], args[1:]
    if cmd == "info":
        _cmd_info(rest)
    elif cmd == "sheet":
        _cmd_sheet(rest)
    elif cmd == "ray":
        _cmd_ray(rest)
    else:
        _fail(f"Unknown subcommand {cmd!r}; expected one of: info, sheet, ray")


if __name__ == "__main__":
    main()
