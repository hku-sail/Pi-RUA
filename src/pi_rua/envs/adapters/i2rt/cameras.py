"""Serial-bound RGB acquisition and SDK-verified pinhole rectification."""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np


def intrinsics_dict(i):
    return dict(
        width=i.width,
        height=i.height,
        fx=i.fx,
        fy=i.fy,
        cx=i.ppx,
        cy=i.ppy,
        distortion_model=str(i.model),
        coeffs=list(i.coeffs),
    )


def rectification_map(rs, intrinsics):
    """Invert the SDK's actual raw-pixel → pinhole ray mapping numerically.

    This deliberately does not reinterpret inverse Brown coefficients as OpenCV
    forward Brown coefficients. A dense SDK ray LUT is computed once per profile.
    Invalid border pixels are masked; no extrapolated ray is accepted.
    """
    import cv2
    from scipy.ndimage import map_coordinates

    h, w = intrinsics.height, intrinsics.width
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    rays = np.asarray(
        [
            rs.rs2_deproject_pixel_to_point(intrinsics, [float(x), float(y)], 1.0)
            for y, x in zip(yy.ravel(), xx.ravel(), strict=True)
        ],
        dtype=np.float32,
    ).reshape(h, w, 3)
    forward_x = rays[..., 0] * intrinsics.fx + intrinsics.ppx
    forward_y = rays[..., 1] * intrinsics.fy + intrinsics.ppy
    mx, my = xx.copy(), yy.copy()
    for _ in range(20):
        px = map_coordinates(forward_x, [my, mx], order=1, mode="nearest", prefilter=False)
        py = map_coordinates(forward_y, [my, mx], order=1, mode="nearest", prefilter=False)
        mx += xx - px
        my += yy - py
    px = map_coordinates(forward_x, [my, mx], order=1, mode="nearest", prefilter=False)
    py = map_coordinates(forward_y, [my, mx], order=1, mode="nearest", prefilter=False)
    valid = (mx >= 0) & (mx < w - 1) & (my >= 0) & (my < h - 1) & (np.hypot(px - xx, py - yy) < 0.03)
    # Independent floating-point SDK ray checks, away from only integer LUT samples.
    errors = []
    for row in range(7, h, 37):
        for col in range(11, w, 41):
            if valid[row, col]:
                ray = rs.rs2_deproject_pixel_to_point(intrinsics, [float(mx[row, col]), float(my[row, col])], 1.0)
                errors.append(
                    float(
                        np.hypot(
                            ray[0] * intrinsics.fx + intrinsics.ppx - col, ray[1] * intrinsics.fy + intrinsics.ppy - row
                        )
                    )
                )
    if not errors or max(errors) > 0.05 or valid.mean() < 0.5:
        raise ValueError("SDK rectification validation failed")
    k = np.array([[intrinsics.fx, 0, intrinsics.ppx], [0, intrinsics.fy, intrinsics.ppy], [0, 0, 1]])
    return dict(
        map_x=mx.astype(np.float32),
        map_y=my.astype(np.float32),
        valid=valid,
        K=k,
        check={
            "method": "SDK_deprojection_LUT_inverse",
            "sdk_ray_error_max_px": max(errors),
            "check_count": len(errors),
            "valid_fraction": float(valid.mean()),
            "resampling": int(cv2.INTER_LINEAR),
        },
    )


def rectify(rgb, mapping):
    import cv2

    out = cv2.remap(rgb, mapping["map_x"], mapping["map_y"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    out[~mapping["valid"]] = 0
    return out


class CameraRig:
    def __init__(self, cameras, *, width=640, height=480, fps=30):
        self.cameras, self.width, self.height, self.fps = cameras, width, height, fps
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.frames = {name: deque(maxlen=12) for name in cameras}
        self.info, self.stats, self.errors, self.threads = {}, {}, {}, []

    def __enter__(self):
        for name, serial in self.cameras.items():
            thread = threading.Thread(target=self._worker, args=(name, serial), daemon=True)
            self.threads.append(thread)
            thread.start()
        try:
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline:
                self.check()
                with self.lock:
                    if all(self.frames.values()):
                        return self
                time.sleep(0.05)
            raise TimeoutError("Three camera streams did not become ready")
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def check(self):
        with self.lock:
            if self.errors:
                raise RuntimeError(str(self.errors))

    def _worker(self, name, serial):
        import pyrealsense2 as rs

        pipe = None
        try:
            context = rs.context()
            matching = [d for d in context.query_devices() if d.get_info(rs.camera_info.serial_number) == serial]
            if len(matching) != 1:
                raise ValueError(f"Expected one device with serial {serial}")
            device = matching[0]
            usb = device.get_info(rs.camera_info.usb_type_descriptor)
            if not usb.startswith("3"):
                raise ValueError(f"{serial}: USB {usb}, require USB 3 for this profile")
            pipe = rs.pipeline(context)
            config = rs.config()
            config.enable_device(serial)
            config.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)
            profile = pipe.start(config)
            intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            metadata = dict(
                serial=serial,
                model=device.get_info(rs.camera_info.name),
                usb=usb,
                firmware=device.get_info(rs.camera_info.firmware_version),
                intrinsics=intrinsics_dict(intr),
                fps=self.fps,
                stream="color",
                format="rgb8",
            )
            count, dropped, previous = 0, 0, None
            first = last = None
            gaps = deque(maxlen=30000)
            for _ in range(30):
                if self.stop.is_set():
                    return
                pipe.wait_for_frames(5000)
            while not self.stop.is_set():
                frame = pipe.wait_for_frames(5000).get_color_frame()
                received = time.monotonic()
                if not frame:
                    raise RuntimeError("Missing color frame")
                number = frame.get_frame_number()
                if previous is not None:
                    if number <= previous:
                        raise RuntimeError("Frame counter stalled or reset")
                    dropped += max(0, number - previous - 1)
                    if last is None:
                        raise RuntimeError("Missing prior frame receipt time")
                    gaps.append(received - last)
                previous, last = number, received
                first = received if first is None else first
                count += 1
                item = dict(
                    rgb=np.asanyarray(frame.get_data()).copy(),
                    frame_number=number,
                    device_timestamp_ms=frame.get_timestamp(),
                    timestamp_domain=str(frame.get_frame_timestamp_domain()),
                    received_monotonic_s=received,
                    received_unix_s=time.time(),
                )
                with self.lock:
                    self.info[name] = metadata
                    self.frames[name].append(item)
                    self.stats[name] = dict(
                        frames=count,
                        frame_number_gaps=dropped,
                        duration_s=received - first,
                        effective_fps=(count - 1) / (received - first) if received > first else 0,
                        max_receive_gap_s=max(gaps, default=0),
                        last_received_monotonic_s=received,
                    )
        except Exception as error:
            with self.lock:
                self.errors[name] = repr(error)
        finally:
            if pipe is not None:
                try:
                    pipe.stop()
                except RuntimeError:
                    pass

    def bundle(self, *, after=0.0, timeout=5.0, max_skew_s=0.04):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.check()
            with self.lock:
                if all(self.frames.values()):
                    target = min(q[-1]["received_monotonic_s"] for q in self.frames.values())
                    values = {
                        name: min(q, key=lambda f: abs(f["received_monotonic_s"] - target))
                        for name, q in self.frames.items()
                    }
                    times = [f["received_monotonic_s"] for f in values.values()]
                    if (
                        min(times) > after
                        and max(times) - min(times) <= max_skew_s
                        and time.monotonic() - min(times) < 0.25
                    ):
                        return values
            time.sleep(0.005)
        raise TimeoutError("Could not obtain fresh three-camera bundle within receipt-skew bound")

    def report(self):
        with self.lock:
            return {
                "devices": dict(self.info),
                "streams": {k: dict(v) for k, v in self.stats.items()},
                "errors": dict(self.errors),
                "depth_enabled": False,
                "timing_note": "Host receipt timestamps; no hardware synchronization or exposure-time guarantee",
            }

    def __exit__(self, *_):
        self.stop.set()
        for t in self.threads:
            t.join(timeout=7)
        if any(t.is_alive() for t in self.threads):
            raise RuntimeError("Camera acquisition did not shut down")
