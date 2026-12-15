"""Unified native episode telemetry recorder (recording.mp4, physics.jsonl, result.json)."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from PIL import Image

from pi_rua.core.contracts import EnvironmentState, EpisodeInfo
from pi_rua.runtime.artifacts.run import write_json_atomic

from .snapshots import CapturedObservation

log = logging.getLogger(__name__)


class _Mp4VideoWriter:
    """H.264 MP4 writer using imageio when available, falling back to host ffmpeg subprocess."""

    def __init__(self, path: Path, *, fps: int = 30) -> None:
        self.path = Path(path)
        self.fps = max(1, int(fps))
        self.size: tuple[int, int] | None = None  # (width, height)
        self._mode: str | None = None
        self._imageio_writer: Any = None
        self._ffmpeg_proc: subprocess.Popen[bytes] | None = None
        self._closed = False
        self._disabled = False
        self._had_error = False

    def _open(self, width: int, height: int) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Prefer imageio.v2 when imageio-ffmpeg is available in the runtime environment.
        # Use macro_block_size=2 so non-multiple-of-16 resolutions (e.g. CALVIN 200x200) keep exact dimensions.
        try:
            import imageio.v2 as imageio  # type: ignore[import-not-found]
            import imageio_ffmpeg  # type: ignore[import-not-found]  # noqa: F401 - verify ffmpeg backend exists

            self._imageio_writer = imageio.get_writer(
                self.path,
                fps=self.fps,
                codec="libx264",
                quality=7,
                macro_block_size=2,
                ffmpeg_log_level="error",
            )
            self._mode = "imageio"
            self.size = (width, height)
            return
        except Exception:
            self._imageio_writer = None

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            self._disabled = True
            log.warning("Neither imageio-ffmpeg nor ffmpeg found; skipping recording.mp4")
            return

        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-movflags",
            "+faststart",
            str(self.path),
        ]
        # Redirect stderr to DEVNULL so ffmpeg can NEVER fill an unread pipe buffer and deadlock.
        self._ffmpeg_proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._mode = "ffmpeg"
        self.size = (width, height)

    def append(self, rgb: np.ndarray) -> bool:
        if self._closed or self._disabled:
            return False
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            return False
        h, w = int(arr.shape[0]), int(arr.shape[1])
        if h <= 0 or w <= 0:
            return False
        if self._mode is None:
            self._open(w, h)
            if self._disabled or self._mode is None:
                return False
        elif self.size is not None and (w, h) != self.size:
            arr = np.ascontiguousarray(Image.fromarray(arr).resize(self.size), dtype=np.uint8)

        if self._mode == "imageio" and self._imageio_writer is not None:
            try:
                self._imageio_writer.append_data(arr)
                return True
            except Exception as exc:
                log.warning("imageio video write failed; disabling video recording: %s", exc)
                self._disabled = True
                self._had_error = True
                return False
        if self._mode == "ffmpeg" and self._ffmpeg_proc is not None and self._ffmpeg_proc.stdin is not None:
            try:
                self._ffmpeg_proc.stdin.write(arr.tobytes())
                return True
            except OSError as exc:
                log.warning("ffmpeg pipe write failed; disabling video recording: %s", exc)
                self._disabled = True
                self._had_error = True
                return False
        return False

    def close(self) -> bool:
        """Finalize MP4 output. Returns True only if encoding exited cleanly with a non-empty file."""
        if self._closed:
            return bool(not self._had_error and self.size is not None and self.path.is_file() and self.path.stat().st_size > 0)
        self._closed = True
        ok = not self._had_error and self._mode is not None

        if self._imageio_writer is not None:
            writer = self._imageio_writer
            self._imageio_writer = None
            try:
                writer.close()
            except Exception as exc:
                log.warning("imageio video close failed: %s", exc)
                ok = False

        if self._ffmpeg_proc is not None:
            proc = self._ffmpeg_proc
            self._ffmpeg_proc = None
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                rc = proc.wait(timeout=30)
                if rc != 0:
                    log.warning("ffmpeg exited with code %d while finalizing %s", rc, self.path)
                    ok = False
            except Exception as exc:
                log.warning("ffmpeg finalization failed: %s", exc)
                ok = False
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    # Best-effort reap after SIGKILL; caller already marked video failed.
                    log.debug("ffmpeg wait after kill failed for %s: %s", self.path, exc)

        if not ok or not self.path.is_file() or self.path.stat().st_size == 0:
            self.path.unlink(missing_ok=True)
            self.size = None
            self._had_error = True
            return False
        return True


class EpisodeTelemetryRecorder:
    """Record native/recording.mp4, native/physics.jsonl ({i, ee, t, f}), and native/result.json."""

    def __init__(
        self,
        native_dir: Path | str,
        *,
        primary_camera: str | None = None,
        frame_every: int = 2,
        fps: int = 30,
        control_frequency_hz: float | None = None,
        metadata: Mapping[str, Any] | None = None,
        max_steps: int | None = None,
        enabled: bool = True,
    ) -> None:
        self.native_dir = Path(native_dir)
        self.primary_camera = primary_camera
        self.frame_every = max(1, int(frame_every))
        self.fps = max(1, int(fps))
        self.control_frequency_hz = float(control_frequency_hz) if control_frequency_hz else None
        self.metadata = dict(metadata or {})
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.enabled = bool(enabled)

        self._lock = threading.RLock()
        self._t0 = time.monotonic()
        self._video: _Mp4VideoWriter | None = None
        self._frames_meta: list[dict[str, Any]] = []
        self._last_video_step = -1
        self._last_obs_rgb: np.ndarray | None = None
        self._last_obs_step = -1
        self._physics_fp: TextIO | None = None
        self._physics_initialized = False
        self._last_physics_step = -1
        self._finished = False
        self._closed = False

    def _ensure_dir_and_physics_file(self) -> None:
        self.native_dir.mkdir(parents=True, exist_ok=True)
        if self._physics_fp is None:
            # Truncate only on the very first open for this episode; subsequent opens append so data is never wiped.
            mode = "a" if self._physics_initialized else "w"
            self._physics_fp = (self.native_dir / "physics.jsonl").open(mode, encoding="utf-8")
            self._physics_initialized = True

    def on_initialize(self, info: EpisodeInfo, observation: CapturedObservation) -> None:
        if not self.enabled or self._closed:
            return
        with self._lock:
            if self.primary_camera is None:
                if info.environment.cameras:
                    self.primary_camera = info.environment.cameras[0].name
                elif observation.cameras:
                    self.primary_camera = next(iter(observation.cameras))
            if self.control_frequency_hz is None:
                self.control_frequency_hz = float(info.environment.control_frequency_hz)
            if self.max_steps is None:
                self.max_steps = int(info.environment.max_episode_steps)
            self._ensure_dir_and_physics_file()
            self.on_capture(observation, force=True)

    def on_capture(self, observation: CapturedObservation, *, force: bool = False) -> None:
        if not self.enabled or self._closed or self._finished:
            return
        with self._lock:
            cam = self.primary_camera
            if cam is None and observation.cameras:
                cam = next(iter(observation.cameras))
                self.primary_camera = cam
            if not cam or cam not in observation.cameras:
                return
            step = int(observation.state.get("native_steps", observation.state_version))
            rgb = np.asarray(observation.cameras[cam].rgb, dtype=np.uint8)
            self._last_obs_rgb = rgb.copy()
            self._last_obs_step = step

            should_write = (
                force
                or self._last_video_step < 0
                or (
                    step != self._last_video_step
                    and (step % self.frame_every == 0 or step - self._last_video_step >= self.frame_every)
                )
            )
            if not should_write:
                return
            self._append_video_frame(rgb, step)

    def _append_video_frame(self, rgb: np.ndarray, step: int) -> None:
        if self._video is None:
            self._video = _Mp4VideoWriter(self.native_dir / "recording.mp4", fps=self.fps)
        if self._video.append(rgb):
            self._last_video_step = step
            self._frames_meta.append(
                {
                    "i": len(self._frames_meta),
                    "t": round(time.monotonic() - self._t0, 3),
                    "step": step,
                }
            )

    def on_step(self, state: EnvironmentState, *, backend: Any = None) -> None:
        if not self.enabled or self._closed or self._finished:
            return
        with self._lock:
            step_i = int(state.native_steps)
            if step_i <= self._last_physics_step:
                return
            self._ensure_dir_and_physics_file()
            physics_fp = self._physics_fp
            if physics_fp is None:
                raise RuntimeError("Physics telemetry file handle was not initialized")

            ee: list[float] | None = None
            if state.arms:
                first_arm = next(iter(state.arms.values()))
                ee = [round(float(v), 5) for v in first_arm.control_pose.position]

            hz = self.control_frequency_hz or 20.0
            sim_t = round(float(step_i) / hz, 5)
            contact_f = 0.0

            sample_fn = getattr(backend, "sample_physics", None) if backend is not None else None
            if callable(sample_fn):
                try:
                    extra = sample_fn()
                    if isinstance(extra, Mapping):
                        if "ee" in extra and extra["ee"] is not None:
                            ee = [round(float(v), 5) for v in extra["ee"]]
                        if "t" in extra and extra["t"] is not None:
                            sim_t = round(float(extra["t"]), 5)
                        if "f" in extra and extra["f"] is not None:
                            contact_f = round(float(extra["f"]), 3)
                except Exception as exc:
                    log.debug("backend.sample_physics() failed at step %d: %s", step_i, exc)

            record: dict[str, Any] = {"i": step_i}
            if ee is not None:
                record["ee"] = ee
            record["t"] = sim_t
            record["f"] = contact_f
            physics_fp.write(json.dumps(record, separators=(",", ":")) + "\n")
            physics_fp.flush()
            self._last_physics_step = step_i

    def on_finish(self, outcome: Mapping[str, Any], *, info: EpisodeInfo | None = None) -> None:
        if not self.enabled or self._finished:
            return
        with self._lock:
            self.native_dir.mkdir(parents=True, exist_ok=True)
            if not self._physics_initialized:
                self._ensure_dir_and_physics_file()

            # Isolate video finalization so encoder failures can NEVER prevent physics.jsonl flush or result.json write.
            video_size: list[int] | None = None
            try:
                if not self._closed and self._last_obs_rgb is not None and self._last_obs_step != self._last_video_step:
                    self._append_video_frame(self._last_obs_rgb, max(0, self._last_obs_step))
                if self._video is not None:
                    raw_size = self._video.size
                    if self._video.close() and raw_size is not None:
                        video_size = [int(raw_size[0]), int(raw_size[1])]
                if self._frames_meta and video_size is not None:
                    with (self.native_dir / "frames.jsonl").open("w", encoding="utf-8") as fh:
                        for row in self._frames_meta:
                            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
            except Exception as exc:
                log.warning("Failed to finalize episode video recording: %s", exc, exc_info=True)

            if self._physics_fp is not None:
                try:
                    self._physics_fp.flush()
                    self._physics_fp.close()
                finally:
                    self._physics_fp = None

            task_success = bool(outcome.get("task_success", outcome.get("success", False)))
            raw_native_steps = outcome.get("native_steps")
            steps_used = (
                int(raw_native_steps)
                if raw_native_steps is not None
                else max(0, self._last_physics_step)
            )
            payload: dict[str, Any] = {
                **dict(outcome),
                "task": self.metadata.get("task_id") or outcome.get("task") or (info.task if info is not None else None),
                "seed": self.metadata.get("seed", outcome.get("seed", 0)),
                "success": task_success,
                "task_success": task_success,
                "outcome": str(outcome.get("reason") or outcome.get("outcome") or "finished"),
                "steps_used": steps_used,
                "max_steps": self.max_steps if self.max_steps is not None else self.metadata.get("max_steps"),
                "wall_time_s": round(time.monotonic() - self._t0, 2),
            }
            if video_size is not None:
                payload["video_size"] = video_size
            write_json_atomic(self.native_dir / "result.json", payload)
            self._finished = True

    def close(self) -> None:
        if not self.enabled or self._closed:
            return
        with self._lock:
            self._closed = True
            if self._video is not None:
                try:
                    self._video.close()
                except Exception as exc:
                    # Best-effort video finalization during teardown.
                    log.debug("Failed to close video writer during telemetry cleanup: %s", exc)
            if self._physics_fp is not None:
                try:
                    self._physics_fp.flush()
                    self._physics_fp.close()
                except (OSError, ValueError) as exc:
                    # Best-effort physics log close during teardown.
                    log.debug("Failed to flush/close physics log during telemetry cleanup: %s", exc)
                self._physics_fp = None


__all__ = ["EpisodeTelemetryRecorder"]
