"""One camera owner; bounded recording queues and independent encoder threads."""

import base64
import io
import json
import queue
import shutil
import threading
import time
from pathlib import Path

from PIL import Image

CAMERAS = ("head", "left_wrist", "right_wrist")


class Recorder:
    def __init__(self, output, min_free_bytes, *, not_before=None):
        self.not_before = not_before
        self.output = Path(output)
        self.output.mkdir()
        self.min_free_bytes = min_free_bytes
        self.queue = queue.Queue(maxsize=90)
        self.error, self.dropped = None, 0
        self.frame_gaps = {}
        self.closed = False
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def put(self, name, frame):
        if self.closed or (self.not_before is not None and frame["received_monotonic_s"] < self.not_before):
            return
        try:
            self.queue.put_nowait((name, frame))
        except queue.Full:
            self.dropped += 1
            self.error = "Recording queue overflow"

    def _work(self):
        import cv2

        writers, counts, previous = {}, {}, {}
        try:
            with (self.output / "frames.jsonl").open("w") as index:
                while True:
                    item = self.queue.get()
                    if item is None:
                        break
                    name, frame = item
                    if name in previous:
                        old = previous[name]
                        self.frame_gaps[name] = self.frame_gaps.get(name, 0) + max(
                            0, frame["frame_number"] - old["frame_number"] - 1
                        )
                        if frame["received_monotonic_s"] - old["received_monotonic_s"] > 0.25:
                            self.error = "Camera receipt gap exceeds 250 ms"
                    previous[name] = frame
                    if shutil.disk_usage(self.output).free < self.min_free_bytes:
                        raise RuntimeError("Recording minimum free space reached")
                    if name not in writers:
                        h, w = frame["rgb"].shape[:2]
                        writer = cv2.VideoWriter(
                            str(self.output / (name + ".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h)
                        )
                        if not writer.isOpened():
                            raise RuntimeError("Video encoder unavailable")
                        writers[name], counts[name] = writer, 0
                    writers[name].write(cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2BGR))
                    row = {k: v for k, v in frame.items() if k != "rgb"}
                    row.update(camera=name, video_frame_index=counts[name])
                    index.write(json.dumps(row) + "\n")
                    index.flush()
                    counts[name] += 1
        except Exception as exc:
            self.error = str(exc)
        finally:
            for writer in writers.values():
                writer.release()
            (self.output / "recording.json").write_text(
                json.dumps(
                    dict(counts=counts, error=self.error, dropped=self.dropped, camera_frame_gaps=self.frame_gaps)
                )
            )

    def close(self):
        self.closed = True
        if self.thread.is_alive():
            try:
                self.queue.put(None, timeout=10)
            except queue.Full:
                self.error = "Encoder did not drain"
            self.thread.join(timeout=20)
        if self.thread.is_alive():
            raise RuntimeError("Recording encoder has not closed")


class Media:
    def __init__(self, source, minimum_free_gb=5):
        self.source = source
        self.minimum_free = int(minimum_free_gb * 1024**3)
        self.lock, self.capture_lock = threading.RLock(), threading.RLock()
        self.latest, self.seen = {}, {}
        self.recorder = None
        self.error = None
        self.shutdown = threading.Event()
        self.thread = None

    def start(self):
        with self.capture_lock:
            if self.thread and self.thread.is_alive():
                return
            if self.thread:
                if self.recorder:
                    raise ValueError("Finish recording before reconnecting failed cameras")
                self.source.close()
            self.shutdown.clear()
            self.error = None
            self.latest, self.seen = {}, {}
            self.source.ensure_rig()
            self.thread = threading.Thread(target=self._pump, daemon=True)
            self.thread.start()

    def _pump(self):
        try:
            while not self.shutdown.wait(0.008):
                rig = self.source.rig
                rig.check()
                with rig.lock:
                    frames = {n: list(q) for n, q in rig.frames.items()}
                for name, rows in frames.items():
                    for frame in rows:
                        if frame["frame_number"] <= self.seen.get(name, -1):
                            continue
                        self.seen[name] = frame["frame_number"]
                        with self.lock:
                            self.latest[name] = frame
                            if self.recorder:
                                self.recorder.put(name, frame)
        except Exception as exc:
            self.error = str(exc)

    def jpeg(self, name):
        with self.lock:
            frame = self.latest.get(name)
        if frame is None or time.monotonic() - frame["received_monotonic_s"] > 0.5:
            raise ValueError("Camera frame unavailable or stale")
        output = io.BytesIO()
        Image.fromarray(frame["rgb"]).save(output, format="JPEG", quality=80)
        return output.getvalue()

    def capture(self):
        with self.capture_lock:
            if not self.thread or not self.thread.is_alive():
                raise ValueError("Cameras disconnected; connect before capture")
            metadata, images = self.source.read()
        encoded = {}
        for name, rgb in images.items():
            output = io.BytesIO()
            Image.fromarray(rgb).save(output, format="PNG")
            encoded[name] = base64.b64encode(output.getvalue()).decode()
        return dict(metadata=metadata, images=encoded)

    def record(self, run, *, not_before=None):
        with self.capture_lock:
            self.start()
            if self.error:
                raise RuntimeError(self.error)
            if shutil.disk_usage(run).free < self.minimum_free:
                raise ValueError("Insufficient recording space; user cleanup required")
            with self.lock:
                if self.recorder:
                    raise ValueError("Recording already active")
                self.recorder = Recorder(Path(run) / "video", self.minimum_free, not_before=not_before)

    def disconnect(self):
        """Release RealSense pipelines; never touch motors or implicitly end a recording."""
        with self.capture_lock:
            with self.lock:
                if self.recorder:
                    raise ValueError("Finish recording before disconnecting cameras")
            self.shutdown.set()
            if self.thread:
                self.thread.join(5)
                if self.thread.is_alive():
                    raise RuntimeError("Camera distributor has not stopped")
            self.source.close()
            with self.lock:
                self.thread = None
                self.latest, self.seen = {}, {}
                self.error = None
            return self.status()

    def finish(self):
        with self.lock:
            recorder, self.recorder = self.recorder, None
        if recorder:
            recorder.close()
            return dict(error=recorder.error, dropped=recorder.dropped, camera_frame_gaps=recorder.frame_gaps)
        return None

    def status(self):
        with self.lock:
            stale = [
                name for name, frame in self.latest.items() if time.monotonic() - frame["received_monotonic_s"] > 0.25
            ]
            recording_error = self.recorder.error if self.recorder else None
            if self.recorder and stale:
                recording_error = "Stale camera frames: " + ", ".join(stale)
            return dict(
                online=bool(self.thread and self.thread.is_alive()),
                error=self.error,
                recording=bool(self.recorder),
                recording_error=recording_error,
                cameras={
                    n: dict(frame_number=f["frame_number"], age_s=time.monotonic() - f["received_monotonic_s"])
                    for n, f in self.latest.items()
                },
            )

    def close(self):
        self.shutdown.set()
        if self.thread:
            self.thread.join(5)
        self.finish()
        self.source.close()
