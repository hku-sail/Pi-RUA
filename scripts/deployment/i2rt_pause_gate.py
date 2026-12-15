"""Host proxy admission gate; controller heartbeat and camera service never pause.

A pause is acknowledged only after all admitted HTTP requests have drained.
Queued actions are rejected, not replayed. Resume requires a new observation
and a subsequent model request before another action is admitted.
"""

import json
import threading
import time
from pathlib import Path


class PauseGate:
    def __init__(self, directory):
        self.root = Path(directory)
        self.lock = threading.RLock()
        self.active = 0
        self.epoch = 0
        self.paused = False
        self.notice = None
        self.need_capture = False
        self.need_model = False
        self.recovery = False
        self.closed = threading.Event()
        self.worker = threading.Thread(target=self.watch, daemon=True)
        self.worker.start()

    def refresh(self):
        path = self.root / "panel-command.json"
        if not path.exists():
            return
        command = json.loads(path.read_text())
        epoch = int(command["epoch"])
        if epoch > self.epoch:
            was_paused = self.paused
            self.epoch, self.paused = epoch, command["pause"]
            if was_paused and not self.paused:
                self.need_capture = self.need_model = True
                self.notice = (
                    "Operator resumed this episode. Discard pre-pause actions; capture_scene again, inspect fresh images and state, then replan. "
                    + ("Updated task: " + command["instruction"] if command.get("instruction") else "Task unchanged.")
                )

    def publish(self):
        admitted = max(0, self.active - int(self.recovery))
        value = dict(
            epoch=self.epoch,
            status=("pausing" if admitted else "paused") if self.paused else "running",
            active_requests=admitted,
            parked_model_requests=int(self.recovery),
            observed_monotonic_s=time.monotonic(),
        )
        temp = self.root / "panel-gate.json.new"
        temp.write_text(json.dumps(value))
        temp.replace(self.root / "panel-gate.json")

    def watch(self):
        while not self.closed.wait(0.1):
            with self.lock:
                try:
                    self.refresh()
                    self.publish()
                except Exception:
                    # Fail closed; never admit motion after corrupt/missing control state.
                    self.paused = True

    def enter(self, *, model, method, path):
        with self.lock:
            self.refresh()
            if self.recovery and not model:
                return "Provider recovery pending; action not submitted. Wait for operator retry."
            if self.paused:
                return (
                    "wait" if model else "Episode paused by operator; action not submitted. Wait for operator resume."
                )
            if not model and method == "POST":
                if self.notice:
                    notice, self.notice = self.notice, None
                    return notice
                if path in ("/steps", "/finish") and (self.need_capture or self.need_model):
                    return "Resume requires capture_scene and model review of new observation before executing or finishing."
            self.active += 1
            return None

    def leave(self, *, method, path, success):
        with self.lock:
            if method == "POST" and path == "/captures" and success and not self.paused:
                self.need_capture = False
            if path in ("/responses", "/v1/responses") and success and not self.paused and not self.need_capture:
                self.need_model = False
            self.active -= 1
            self.publish()

    def set_recovery(self, waiting):
        with self.lock:
            self.recovery = waiting
            self.need_capture = self.need_model = True
            self.notice = "Provider interrupted. Discard old action plans; capture_scene again, inspect fresh images and state, then replan. Do not repeat already completed actions."

    def close(self):
        self.closed.set()
        self.worker.join(2)
