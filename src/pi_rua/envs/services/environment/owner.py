"""Keep native graphics and physics resources on their creation thread."""
from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from pi_rua.core.contracts import (
    ActionCommand,
    EnvironmentDescription,
    EnvironmentState,
    JointCommand,
    NativeCommand,
    PoseCommand,
    StepReceipt,
)

from .snapshots import CapturedObservation


class OwnedAdapter:
    """Serialize all native backend calls onto the single thread that created it."""

    def __init__(self, factory: Callable[[], Any]) -> None:
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="environment-owner")
        self._lock = threading.Lock()
        self.closed = False
        try:
            self.backend: Any = self.pool.submit(lambda: factory()).result()
            self.description: EnvironmentDescription = self.backend.description
        except BaseException:
            self.pool.shutdown()
            raise

    def _call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            if self.closed:
                raise RuntimeError("OwnedAdapter is closed")
            future = self.pool.submit(fn, *args, **kwargs)
        return future.result()

    def read_state(self) -> EnvironmentState:
        return self._call(self.backend.read_state)

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        return self._call(self.backend.step_pose, command)

    def step_joints(self, command: JointCommand) -> StepReceipt:
        return self._call(self.backend.step_joints, command)

    def step_native(self, command: NativeCommand) -> StepReceipt:
        return self._call(self.backend.step_native, command)

    def validate_commands(self, commands: list[ActionCommand], mode: str) -> None:
        self._call(self.backend.validate_commands, commands, mode)

    def preview_joints(self, commands: list[JointCommand]) -> dict[str, Any]:
        return self._call(self.backend.preview_joints, commands)

    def capture(
        self,
        cameras: list[str] | None = None,
        *,
        high_resolution: bool = False,
    ) -> CapturedObservation:
        return self._call(self.backend.capture, cameras, high_resolution=high_resolution)

    def finish(self, reason: str, status: str | None = None) -> dict[str, Any]:
        return self._call(self.backend.finish, reason, status)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self.backend, name)
        if not callable(attr):
            return attr
        return lambda *args, **kwargs: self._call(attr, *args, **kwargs)

    def close(self) -> None:
        with self._lock:
            if self.closed:
                return
            self.closed = True
            future = self.pool.submit(self.backend.close)
        try:
            future.result()
        finally:
            self.pool.shutdown()
