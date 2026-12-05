"""Shared Isaac Kit main-thread execution marshaling and HTTP serving helpers."""

from __future__ import annotations

import signal
import threading
from collections.abc import Callable
from concurrent.futures import Future
from queue import Empty, Queue
from typing import Any, TypeVar

T = TypeVar("T")


class MainThreadExecutor:
    """Dispatch native simulator calls onto the main thread that owns Isaac Kit."""

    def __init__(self, *, require_main_thread: bool = True) -> None:
        if require_main_thread and threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Isaac native ownership must be established on the main thread")
        self.owner: int = threading.get_ident()
        self.queue: Queue[tuple[Future[Any], Callable[[], Any]]] = Queue()
        self.lock = threading.Lock()
        self.closed: bool = False

    def run(self, operation: Callable[[], T]) -> T:
        future: Future[T] | None = None
        with self.lock:
            if self.closed:
                raise RuntimeError("Native executor is closed")
            own_thread = threading.get_ident() == self.owner
            if not own_thread:
                future = Future()
                self.queue.put((future, operation))
        if own_thread:
            return operation()
        if future is None:
            raise RuntimeError("Failed to schedule native executor task")
        return future.result()

    def pump(self, timeout: float = 0.05) -> None:
        if threading.get_ident() != self.owner:
            raise RuntimeError("Only the native owner may pump Isaac work")
        try:
            future, operation = self.queue.get(timeout=timeout)
        except Empty:
            return
        if future.set_running_or_notify_cancel():
            try:
                future.set_result(operation())
            except BaseException as error:  # noqa: BLE001 - preserve native thread failures for caller
                future.set_exception(error)

    def close(self) -> None:
        with self.lock:
            self.closed = True
            while True:
                try:
                    future, _ = self.queue.get_nowait()
                except Empty:
                    break
                if not future.done():
                    future.set_exception(RuntimeError("Native executor stopped before execution"))


class MainThreadBackendProxy:
    """Marshal all EnvironmentBackend calls onto an Isaac MainThreadExecutor."""

    def __init__(self, backend: Any, executor: MainThreadExecutor | None = None) -> None:
        self.backend = backend
        self.description = backend.description
        self.executor = executor if executor is not None else MainThreadExecutor()

    def pump(self, timeout: float = 0.05) -> None:
        self.executor.pump(timeout=timeout)

    def _call(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        return self.executor.run(lambda: fn(*args, **kwargs))

    def read_state(self) -> Any:
        return self._call(self.backend.read_state)

    def step_pose(self, command: Any) -> Any:
        return self._call(self.backend.step_pose, command)

    def step_joints(self, command: Any) -> Any:
        return self._call(self.backend.step_joints, command)

    def step_native(self, command: Any) -> Any:
        return self._call(self.backend.step_native, command)

    def validate_commands(self, commands: Any, mode: str) -> Any:
        return self._call(self.backend.validate_commands, commands, mode)

    def solve_goal_region(self, request: Any) -> Any:
        return self._call(self.backend.solve_goal_region, request)

    def preview_joints(self, commands: Any) -> Any:
        return self._call(self.backend.preview_joints, commands)

    def capture(self, cameras: Any = None, *, high_resolution: bool = False) -> Any:
        return self._call(self.backend.capture, cameras, high_resolution=high_resolution)

    def finish(self, reason: str, status: str | None = None) -> Any:
        return self._call(self.backend.finish, reason, status)

    def close(self) -> Any:
        return self._call(self.backend.close)

    def sample_physics(self) -> Any:
        sampler = getattr(self.backend, "sample_physics", None)
        if not callable(sampler):
            return None
        return self._call(sampler)

    def episode_identity(self) -> Any:
        return self._call(self.backend.episode_identity)


def serve_on_main_thread(
    service: Any,
    executor: MainThreadExecutor,
    *,
    host: str,
    port: int,
    is_app_running: Callable[[], bool] | None = None,
    service_name: str = "Isaac",
    close_in_worker_thread: bool = False,
    pump_timeout: float = 0.05,
) -> None:
    """Serve an EnvironmentService on a worker thread while pumping native work on the main thread."""
    from pi_rua.envs.services.environment.routes import build_router
    from pi_rua.runtime.transport.hosting import HttpServer, create_app

    server = HttpServer(create_app(build_router(service)), host=host, port=port)
    finished = threading.Event()
    errors: list[BaseException] = []

    def run_http() -> None:
        try:
            server.start()
        except BaseException as error:  # noqa: BLE001 - report host startup failure cleanly
            errors.append(error)
        finally:
            finished.set()

    on_main = threading.current_thread() is threading.main_thread()
    previous_handlers: dict[int, Any] = {}
    if on_main:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[sig] = signal.signal(sig, lambda *_args: server.request_stop())

    thread = threading.Thread(target=run_http, name=f"{service_name.lower()}-http", daemon=True)
    thread.start()
    try:
        while not finished.is_set() and (is_app_running is None or is_app_running()):
            executor.pump(timeout=pump_timeout)
    finally:
        server.request_stop()
        # Keep the main-thread native queue alive until active HTTP handlers drain.
        while not finished.is_set():
            executor.pump(timeout=pump_timeout)
        thread.join()
        try:
            if close_in_worker_thread:
                closed: Future[None] = Future()

                def _close_service() -> None:
                    try:
                        service.close()
                        closed.set_result(None)
                    except BaseException as error:  # noqa: BLE001 - propagate cleanup failures
                        closed.set_exception(error)

                closer = threading.Thread(target=_close_service, name=f"{service_name.lower()}-shutdown")
                closer.start()
                while closer.is_alive():
                    executor.pump(timeout=pump_timeout)
                closer.join()
                closed.result()
            else:
                service.close()
        finally:
            try:
                server.stop()
            finally:
                for sig, handler in previous_handlers.items():
                    signal.signal(sig, handler)

    if errors:
        raise RuntimeError(f"{service_name} HTTP service failed") from errors[0]


__all__ = [
    "MainThreadBackendProxy",
    "MainThreadExecutor",
    "serve_on_main_thread",
]
