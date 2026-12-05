"""Explicitly started prepared i2rt preview service. Default source is recorded."""

import argparse
import json
import signal
import threading
from pathlib import Path

from fastapi import Request

from pi_rua.core.contracts import EpisodeInfo, RequestRejected
from pi_rua.envs.adapters.i2rt.backend import I2rtPreviewBackend
from pi_rua.envs.adapters.i2rt.planning import PlanningRequest
from pi_rua.envs.adapters.i2rt.sources import RecordedSource, SupportedCaptureSource
from pi_rua.envs.services.environment.routes import Envelope, build_router
from pi_rua.envs.services.environment.service import EnvironmentService, ServiceError
from pi_rua.runtime.artifacts.store import ArtifactStore
from pi_rua.runtime.transport.hosting import HttpServer, create_app


class I2rtService(EnvironmentService):
    backend: I2rtPreviewBackend

    def planning(self, identity, request):
        with self._motion_lock:
            self._begin(identity)
            try:
                result = self.backend.plan(request)
                result["artifact"] = self.artifacts.put_json(result)
            except (RequestRejected, ValueError) as exc:
                self._fail(identity, exc, "not_started")
                raise RequestRejected(str(exc)) from exc
            except Exception as exc:
                self._fail(identity, exc, "not_started")
                raise ServiceError(
                    "planning_failed",
                    "Offline planning failed; no hardware execution occurred",
                    status=500,
                    execution_status="not_started",
                ) from exc
            self._complete(identity, result)
            return result


def make_service(backend, output, task="Inspect the saved scene and preview a candidate path without motion"):
    live = backend.description.metadata.get("mode") in ("live_commissioning", "live_manipulation")
    if live:
        # EpisodeInfo/EnvironmentService copy the description. Refresh real limits BEFORE freezing it.
        backend.read_state()
    info = EpisodeInfo(
        episode_id=backend.episode_id,
        task=task,
        integration="i2rt",
        environment=backend.description,
        capabilities=["capture", "preview", "planning"] + (["motion"] if live else []),
        metadata=dict(mode=backend.description.metadata["mode"], motion_enabled=live, instruction=task, seed=0),
    )
    service = I2rtService(backend, info, ArtifactStore(output))
    try:
        service.initialize()
    except BaseException:
        service.close(reason="initialization_failed")
        raise
    return service


def router_for(service):
    router = build_router(service)

    @router.get("/state")
    def current_state(request: Request):
        # Read-only observation of measured controller state, serialized with physical commands.
        request.state.environment_service = service
        if request.headers.get("X-Episode-ID", service.info().episode_id) != service.info().episode_id:
            raise RequestRejected("Episode header mismatch")
        with service._motion_lock:
            return service.backend.read_state().model_dump(mode="json")

    @router.post("/planning")
    def planning(body: Envelope[PlanningRequest], request: Request):
        request.state.environment_service = service
        if request.headers.get("X-Episode-ID", service.info().episode_id) != service.info().episode_id:
            raise RequestRejected("Episode header mismatch")
        return service.planning(body.identity, body.payload)

    return router


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station-config", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--recorded-capture", type=Path)
    source.add_argument(
        "--supported-arms-disable-feedback",
        action="store_true",
        help="Explicit live mode: removes torque; both arms must be reliably supported",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--task", default="Inspect the scene and preview a candidate path; do not move the robot")
    parser.add_argument("--host", choices=["127.0.0.1"], default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18762)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.recorded_capture:
        source = RecordedSource(args.recorded_capture)
    else:
        source = SupportedCaptureSource(
            json.loads(args.station_config.read_text()),
            args.station_config.resolve().parent,
            args.output / "captures",
            supported_arms=True,
        )
    backend = I2rtPreviewBackend(args.station_config, source, episode_id=args.run_id)
    service = make_service(backend, args.output, args.task)
    server = None
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    try:
        server = HttpServer(create_app(router_for(service)), host=args.host, port=args.port)
        server.start_background()
        print(
            json.dumps(
                dict(
                    env_url=f"http://{args.host}:{server.server_port}",
                    integration="i2rt",
                    mode="preview_only",
                    source=source.mode,
                    motion_enabled=False,
                )
            ),
            flush=True,
        )
        while not stop.wait(0.5):
            pass
    finally:
        if server:
            server.stop()
        service.close()


if __name__ == "__main__":
    main()
