"""RUA service attached to an already enabled controller; never opens CAN itself."""

import argparse
import json
import os
import signal
import threading
from pathlib import Path
from types import SimpleNamespace

from pi_rua.envs.adapters.i2rt.control import ControllerClient
from pi_rua.envs.adapters.i2rt.live_backend import I2rtLiveBackend
from pi_rua.envs.adapters.i2rt.live_source import ControllerCaptureSource
from pi_rua.envs.adapters.i2rt.server import make_service, router_for
from pi_rua.runtime.transport.hosting import HttpServer, create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station-config", type=Path, required=True)
    parser.add_argument("--controller-socket", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--mode", choices=["commissioning", "manipulation"], default="commissioning")
    parser.add_argument("--port", type=int, default=18762)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    scope = json.loads(os.environ.get("I2RT_RUN_SCOPE", "{}"))
    controller = ControllerClient(args.controller_socket, scope=scope)
    backend = I2rtLiveBackend(
        args.station_config,
        SimpleNamespace(mode="controller_capture"),
        controller,
        mode=args.mode,
        episode_id=f"{args.output.parent.name}-{args.output.name}",
        heartbeat=not bool(scope),
    )
    if scope:
        from pi_rua.envs.adapters.i2rt.remote_capture import RemoteCaptureSource

        backend.source = RemoteCaptureSource(os.environ["I2RT_CAMERA_URL"], os.environ["I2RT_CAMERA_TOKEN"])
    else:
        backend.source = ControllerCaptureSource(backend.config, controller, backend.geometry, backend.candidate)
    server, service = None, None
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    try:
        service = make_service(backend, args.output, args.task)
        server = HttpServer(create_app(router_for(service)), host="127.0.0.1", port=args.port)
        server.start_background()
        print(
            json.dumps(dict(ready=True, env_url=f"http://127.0.0.1:{server.server_port}", mode="live_" + args.mode)),
            flush=True,
        )
        while not stop.wait(0.5):
            if backend._heartbeat_error:
                raise RuntimeError(backend._heartbeat_error)
    finally:
        if server:
            server.stop()
        if service:
            service.close()
        else:
            backend.close()


if __name__ == "__main__":
    main()
