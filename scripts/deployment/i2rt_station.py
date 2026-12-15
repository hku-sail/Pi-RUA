"""One-shot supervised station launch. No process enables hardware unless --enable-hardware is supplied."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import httpx

from pi_rua.envs.adapters.i2rt.backend import I2rtPreviewBackend
from pi_rua.envs.adapters.i2rt.control import ControllerClient
from pi_rua.envs.adapters.i2rt.results import run_summary


def validate_station(args, source):
    manifest = json.loads((source.parent / "manifest.json").read_text())
    for name, digest in manifest["source_sha256"].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Release source changed: " + name)
    task = args.task_file.read_text()
    if not task.strip() or len(task) > 50000:
        raise ValueError("Provide a bounded nonempty commissioning task")
    geometry_check = I2rtPreviewBackend(args.station_config, SimpleNamespace(mode="recorded"), episode_id="preflight")
    if geometry_check.config["profile"] != dict(width=848, height=480, fps=30):
        raise ValueError("This commissioning deployment requires 848x480@30")
    if args.mode == "manipulation" and geometry_check.kinematics.tcp is None:
        raise ValueError("Full manipulation requires grasp TCP")
    if geometry_check.kinematics.tcp:
        tcp = geometry_check.kinematics.tcp
        if tcp["controller_config_sha256"] != hashlib.sha256(args.controller_config.read_bytes()).hexdigest():
            raise ValueError("TCP/controller configuration provenance mismatch")
        for name, digest in tcp["sdk_xml_sha256"].items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
                raise ValueError("TCP model dependency changed: " + name)
    if geometry_check.control_contract is None:
        raise ValueError("Station requires a pinned control contract")
    geometry_check.control_contract.check_controller_config(args.controller_config)
    contract_path = args.station_config.parent / geometry_check.config["control_contract"]["path"]
    geometry_check.close()
    return task, contract_path


def terminate_children(processes, streams):
    # Stop the agent and service before the controller. Controller shutdown removes torque.
    for child in reversed(processes):
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
    for stream in streams:
        stream.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", type=Path, required=True)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--pear-python", type=Path, required=True)
    p.add_argument("--controller-config", type=Path, required=True)
    p.add_argument("--station-config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task-file", type=Path, required=True)
    p.add_argument("--mode", choices=["commissioning", "manipulation"], default="manipulation")
    p.add_argument(
        "--enable-hardware",
        action="store_true",
        help="Enables both arms into HOLD; shutdown removes torque and needs support",
    )
    p.add_argument("--allow-gripper", action="store_true")
    p.add_argument("--max-excursion", type=float)
    p.add_argument("--port", type=int, default=18762)
    p.add_argument(
        "--no-model",
        action="store_true",
        help="Run full capture/session preflight then stop, with zero model API calls",
    )
    args = p.parse_args()
    source = args.release.resolve()
    task, contract_path = validate_station(args, source)
    env = dict(os.environ, PYTHONPATH=str(source / "src"), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    base = [
        str(args.pear_python),
        str(source / "scripts/deployment/i2rt_controller.py"),
        "--config",
        str(args.controller_config),
        "--mode",
        args.mode,
        "--contract",
        str(contract_path),
    ]
    if args.max_excursion is not None:
        base += ["--max-excursion", str(args.max_excursion)]
    subprocess.run(base + ["--inspect"], env=env, check=True)
    if not args.enable_hardware:
        print(
            json.dumps(
                dict(
                    preflight_only=True,
                    mode=args.mode,
                    task_file=str(args.task_file),
                    hardware_enabled=False,
                    next_step="Run this same command with --enable-hardware during supervised acceptance",
                )
            )
        )
        return
    if not args.no_model and not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("Load the existing host DeepSeek environment before enabling hardware")
    args.output.mkdir(parents=True, exist_ok=False)
    runtime_socket = args.output.resolve() / "controller.sock"
    processes, streams = [], []
    interrupted = False

    def interrupt(*_):
        nonlocal interrupted
        interrupted = True
        # Controller stop bypasses the service motion lock and in-flight model request.
        if runtime_socket.exists():
            try:
                client = ControllerClient(runtime_socket)
                client.stop()
                client.close()
            except Exception as exc:
                print(json.dumps(dict(stop_request_failed=str(exc))), flush=True)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)

    def launch(command, log):
        stream = (args.output / log).open("w")
        streams.append(stream)
        child = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
        processes.append(child)
        return child

    def wait_for(check, child, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if interrupted or child.poll() is not None:
                raise RuntimeError("Station startup interrupted or child exited; inspect logs")
            try:
                if check():
                    return
            except (OSError, httpx.HTTPError, ValueError, RuntimeError):
                pass
            time.sleep(0.2)
        raise TimeoutError("Station startup deadline exceeded")

    try:
        command = base + [
            "--serve-hardware",
            "--socket",
            str(runtime_socket),
            "--output",
            str(args.output / "controller"),
        ]
        if args.allow_gripper:
            command += ["--allow-gripper"]
        controller = launch(command, "controller.log")

        def controller_ready():
            client = ControllerClient(runtime_socket)
            try:
                return client.state().get("status") == "READY"
            finally:
                client.close()

        wait_for(controller_ready, controller, 90)
        python = str(args.runtime / ".venv/bin/python")
        service = launch(
            [
                python,
                "-m",
                "pi_rua.envs.adapters.i2rt.live_server",
                "--station-config",
                str(args.station_config),
                "--controller-socket",
                str(runtime_socket),
                "--output",
                str(args.output / "service"),
                "--task",
                task,
                "--mode",
                args.mode,
                "--port",
                str(args.port),
            ],
            "service.log",
        )
        url = f"http://127.0.0.1:{args.port}"

        def service_ready():
            with httpx.Client(trust_env=False, timeout=1) as client:
                response = client.get(url + "/info")
                return response.is_success and response.json().get("episode_id") == f"{args.output.name}-service"

        wait_for(service_ready, service, 120)
        command = [
            python,
            str(source / "scripts/deployment/i2rt_agent_sandbox.py"),
            "--release",
            str(source),
            "--runtime",
            str(args.runtime),
            "--env-url",
            url,
            "--controller-socket",
            str(runtime_socket),
            "--task-file",
            str(args.task_file),
            "--output",
            str(args.output / "agent"),
            "--mode",
            args.mode,
        ]
        if args.no_model:
            command += ["--dry-run"]
        agent = launch(command, "agent-host.log")
        while agent.poll() is None:
            if interrupted or controller.poll() is not None or service.poll() is not None:
                raise RuntimeError("Station interrupted or a required service exited")
            time.sleep(0.2)
        summary = run_summary(args.output, agent_exit_code=agent.returncode)
        (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        if agent.returncode:
            raise RuntimeError("Agent failed; see summary.json. Physical actions will not be retried")
        if summary["execution_blocked"]:
            raise SystemExit(2)
    finally:
        interrupt()
        terminate_children(processes, streams)


if __name__ == "__main__":
    main()
