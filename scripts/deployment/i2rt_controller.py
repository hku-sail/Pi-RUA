"""PEAR-backed controller bridge. --inspect never opens hardware; --serve-hardware enables and holds both arms."""

import argparse
import fcntl
import hashlib
import http.server
import json
import os
import signal
import socketserver
import threading
import time
from pathlib import Path

from pi_rua.envs.adapters.i2rt.control import ExecutionPolicy, checked_feedback, joint_chunks, motion_profile
from pi_rua.envs.adapters.i2rt.control_contract import ControlContract


def json_value(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(type(value).__name__)


def check_motion_profile(arms, mode):
    for name, arm in arms.items():
        for cap, requested in motion_profile(mode).items():
            if any(float(limit) < requested for limit in getattr(arm.limits, cap)[:6]):
                raise ValueError(f"{name}: trajectory {cap} exceeds native protection limit")


def load_robot(path):
    frozen = json.loads(Path(path).read_text())
    pins = frozen.get("rua_dependency_sha256")
    if not pins:
        raise RuntimeError("Controller requires frozen PEAR/SDK source hashes")
    for name, digest in pins.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Controller dependency changed: {name}")
    from omegaconf import OmegaConf
    from pear.deploy.station.control.robot import ActionMode
    from pear.deploy.station.control.robots.yam.hardware.startup import StartupChecks
    from pear.deploy.station.control.robots.yam.robot import YAMRobot

    config = OmegaConf.load(path)
    # Bind by immutable adapter identity, not interface numbers after USB replug.
    inventory = StartupChecks.can_interfaces()
    for name, arm in config.robot.arms.items():
        matches = [channel for channel, facts in inventory.items() if facts.get("serial") == arm.adapter_serial]
        if len(matches) != 1:
            raise RuntimeError(f"{name}: expected exactly one configured CAN adapter")
        arm.channel = matches[0]
        if any(float(x) != 0 for x in arm.joint_offsets):
            raise RuntimeError("Nonzero PEAR joint offsets require explicit RUA geometry reconciliation")
    robot = YAMRobot(config, action_mode=ActionMode.CARTESIAN)
    robot.robot_config.require_commissioned()
    StartupChecks.verify_sdk_revision()  # metadata only; no CAN traffic
    return robot


def _validate_targets(self, body):
    import copy

    state = checked_feedback(self.state(), require_ready=True)
    targets = body.get("targets_sequence", [body.get("targets")])
    if not isinstance(targets, list) or not 1 <= len(targets) <= 200:
        raise ValueError("Validate requires 1..200 targets")
    predicted = copy.deepcopy(state)
    chunk_count, duration = 0, 0.0
    for target in targets:
        self.policy.validate(predicted, target)
        native = predicted["native_targets"]
        chunks = self.trajectory(
            {n: predicted["arms"][n]["position"][:6] + [native[n][6]] for n in ("left", "right")},
            {n: target[n][:6] + [native[n][6]] for n in ("left", "right")},
        )
        chunk_count += len(chunks)
        duration += sum(len(r) / hz for r, hz in chunks)
        # Only an offline prediction: never exposed as measured robot feedback.
        for n in ("left", "right"):
            predicted["arms"][n]["position"] = list(target[n])
            predicted["targets"][n] = list(target[n])
    return dict(
        valid=True,
        collision_checked=False,
        scope="joint_limits_and_" + self.policy.mode,
        trajectory_chunks=chunk_count,
        trajectory_duration_s=duration,
        trajectory_limits=dict(self.motion, dt=max(0.02, self.robot.control_period_s)),
        control_contract_sha256=self.contract.sha256 if self.contract else None,
    )


class Bridge:
    def __init__(self, robot, policy, log, contract=None):
        self.robot, self.policy, self.log = robot, policy, log
        self.contract = contract
        self.motion = motion_profile(policy.mode)
        self.check_contract_policy()
        self.lock, self.log_lock = threading.Lock(), threading.Lock()
        self.stopped, self.last_lease = False, time.monotonic()
        self.requests = set()
        self.gripper_intent = {}
        self.stop_lock = threading.Lock()
        self.stop_complete = False

    def check_contract_policy(self):
        if self.contract:
            if self.motion != self.contract.value["trajectory_profiles"][self.policy.mode]:
                raise ValueError("Controller trajectory caps differ from pinned contract")
            for i, n in enumerate(("left", "right")):
                a = self.contract.value["arms"][n]
                if self.policy.lower[i].tolist() != a["lower"] or self.policy.upper[i].tolist() != a["upper"]:
                    raise ValueError("Controller policy differs from pinned contract bounds")
            if max(0.02, self.robot.control_period_s) != self.contract.value["sample_dt"]:
                raise ValueError("Controller sample period differs from pinned contract")

    def trajectory(self, start, target):
        return joint_chunks(start, target, **self.motion, dt=max(0.02, self.robot.control_period_s))

    def record(self, event, **data):
        with self.log_lock:
            with self.log.open("a") as stream:
                stream.write(
                    json.dumps(
                        dict(
                            time=time.time(),
                            monotonic_s=time.monotonic(),
                            event=event,
                            run_id=getattr(self, "run_id", None),
                            **data,
                        ),
                        default=json_value,
                        allow_nan=False,
                    )
                    + "\n"
                )

    def state(self):
        raw = self.robot.status(with_snapshot=True)
        # PEAR ArmState.feedback keeps tuple vectors; JSON transports turn them into lists.
        # Normalize at the native boundary without mutating the robot's own snapshot.
        state = dict(raw)
        state["arms"] = {
            n: dict(arm, position=list(arm["position"]), velocity=list(arm["velocity"]))
            for n, arm in raw.get("arms", {}).items()
        }
        if "targets" in state:
            native_targets = {n: list(q) for n, q in state["targets"].items()}
            state["targets"] = {n: q[:6] + [self.gripper_intent.get(n, q[6])] for n, q in native_targets.items()}
            state["native_targets"] = native_targets
        return dict(
            state,
            stopped=self.stopped,
            controller_session=self.robot.session_id,
            allow_gripper=self.policy.allow_gripper,
            max_excursion_rad=self.policy.max_excursion,
            execution_mode=self.policy.mode,
            trajectory_limits=dict(self.motion, dt=max(0.02, self.robot.control_period_s)),
            collision_checked=False,
            control_contract_sha256=self.contract.sha256 if self.contract else None,
        )

    def stop(self, reason):
        with self.stop_lock:
            self.stopped = True  # latch before braking, independent of the execution lock
            if not self.stop_complete:
                self.robot.stop()
                self.stop_complete = True
                self.record("stop", reason=reason, state=self.state())
        return dict(stopped=True, torque_policy="brake_to_hold; explicit shutdown removes torque")

    def call(self, operation, body):
        if operation in ("validate", "execute") and self.contract:
            self.contract.check_peer(body)
            self.check_contract_policy()
        if operation == "state":
            return self.state()
        if operation == "heartbeat":
            self.last_lease = time.monotonic()
            return dict(stopped=self.stopped)
        if operation == "stop":
            return self.stop("operator_or_client")
        if operation == "validate":
            return _validate_targets(self, body)
        if operation != "execute":
            raise ValueError("Unknown controller operation")
        if not self.lock.acquire(blocking=False):
            raise ValueError("Controller already executing")
        dispatched = False
        try:
            request_id = body["request_id"]
            if not isinstance(request_id, str) or not request_id or request_id in self.requests:
                raise ValueError("Invalid or duplicate execution request; never replay")
            state = checked_feedback(self.state(), require_ready=True)
            if body["session"] != state["controller_session"] or body["generation"] != state["generation"]:
                raise ValueError("Controller session or generation changed")
            self.policy.validate(state, body["targets"])
            native = state["native_targets"]
            arm_targets = {n: body["targets"][n][:6] + [native[n][6]] for n in ("left", "right")}
            chunks = self.trajectory(
                {n: state["arms"][n]["position"][:6] + [native[n][6]] for n in ("left", "right")},
                arm_targets,
            )
            observation = self.robot.observe()
            if observation["control_snapshot"]["generation"] != state["generation"] or self.stopped:
                raise ValueError("State changed before dispatch")
            self.requests.add(request_id)
            self.record(
                "dispatch",
                request_id=request_id,
                targets=body["targets"],
                before=state,
                samples=sum(len(rows) for rows, _ in chunks),
                chunks=len(chunks),
            )
            dispatched = True
            self.record(
                "trajectory", request_id=request_id, segments=[dict(positions=rows, rate_hz=hz) for rows, hz in chunks]
            )
            chunk_results = []
            for rows, rate in chunks:
                if self.stopped:
                    raise RuntimeError("Stopped between trajectory segments")
                result = self.robot.execute(
                    dict(type="joint_positions", positions=rows, rate_hz=rate),
                    reference_observation=observation,
                    timeout_s=len(rows) / rate + 15,
                ).to_record()
                chunk_results.append(result)
                if result["status"] != "completed":
                    break
                if result.get("settled") is not True:
                    raise RuntimeError("Native trajectory chunk did not settle")
                observation = self.robot.observe()
            result = dict(result, trajectory_chunks=chunk_results)
            # PEAR's endpoint operation detects contact; a joint sequence must not push through a grasped object.
            gripper_results = {}
            if result["status"] == "completed" and not self.stopped:
                for n in ("left", "right"):
                    requested = body["targets"][n][6]
                    if abs(requested - state["targets"][n][6]) <= 1e-6:
                        continue
                    gripper_reference = self.robot.observe()
                    if self.stopped:
                        raise RuntimeError("Stopped before gripper operation")
                    result = self.robot.execute(
                        dict(type="gripper", side=n, command="open" if requested == 1 else "close"),
                        reference_observation=gripper_reference,
                        timeout_s=15,
                    ).to_record()
                    gripper_results[n] = result
                    if result["status"] != "completed":
                        break
                    if result.get("settled") is not True:
                        raise RuntimeError("Native gripper operation did not settle")
                    self.gripper_intent[n] = requested
            result = dict(result, gripper_results=gripper_results)
            if result["status"] == "completed" and result.get("settled") is not True:
                raise RuntimeError("Native completion is not a settled arrival")
            self.record("result", request_id=request_id, result=result, after=self.state())
            if result["status"] != "completed":
                self.stop("execution_failed")
            return result
        except BaseException as exc:
            if dispatched:
                self.stop("exception_after_dispatch")
            self.record("rejected_or_failed", request_id=body.get("request_id"), dispatched=dispatched, error=repr(exc))
            raise
        finally:
            self.lock.release()


class UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--contract", type=Path, required=True, help="Private pinned station control contract")
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--serve-hardware", action="store_true")
    p.add_argument("--socket", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--allow-gripper", action="store_true")
    p.add_argument("--max-excursion", type=float)
    p.add_argument("--mode", choices=["commissioning", "manipulation"], default="commissioning")
    p.add_argument("--managed", action="store_true", help="Serve OFF; enable only through operator API")
    args = p.parse_args()
    if args.inspect == args.serve_hardware:
        p.error("Choose --inspect or --serve-hardware")
    robot = load_robot(args.config)
    arms = robot.robot_config.arms
    contract = ControlContract.load(args.contract)
    contract.check_controller_config(args.config)
    check_motion_profile(arms, args.mode)
    policy = ExecutionPolicy(
        [arms[n].limits.lower_bounds for n in ("left", "right")],
        [arms[n].limits.upper_bounds for n in ("left", "right")],
        max_excursion=args.max_excursion,
        mode=args.mode,
        allow_gripper=args.allow_gripper,
    )
    if args.inspect:
        print(
            json.dumps(
                dict(
                    config_valid=True,
                    execution_mode=args.mode,
                    trajectory_limits=dict(motion_profile(args.mode), dt=max(0.02, robot.control_period_s)),
                    max_excursion_rad=policy.max_excursion,
                    hardware_opened=False,
                    config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                    control_contract_sha256=contract.sha256,
                    arms={
                        n: dict(channel=a.channel, adapter_serial=a.adapter_serial, joint_offsets=a.joint_offsets)
                        for n, a in arms.items()
                    },
                )
            )
        )
        return
    if args.socket is None or args.output is None:
        p.error("Hardware serve requires --socket and new --output")
    # Shared across all socket paths and both CLI/panel entrypoints for this hardware configuration.
    owner = Path(args.config).resolve().with_suffix(".owner.lock").open("a")
    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.socket.exists():
        raise RuntimeError("Controller socket exists; refuse replacing an owner")
    args.socket.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    stop = threading.Event()
    if args.managed:
        from pi_rua.envs.adapters.i2rt.managed import managed_bridge

        bridge = managed_bridge(Bridge)(robot, policy, args.output / "control.jsonl", contract)
    else:
        bridge = Bridge(robot, policy, args.output / "control.jsonl", contract)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = {}
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65536:
                    raise ValueError("Invalid request size")
                body = json.loads(self.rfile.read(length))
                result = bridge.call(self.path.strip("/"), body)
                response = dict(ok=True, result=result)
            except Exception as exc:
                uncertain = (
                    self.path == "/execute" and isinstance(body, dict) and body.get("request_id") in bridge.requests
                )
                response = dict(ok=False, error=str(exc), execution_uncertain=uncertain)
            payload = json.dumps(response, default=json_value, allow_nan=False).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                # The operation has already run. Never replay it on a lost acknowledgement.
                bridge.record("client_disconnected", operation=self.path, request_id=body.get("request_id"))

    # Socket and signal hooks are ready before opening any driver.
    server = UnixServer(str(args.socket), Handler)
    os.chmod(args.socket, 0o600)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    try:
        if not args.managed:
            robot.open()  # documented enable-and-hold boundary; no homing or gripper calibration
            robot.wait_settled(15)
            policy.bind(bridge.state())
        bridge.last_lease = time.monotonic() + 55  # first client may need to import/start; 60 s initial HOLD grace
        threading.Thread(target=server.serve_forever, daemon=True).start()
        bridge.record("ready", state=bridge.state())
        print(json.dumps(dict(ready=True, socket=str(args.socket))), flush=True)
        while not stop.wait(0.05):
            bridge.record("feedback", state=bridge.state())
            if (
                not bridge.stopped
                and bridge.state().get("status") != "OFF"
                and time.monotonic() - bridge.last_lease > 5
            ):
                bridge.stop("client_lease_expired")
    finally:
        # Closing the SDK removes torque; the operator launch procedure requires support.
        robot.close()
        server.server_close()
        args.socket.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
