"""Local controller transport and bounded execution policy; no SDK import."""

import math
import time

import httpx
import numpy as np

from pi_rua.core.contracts import RequestRejected


def motion_profile(mode):
    """Deployment trajectory caps; native PEAR protection limits remain independent."""
    if mode not in ("commissioning", "manipulation"):
        raise ValueError("Invalid motion profile mode")
    scale = 5 if mode == "manipulation" else 1
    return dict(velocity=0.1 * scale, acceleration=0.2 * scale, jerk=1.0 * scale)


class ControllerClient:
    def __init__(self, socket_path, *, scope=None):
        self.scope = scope or {}
        self.client = httpx.Client(transport=httpx.HTTPTransport(uds=str(socket_path)), timeout=3, trust_env=False)

    def call(self, operation, **payload):
        response = self.client.post(
            f"http://controller/{operation}",
            json={**self.scope, **payload},
            timeout=240 if operation in ("execute", "enable", "disable", "home", "home-preview", "home-confirm") else 3,
        )
        response.raise_for_status()
        value = response.json()
        if not value.get("ok"):
            if value.get("execution_uncertain"):
                raise RuntimeError("Controller may have executed: " + value.get("error", "Unknown execution"))
            raise RequestRejected(value.get("error", "Controller rejected request"))
        return value["result"]

    def state(self):
        return self.call("state")

    def stop(self):
        return self.call("stop")

    def close(self):
        self.client.close()


def checked_feedback(state, *, max_age=0.25, require_ready=False):
    if state.get("fault") or state.get("stopped"):
        raise RequestRejected("Controller fault or stop is latched")
    if require_ready and (state.get("status") != "READY" or not state.get("arrival", {}).get("settled")):
        raise RequestRejected("Controller is not in settled HOLD")
    now = time.monotonic()
    if set(state.get("arms", {})) != {"left", "right"}:
        raise RequestRejected("Both measured arms are required")
    for arm in state["arms"].values():
        age = now - float(arm["sampled_monotonic_s"])
        q, v = np.asarray(arm["position"]), np.asarray(arm["velocity"])
        if not 0 <= age <= max_age or q.shape != (7,) or v.shape != (7,) or not np.isfinite(np.r_[q, v]).all():
            raise RequestRejected("Invalid or stale controller feedback")
        if not -0.02 <= q[-1] <= 1.02:
            raise RequestRejected("Gripper feedback outside calibrated range")
    return state


def joint_sequence(start, target, *, velocity=0.1, acceleration=0.2, jerk=1.0, dt=0.02):
    """Rest-to-rest seven-coordinate path for each arm, same clock and zero endpoint velocity."""
    if not all(math.isfinite(x) and x > 0 for x in (velocity, acceleration, jerk, dt)):
        raise RequestRejected("Trajectory caps and period must be positive and finite")
    a = np.asarray([start[n] for n in ("left", "right")], float)
    b = np.asarray([target[n] for n in ("left", "right")], float)
    if a.shape != (2, 7) or b.shape != (2, 7) or not np.isfinite(np.r_[a.ravel(), b.ravel()]).all():
        raise RequestRejected("Expected both finite seven-coordinate targets")
    delta = b - a
    vmax = np.array([velocity] * 6 + [min(velocity, 0.1)])
    # Gripper coordinates retain their original caps even when arm motion is faster.
    amax = np.array([acceleration] * 6 + [min(acceleration, 0.2)])
    jmax = np.array([jerk] * 6 + [min(jerk, 1.0)])
    duration = max(
        dt,
        float(np.max(1.875 * abs(delta) / vmax)),
        math.sqrt(float(np.max(5.774 * abs(delta) / amax))),
        float(np.max(60 * abs(delta) / jmax)) ** (1 / 3),
    )
    steps = math.ceil(duration / dt)
    if steps * dt > 180:
        raise RequestRejected("Trajectory exceeds bounded duration")
    u = np.linspace(0, 1, steps + 1)
    blend = 10 * u**3 - 15 * u**4 + 6 * u**5
    rows = (a[None] + blend[:, None, None] * delta[None]).reshape(-1, 14)
    return rows.tolist(), 1 / dt


def joint_chunks(start, target, *, velocity=0.1, acceleration=0.2, jerk=1.0, dt=0.02):
    """PEAR accepts <=1000 rows per chunk; stop smoothly at each intermediate waypoint."""
    a = np.asarray([start[n] for n in ("left", "right")], float)
    b = np.asarray([target[n] for n in ("left", "right")], float)
    if a.shape != (2, 7) or b.shape != (2, 7) or not np.isfinite(np.r_[a.ravel(), b.ravel()]).all():
        raise RequestRejected("Expected finite joint coordinates")
    count = max(1, math.ceil(float(abs(b - a).max()) / 0.8))
    if count > 20:
        raise RequestRejected("Trajectory has too many bounded segments")
    chunks, previous = [], start
    for i in range(1, count + 1):
        waypoint = a + (b - a) * (i / count)
        next_target = {n: waypoint[j].tolist() for j, n in enumerate(("left", "right"))}
        rows, rate = joint_sequence(
            previous, next_target, velocity=velocity, acceleration=acceleration, jerk=jerk, dt=dt
        )
        if len(rows) > 1000:
            raise RequestRejected("Native trajectory chunk exceeds PEAR row limit")
        chunks.append((rows, rate))
        previous = next_target
    if sum(len(rows) / rate + 15 for rows, rate in chunks) + 30 > 210:
        raise RequestRejected("Trajectory exceeds per-request deadline; preview shorter waypoints")
    return chunks


class ExecutionPolicy:
    """Joint limits and explicit execution mode; optional diagnostic envelope, never a collision model."""

    def __init__(self, lower, upper, *, max_excursion=None, allow_gripper=False, mode="commissioning"):
        if mode not in ("commissioning", "manipulation"):
            raise ValueError("Invalid controller mode")
        if mode == "manipulation" and max_excursion is not None:
            raise ValueError("Manipulation has no startup excursion bound; omit max_excursion")
        if mode == "commissioning":
            max_excursion = 0.15 if max_excursion is None else max_excursion
            if not 0 < max_excursion <= 0.5:
                raise ValueError("Commissioning excursion must be in (0, 0.5] rad")
        self.mode = mode
        self.lower, self.upper = np.asarray(lower), np.asarray(upper)
        if self.lower.shape != (2, 7) or self.upper.shape != (2, 7):
            raise ValueError("Expected two arms' seven-coordinate limits")
        if not np.isfinite(np.r_[self.lower.ravel(), self.upper.ravel()]).all() or np.any(self.lower >= self.upper):
            raise ValueError("Invalid controller limits")
        self.max_excursion, self.allow_gripper = max_excursion, allow_gripper
        self.anchor = None

    def bind(self, state):
        checked_feedback(state, require_ready=True)
        self.anchor = np.asarray([state["arms"][n]["position"] for n in ("left", "right")], float)

    def validate(self, state, targets):
        checked_feedback(state, require_ready=True)
        if set(targets) != {"left", "right"} or self.anchor is None:
            raise RequestRejected("Invalid target arms or unbound commissioning envelope")
        q = np.asarray([targets[n] for n in ("left", "right")], float)
        current = np.asarray([state["arms"][n]["position"] for n in ("left", "right")], float)
        if q.shape != (2, 7) or not np.isfinite(q).all() or np.any(q < self.lower) or np.any(q > self.upper):
            raise RequestRejected("Target violates controller limits")
        if self.max_excursion is not None and np.any(abs(q[:, :6] - self.anchor[:, :6]) > self.max_excursion):
            raise RequestRejected("Target leaves fixed commissioning envelope")
        # Both arms share one 14-coordinate trajectory and clock. Feedback drift in
        # a held arm is not a reason to reject an otherwise valid motion request.
        if not self.allow_gripper and np.any(
            abs(q[:, 6] - np.asarray([state["targets"][n][6] for n in ("left", "right")])) > 1e-6
        ):
            raise RequestRejected("Gripper execution not enabled for this commissioning session")
        changed_gripper = any(abs(q[i, 6] - state["targets"][n][6]) > 1e-6 for i, n in enumerate(("left", "right")))
        # A pose-holding gripper primitive may have tiny IK/feedback noise, but not a requested displacement.
        if changed_gripper and np.max(abs(q[:, :6] - current[:, :6])) > 0.002:
            raise RequestRejected("Use separate arm motion and gripper operations")
        for i, n in enumerate(("left", "right")):
            if abs(q[i, 6] - state["targets"][n][6]) > 1e-6 and q[i, 6] not in (0.0, 1.0):
                raise RequestRejected("Commissioning gripper changes must be open/close endpoints")
        return q
