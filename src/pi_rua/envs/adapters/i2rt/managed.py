"""Operator-only lifecycle for the existing bridge; never imported by model tools."""

import copy
import threading
import time
import uuid
from typing import Any

from .control import checked_feedback


def _enable(self, body):
    if self.robot.status().get("status") != "OFF":
        raise ValueError("Already enabled; do not replay")
    before_epoch = self.epoch
    self.robot.open()
    self.robot.wait_settled(15)
    with self.meta:
        if self.epoch != before_epoch:
            self.robot.stop()
            raise ValueError("Enable interrupted by stop")
        self.stopped = self.stop_complete = False
        self.gripper_intent.clear()
        self.policy.bind(self.state())
        self.last_lease = time.monotonic()
    self.record("enabled", state=self.state())
    return self.state()


def _disable(self, body):
    if self.run_id:
        raise ValueError("Finish task before disabling")
    self.stop("disable")
    self.robot.close()
    self.record("disabled")
    return self.state()


def _reset_stop(self, body):
    if not self.stop_lock.acquire(blocking=False):
        raise ValueError("Braking is still in progress")
    try:
        with self.meta:
            if self.run_id:
                raise ValueError("Task must finish before reset")
            state = self.state()
            checked_feedback(dict(state, stopped=False), require_ready=True)
            self.stopped = self.stop_complete = False
            self.epoch += 1
    finally:
        self.stop_lock.release()
    self.record("stop_reset", state=self.state())
    return self.state()


def _begin_run(self, body):
    with self.meta:
        checked_feedback(self.state(), require_ready=True)
        if self.run_id:
            raise ValueError("Task already owns controller")
        self.epoch += 1
        self.run_id, self.token = body["run_id"], uuid.uuid4().hex
        self.plan = None
    self.record("run_started")
    return dict(run_id=self.run_id, control_epoch=self.epoch, run_token=self.token)


def _end_run(self, body):
    if body.get("run_id") != self.run_id:
        raise ValueError("Task ownership mismatch")
    self.stop("run_ended")
    self.record("run_ended")
    self.run_id = None
    return self.state()


def _home_preview(self, body):
    if self.run_id:
        raise ValueError("Finish task before Home")
    side = body.get("side")
    if side not in ("left", "right", "both"):
        raise ValueError("Choose left, right or both")
    opens = body.get("opens_grippers", False)
    if not isinstance(opens, bool):
        raise ValueError("opens_grippers must be boolean")
    state = checked_feedback(self.state(), require_ready=True)
    epoch = self.epoch
    selected = ["left", "right"] if side == "both" else [side]
    observation = self.robot.observe()
    goals = {}
    for arm in selected:
        pear_plan, _ = self.robot.planner.plan_home(self.robot, observation, arm, opens_grippers=False, timeout_s=15)
        offset = 0 if arm == "left" else 7
        goals[arm] = list(pear_plan["goal_targets"][offset : offset + 6])
    fresh = checked_feedback(self.state(), require_ready=True)
    if (fresh["controller_session"], fresh["generation"]) != (
        state["controller_session"],
        state["generation"],
    ):
        raise ValueError("Home state changed during planning")
    state = fresh
    predicted = copy.deepcopy(state)
    steps, segments = [], []
    for kind, arm in [("move", n) for n in selected] + ([("open", n) for n in selected] if opens else []):
        target = self.hold_targets(predicted)
        if kind == "move":
            target[arm][:6] = goals[arm]
        else:
            target[arm][6] = 1.0
        self.policy.validate(predicted, target)
        native = predicted["native_targets"]
        start = {n: list(predicted["arms"][n]["position"][:6]) + [native[n][6]] for n in target}
        end = {n: target[n][:6] + [native[n][6]] for n in target}
        chunks = self.trajectory(start, end)
        step_segments = [dict(positions=rows, rate_hz=hz) for rows, hz in chunks]
        steps.append(dict(kind=kind, side=arm, goal=goals[arm] if kind == "move" else 1.0))
        segments.extend(step_segments)
        for n in target:
            predicted["arms"][n]["position"] = list(target[n])
            predicted["targets"][n] = list(target[n])
    review = dict(
        plan_id=uuid.uuid4().hex,
        side=side,
        active_sides=selected,
        control_epoch=epoch,
        controller_session=state["controller_session"],
        generation=state["generation"],
        start=self.hold_targets(state),
        targets=predicted["targets"],
        steps=steps,
        expires_monotonic_s=time.monotonic() + 60,
        opens_grippers=opens,
        gripper_timing="after_all_home" if opens else "preserve",
        collision_checked=False,
        segments=segments,
        duration_s=sum(len(r["positions"]) / r["rate_hz"] for r in segments),
        duration_excludes_gripper=opens,
        trajectory_limits=dict(self.motion, dt=max(0.02, self.robot.control_period_s)),
    )
    with self.meta:
        if self.epoch != epoch or self.stopped:
            raise ValueError("Home preview interrupted")
        self.plan = review
    self.record("home_preview", plan=review)
    return review


def _home_confirm(self, body):
    with self.meta:
        plan, self.plan = self.plan, None
        if not plan or plan["plan_id"] != body.get("plan_id") or self.run_id:
            raise ValueError("Home plan no longer current")
        state = checked_feedback(self.state(), require_ready=True)
        if (
            plan["control_epoch"] != self.epoch
            or plan["controller_session"] != state["controller_session"]
            or plan["generation"] != state["generation"]
            or time.monotonic() > plan["expires_monotonic_s"]
        ):
            raise ValueError("Home plan expired or state changed")
        for n in plan["start"]:
            if (
                max(abs(a - b) for a, b in zip(plan["start"][n][:6], state["arms"][n]["position"][:6], strict=True))
                > 0.002
            ):
                raise ValueError("Home starting joints changed")
            if plan["start"][n][6] != state["targets"][n][6]:
                raise ValueError("Home gripper intent changed")
    results = []
    for i, step in enumerate(plan["steps"]):
        # Re-read both arms at each stage: holding an inactive arm must never replay an old goal.
        state = checked_feedback(self.state(), require_ready=True)
        if self.epoch != plan["control_epoch"] or self.run_id:
            raise ValueError("Home interrupted between stages")
        target = self.hold_targets(state)
        if step["kind"] == "move":
            target[step["side"]][:6] = step["goal"]
        else:
            target[step["side"]][6] = 1.0
        result = self._base_call(
            "execute",
            dict(
                targets=target,
                session=state["controller_session"],
                generation=state["generation"],
                request_id=plan["plan_id"] + ":" + str(i),
                control_contract_sha256=self.contract.sha256 if self.contract else None,
            ),
        )
        results.append(dict(step=step, result=result))
        if result.get("status") != "completed" or self.stopped:
            break
    result = dict(status="stopped" if self.stopped else results[-1]["result"]["status"], steps=results)
    self.record("home_result", result=result)
    return result


def managed_bridge(base: type[Any]):
    class ManagedBridge(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.epoch = 0
            self.run_id = None
            self.token = None
            self.gate = threading.Lock()
            self.meta = threading.RLock()
            self.plan: dict[str, Any] | None = None
            self.stopped = True

        @staticmethod
        def hold_targets(state):
            return {n: list(state["arms"][n]["position"][:6]) + [state["targets"][n][6]] for n in ("left", "right")}

        def state(self):
            plan = self.plan
            return dict(
                super().state(),
                control_epoch=self.epoch,
                active_run_id=self.run_id,
                home_plan={k: v for k, v in plan.items() if k != "segments"} if plan else None,
                managed=True,
            )

        def stop(self, reason):
            with self.meta:
                self.epoch += 1
                self.token = None
                self.plan = None
            return super().stop(reason)

        def _base_call(self, operation, body):
            return super().call(operation, body)

        def call(self, operation, body):
            if operation in ("state", "heartbeat"):
                return super().call(operation, body)
            if operation == "stop":
                if body.get("run_id") is not None and body.get("run_id") != self.run_id:
                    raise ValueError("Stale task stop")
                return self.stop("operator_or_task")
            if operation == "home-cancel":
                with self.meta:
                    self.plan = None
                return {"cancelled": True}
            if not self.gate.acquire(blocking=False):
                raise ValueError("Controller operation in progress")
            try:
                if operation == "enable":
                    return _enable(self, body)
                if operation == "disable":
                    return _disable(self, body)
                if operation == "reset-stop":
                    return _reset_stop(self, body)
                if operation == "begin-run":
                    return _begin_run(self, body)
                if operation == "end-run":
                    return _end_run(self, body)
                if operation == "home-preview":
                    return _home_preview(self, body)
                if operation == "home-confirm":
                    return _home_confirm(self, body)
                if operation in ("execute", "validate"):
                    with self.meta:
                        if not self.token or (body.get("run_token"), body.get("run_id"), body.get("control_epoch")) != (
                            self.token,
                            self.run_id,
                            self.epoch,
                        ):
                            raise ValueError("Task write permission revoked")
                    return super().call(operation, body)
                raise ValueError("Unknown managed operation")
            finally:
                self.gate.release()

    return ManagedBridge
