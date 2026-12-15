"""Submit completion claims or sequential-chain subtask transitions with tag-driven guardrails."""
from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from pi_rua.core.contracts import (
    RequestRejected,
    SubtaskSubmitRequest,
    is_agent_finish_chain,
)
from pi_rua.core.device_contracts import parse_state
from pi_rua.core.spec import BASELINE_V2_TOOL_CONFIG_SPECS
from pi_rua.core.tool_contracts import (
    TOOL_TAG_COMPLETION,
    TOOL_TAG_MAIN_AGENT_ONLY,
    ToolConfigSpec,
    ToolExecutionPolicy,
    ToolSpec,
)
from pi_rua.embodied.presentation import compact_episode_payload, state_for_model
from pi_rua.runtime.tools.toolkit import ToolOutput, ToolProvider, tool

if TYPE_CHECKING:
    from pi_rua.embodied.manipulation.working_state import WorkingStateLedger

NAMES = ("finish",)
_STAGNANT_STOP_REASONS = frozenset({"stalled", "planning_rejected", "diverging"})
_EPISODE_POLICY = ToolExecutionPolicy(resource_key="episode", concurrency="exclusive", mutates_world=True)
_COMPLETION_TAGS = frozenset({TOOL_TAG_MAIN_AGENT_ONLY, TOOL_TAG_COMPLETION})

TOOL_CONFIG_SPECS: tuple[ToolConfigSpec, ...] = tuple(
    spec for spec in BASELINE_V2_TOOL_CONFIG_SPECS if spec.name in NAMES
)


class FinishArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["success"]
    summary: str = Field(min_length=1)


class SubmitSubtaskArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str = Field(min_length=1)


def tool_policies() -> dict[str, ToolExecutionPolicy]:
    return {"finish": _EPISODE_POLICY, "submit_subtask": _EPISODE_POLICY}


class EpisodeGuardrailListener:
    """Tag-driven pre-execution stagnation interceptor and completion tracker (zero oracle leak)."""

    def __init__(self, episode_tools: EpisodeTools, episode) -> None:
        self._episode_tools = episode_tools
        self._episode = episode

    def before_execute(self, event) -> ToolOutput | None:
        tags = getattr(event, "tags", frozenset())
        if "physical" in tags or "motion" in tags:
            self._episode_tools.check_stagnation_before_motion()
        return None

    def on_tool_event(self, event) -> None:
        if getattr(event, "phase", None) != "finished":
            return
        output = getattr(event, "output", None)
        err = getattr(event, "error", None)
        failed = (err is not None) or (output is None) or (not output.success) or bool(output.error)
        state = getattr(self._episode, "state", None)
        version = getattr(state, "state_version", None) if state is not None else None
        self._episode_tools.record_tool_completed(
            event.tool_name,
            version,
            tags=getattr(event, "tags", frozenset()),
            output=output,
            failed=failed,
        )


def _prepare_finish(provider: EpisodeTools, spec: ToolSpec) -> ToolSpec | None:
    return None if is_agent_finish_chain(provider.episode) else spec


def _prepare_submit_subtask(provider: EpisodeTools, spec: ToolSpec) -> ToolSpec | None:
    return spec if is_agent_finish_chain(provider.episode) else None


class EpisodeTools(ToolProvider):
    provider_id = "episode"

    def __init__(
        self,
        episode,
        *,
        guardrails=None,
        raw_outputs: bool = False,
        working_state: WorkingStateLedger | None = None,
    ):
        self.episode = episode
        self._guardrails = guardrails
        self.raw_outputs = bool(raw_outputs)
        self._working_state = working_state
        self._lock = threading.Lock()
        self._last_motion_version: int | None = None
        self._last_observed_version: int | None = None
        self._consecutive_stagnant_calls: int = 0

    def _invoke_tool(self, handler, *args, **arguments):
        return self.episode.invoke(handler, *args, **arguments)

    def lifecycle_listeners(self, episode):
        return (EpisodeGuardrailListener(self, episode),)

    @property
    def consecutive_stagnant_calls(self) -> int:
        with self._lock:
            return self._consecutive_stagnant_calls

    def record_tool_completed(
        self,
        tool_name: str,
        state_version: int | None,
        *,
        tags: frozenset[str] = frozenset(),
        output: ToolOutput | None = None,
        failed: bool = False,
    ) -> None:
        """Track agent's own motion vs observation & stagnation history via ToolMetadata tags."""
        extra = output.extra if output is not None and isinstance(output.extra, dict) else {}
        no_exec = bool(extra.get("no_execution"))
        with self._lock:
            is_physical = "physical" in tags or "motion" in tags
            if is_physical:
                if not no_exec and state_version is not None:
                    self._last_motion_version = state_version
                raw_fb = extra.get("feedback")
                fb = raw_fb if isinstance(raw_fb, dict) else {}
                steps = fb.get("steps_executed")
                if steps is None and "steps_executed" in extra:
                    steps = extra.get("steps_executed")
                stop_reason = fb.get("stop_reason")
                stagnant = failed or no_exec or (steps == 0) or (stop_reason in _STAGNANT_STOP_REASONS)
                if stagnant:
                    self._consecutive_stagnant_calls += 1
                else:
                    self._consecutive_stagnant_calls = 0
            if "observation" in tags and not failed and not no_exec:
                if state_version is not None and "state_observation" in tags:
                    self._last_observed_version = state_version
                if not is_physical:
                    self._consecutive_stagnant_calls = 0

    def check_stagnation_before_motion(self) -> None:
        """Raise RequestRejected if max_stagnant_calls has been reached without observation/progress."""
        if self._guardrails is None or self._guardrails.max_stagnant_calls is None:
            return
        with self._lock:
            stagnant = self._consecutive_stagnant_calls
        if stagnant >= self._guardrails.max_stagnant_calls:
            raise RequestRejected(
                f"Stagnation guardrail triggered after {stagnant} consecutive "
                "non-progressing motion calls; observe the scene (capture_scene) and change your approach."
            )

    def _check_observation_guardrail(self, tool_label: str) -> None:
        if self._guardrails is None:
            return
        if self._guardrails.require_observation_after_motion:
            with self._lock:
                last_motion = self._last_motion_version
                last_obs = self._last_observed_version
            if (
                last_motion is not None
                and (last_obs is None or last_obs < last_motion)
            ):
                raise RequestRejected(
                    f"Verify the result with capture_scene or view_env_state after the latest motion before calling {tool_label}."
                )

    @tool(
        description=(
            "Submit completion only when every task requirement is verified by current observations. "
            "Do not call finish if the task is incomplete or if the episode step budget is already exhausted (remaining_steps == 0). "
            "Summarize the evidence. Submission does not override the environment's official outcome."
        ),
        args_model=FinishArgs,
        policy=_EPISODE_POLICY,
        tags=_COMPLETION_TAGS,
        compact=compact_episode_payload,
        prepare=_prepare_finish,
    )
    def finish(self, status: str, summary: str):
        if status != "success" or not summary.strip():
            raise RequestRejected("finish requires success and the observed completion evidence")
        if getattr(self.episode, "finished", False):
            raise RequestRejected("Episode is already finalized; provide your final response directly.")
        state = getattr(self.episode, "state", None)
        ended = bool(getattr(state, "ended", False)) if state is not None else False
        oracle_gate = bool(
            self._guardrails is not None and self._guardrails.oracle_require_native_ended
        )
        if oracle_gate:
            if state is not None and not ended:
                raise RequestRejected(
                    "Oracle guardrail active: environment has not reached native ended state yet."
                )
        elif ended:
            rem = getattr(self.episode, "remaining_steps", None)
            if isinstance(rem, int) and not isinstance(rem, bool) and rem <= 0:
                raise RequestRejected(
                    "Episode step budget is already exhausted (remaining_steps=0); "
                    "do not call finish — provide your final response directly."
                )
        self._check_observation_guardrail("finish")
        self.episode.finalize(reason="completion_claimed", status="success", summary=summary)
        return ToolOutput(extra={"submitted": True})

    @tool(
        description=(
            "Submit completion of the current subtask in a sequential multi-subtask chain when verified by current observations. "
            "If verified, the environment keeps the physical world intact and advances to the next subtask instruction; "
            "if unverified or the final subtask completes, the chain terminates immediately."
        ),
        args_model=SubmitSubtaskArgs,
        policy=_EPISODE_POLICY,
        tags=_COMPLETION_TAGS,
        compact=compact_episode_payload,
        prepare=_prepare_submit_subtask,
    )
    def submit_subtask(self, summary: str):
        if not isinstance(summary, str) or not summary.strip():
            raise RequestRejected("submit_subtask requires a non-empty summary of observed completion evidence")
        if getattr(self.episode, "finished", False):
            raise RequestRejected("Episode is already finalized; provide your final response directly.")
        state = getattr(self.episode, "state", None)
        if state is not None and getattr(state, "ended", False):
            raise RequestRejected(
                "Episode has already ended natively; do not call submit_subtask — provide your final response directly."
            )
        self._check_observation_guardrail("submit_subtask")
        reply = self.episode.env.submit_subtask(SubtaskSubmitRequest(summary=summary))
        receipt = dict(reply["receipt"])
        state_after = reply.get("state_after")
        if isinstance(state_after, dict):
            self.episode.state = parse_state(state_after, self.episode.description)
        if reply.get("snapshot") is not None:
            record_snapshot = getattr(self.episode, "record_snapshot", None)
            if callable(record_snapshot):
                record_snapshot(reply["snapshot"])
            else:
                self.episode.latest_snapshot = reply["snapshot"]
        if receipt.get("next_instruction"):
            self.episode.instruction = str(receipt["next_instruction"])

        with self._lock:
            self._consecutive_stagnant_calls = 0
        if self._working_state is not None and bool(receipt.get("subtask_passed", True)):
            self._working_state.on_subtask_advance(
                completed_subtask_index=int(receipt["subtask_index"]),
                next_subtask_index=receipt.get("next_subtask_index"),
                next_instruction=receipt.get("next_instruction"),
                summary=summary,
                preserve_physical_holding=True,
                state_version=getattr(self.episode.state, "state_version", None),
            )
        if receipt.get("ended"):
            passed_all = (
                bool(receipt.get("subtask_passed"))
                and int(receipt.get("chain_completed_len", 0)) >= int(receipt.get("total_subtasks", 1))
            )
            self.episode.finalize(
                reason="chain_completed" if passed_all else "subtask_failed",
                status="success" if passed_all else "failure",
                summary=summary,
            )

        state_raw = self.episode.state.model_dump(mode="json")
        state_payload = state_raw if self.raw_outputs else state_for_model(state_raw)
        extra = {
            "submitted": True,
            "subtask_index": int(receipt["subtask_index"]),
            "subtask_passed": bool(receipt["subtask_passed"]),
            "chain_completed_len": int(receipt["chain_completed_len"]),
            "total_subtasks": int(receipt["total_subtasks"]),
            "next_subtask_index": receipt.get("next_subtask_index"),
            "next_instruction": receipt.get("next_instruction"),
            "remaining_subtask_steps": int(receipt["remaining_subtask_steps"]),
            "ended": bool(receipt["ended"]),
            "state": state_payload,
            "snapshot_id": None if reply.get("snapshot") is None else reply["snapshot"].get("snapshot_id"),
        }
        return ToolOutput(extra=extra)
