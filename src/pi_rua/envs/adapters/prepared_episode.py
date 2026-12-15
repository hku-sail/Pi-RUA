"""Lifecycle and acknowledged state for a prepared environment episode."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from pi_rua.core.contracts import FinishRequest, RequestRejected
from pi_rua.core.device_contracts import DeviceEpisodeInfo, parse_reply, parse_state
from pi_rua.envs.adapters.base import NON_ACCEPTED_FAILURE_CATEGORIES, EpisodeOutcome
from pi_rua.envs.services.environment.client import EnvironmentClient, EnvironmentRequestError
from pi_rua.runtime.artifacts.run import write_json_atomic
from pi_rua.runtime.telemetry.logging import get_logger
from pi_rua.runtime.tools.toolkit import ToolOutput

logger = get_logger("episode")


class Episode:
    """One projection of service receipts, shared by all episode tools."""

    def __init__(self, env: Any, description: Any, output: Path | str, *, artifacts: Any) -> None:
        self.env, self.description, self.output = env, description, Path(output)
        self.artifacts = artifacts
        # The service owns the authoritative snapshot sequence.  The episode
        # keeps a local mirror so actor/perception/prompt consumers can
        # use local files after the first HTTP fetch instead of downloading the
        # same remote image repeatedly.
        self.artifact_mirror = env.attach_artifact_store(self.artifacts)
        self.task_requirements = ""
        self.latest_snapshot: dict[str, Any] = env.record(0)
        self.state = parse_state(self.latest_snapshot["state"], description)
        self.latest_feedback: Any = None
        self.recent_observations: list[dict[str, Any]] = []
        self.finished = False
        self.outcome: dict[str, Any] | None = None
        self.finish_request: dict[str, Any] | None = None
        self.storage_errors: dict[str, str] = {}
        self.instruction: str = description.metadata.get("instruction", description.task)

    @property
    def remaining_steps(self) -> int | None:
        if isinstance(self.description, DeviceEpisodeInfo):
            return None
        smeta = getattr(self.state, "metadata", None)
        if isinstance(smeta, dict):
            sub_rem = smeta.get("subtask_remaining_steps")
            if isinstance(sub_rem, int) and not isinstance(sub_rem, bool):
                return max(0, sub_rem)
        native_steps = getattr(self.state, "native_steps", None)
        if not isinstance(native_steps, int) or isinstance(native_steps, bool):
            return None
        return max(0, self.description.environment.max_episode_steps - native_steps)

    @property
    def task_success(self) -> Any:
        return None if self.outcome is None else self.outcome["task_success"]

    def record_snapshot(self, manifest: dict[str, Any]) -> dict[str, Any]:
        """Record a freshly captured snapshot manifest and advance state if newer."""
        self.latest_snapshot = manifest
        raw_state = manifest.get("state")
        if isinstance(raw_state, dict):
            parsed = parse_state(raw_state, self.description)
            if parsed.state_version >= self.state.state_version:
                self.state = parsed
        return manifest

    def require_active(self):
        if self.finished or self.env.uncertain or self.state.ended:
            raise RequestRejected("The episode is not available for a new physical action")

    def invoke(self, handler, *args, **arguments):
        try:
            return handler(*args, **arguments)
        except Exception as error:
            if isinstance(error, EnvironmentRequestError):
                status = error.error.execution_status
                return ToolOutput(success=False, error=str(error), extra={
                    **(error.error.details if isinstance(self.description, DeviceEpisodeInfo) else {}),
                    "no_execution": status == "not_started", "execution_uncertain": status == "unknown",
                    "execution_status": status})
            if isinstance(error, (RequestRejected, ValidationError, ValueError)):
                return ToolOutput(success=False, error=str(error), extra={"no_execution": True})
            logger.exception("Tool %s failed", handler.__name__)
            return ToolOutput(success=False, error="Tool execution failed",
                              extra={"execution_uncertain": self.env.uncertain})

    def publish(self, reply):
        self.state = reply.state_after
        smeta = getattr(self.state, "metadata", None)
        if isinstance(smeta, dict) and isinstance(smeta.get("current_instruction"), str) and smeta["current_instruction"]:
            self.instruction = smeta["current_instruction"]
        self.latest_feedback = reply.feedback
        # Failed image publication cannot replace an acknowledged state with a stale one.
        self.latest_snapshot = reply.snapshot
        self.recent_observations.append({**({"command_index": self.state.completed_commands} if isinstance(self.description, DeviceEpisodeInfo)
                   else {"step_id": self.state.native_steps}),
            "state": self.state.model_dump(mode="json"), "feedback": reply.feedback,
            "snapshot_id": None if reply.snapshot is None else reply.snapshot["snapshot_id"]})
        self.recent_observations = self.recent_observations[-6:]
        return reply

    def accept_primitive(self, reply):
        """Keep acknowledged progress visible if a later step loses its ACK."""
        self.state = reply.state_after.model_copy(deep=True)
        self.latest_feedback = reply.feedback
        if reply.snapshot is not None:
            self.latest_snapshot = reply.snapshot

    def finalize(
        self,
        *,
        reason: str,
        status: Literal["success", "failure", "give_up"] | None = None,
        summary: str = "",
    ) -> dict[str, Any]:
        if not self.finished:
            if not self.env.uncertain:
                self.finish_request = {"reason": reason, "status": status, "summary": summary}
            result = self.env.finish(FinishRequest(reason=reason, status=status))
            self._record_finish(result)
        return dict(self.outcome or {})

    def _record_finish(self, result):
        # A local write failure cannot undo the service's confirmed outcome.
        self.outcome = result["outcome"]
        self.finished = True
        for name, value in (("finish_request.json", self.finish_request),
                            ("native_outcome.json", self.outcome)):
            try:
                write_json_atomic(self.output / name, value, ensure_ascii=True,
                                  allow_nan=False, trailing_newline=True)
            except Exception as error:
                self.storage_errors[name] = f"{type(error).__name__}: {error}"
                logger.warning("Could not persist %s: %s", name, error)

    def image_paths(self, manifest):
        return {camera: str(self.artifact_mirror.local_path(item["rgb"]))
                for camera, item in manifest["cameras"].items()}

    def close(self):
        self.env.close()


def _normalize_outcome_metadata(outcome: dict[str, Any], storage_errors: dict[str, Any]) -> dict[str, Any]:
    """Normalize Layer-3 adapter outcome metadata before handing it to Layer-1 artifacts."""
    metadata: dict[str, Any] = dict(outcome)
    if metadata.get("steps") is None and metadata.get("native_steps") is not None:
        metadata["steps"] = metadata["native_steps"]
    if storage_errors:
        metadata["storage_errors"] = dict(storage_errors)
    return metadata


class PreparedEpisodeSession:
    """Own connections and assemble explicitly supplied tool providers."""

    def __init__(self, context: Any, *, configure_tools: Any, requirements_loader: Any = None) -> None:
        self.context, self.args = context, context.args
        self.configure_tools = configure_tools
        self.requirements_loader = requirements_loader
        self.episode: Episode | None = None
        self.result: EpisodeOutcome | None = None
        self.tool_providers: tuple[Any, ...] = ()
        self._resources: list[Any] = []
        self.closed = False

    def own(self, resource):
        self._resources.append(resource)
        return resource

    def start(self):
        args = self.args
        env = EnvironmentClient(args.env_url, tracer=self.context.tracer)
        try:
            info = env.connect()
            args._episode_identity = info.model_dump(mode="json")
            args.camera_depth_enabled = {camera.name: camera.has_depth
                                         for camera in info.environment.cameras}
            for key, actual in (("run_id", info.episode_id), ("task", info.metadata.get("task_id", info.metadata.get("task", info.task))),
                                ("suite", info.metadata.get("suite")), ("seed", info.metadata.get("seed"))):
                expected = getattr(args, key, None)
                if expected is not None and str(expected) != str(actual):
                    raise ValueError(f"Episode {key} does not match the expected configuration value")
            self.episode = Episode(env, info, self.context.session_dir, artifacts=self.context.artifacts)
            if getattr(args, "instruction", None) is not None:
                self.episode.instruction = args.instruction
            if self.requirements_loader is not None:
                self.episode.task_requirements = self.requirements_loader(info.task)
            self.tool_providers = tuple(self.configure_tools(self))
        except BaseException:
            self.close()
            if self.episode is None:
                env.close()
            raise

    def task_succeeded(self) -> Any:
        return None if self.episode is None else self.episode.task_success

    def finalize(self, *, agent_result: Any, error: Any) -> EpisodeOutcome:
        if self.result is None:
            episode = self.episode
            if episode is None:
                raise RuntimeError("Prepared episode session was not started")
            error = error or getattr(agent_result, "error", None)
            if episode.env.uncertain:
                try:
                    receipt = episode.env.reconcile()
                    if receipt and receipt.get("status") == "completed":
                        result = receipt["result"]
                        if "receipt" in result and "state_after" in result:
                            episode.state = parse_state(result["state_after"], episode.description)
                            if result.get("snapshot") is not None:
                                episode.latest_snapshot = result["snapshot"]
                            sub_rec = result["receipt"]
                            if isinstance(sub_rec, dict) and sub_rec.get("next_instruction"):
                                episode.instruction = str(sub_rec["next_instruction"])
                        elif "state_after" in result:
                            episode.publish(parse_reply(result, episode.description))
                        elif "outcome" in result:
                            episode._record_finish(result)
                except Exception:
                    logger.exception("Could not reconcile the pending episode request")
            if episode.env.uncertain:
                self.result = EpisodeOutcome(
                    success=None,
                    accepted=False,
                    retryable=False,
                    failure_category="execution_uncertain",
                    metadata={"execution_uncertain": True},
                )
            else:
                already_sealed = bool(getattr(episode, "finished", False))
                stop_reason = getattr(agent_result, "stop_reason", None)
                is_interrupted = stop_reason in ("interrupted", "cancelled", "user_interrupted") or (
                    isinstance(error, str)
                    and (error == "Interrupted by user (Ctrl-C)" or error.startswith("KeyboardInterrupt"))
                )
                if is_interrupted:
                    reason = "user_interrupted"
                elif error:
                    reason = "agent_error"
                else:
                    ep_state = getattr(episode, "state", None)
                    ep_ended = bool(getattr(ep_state, "ended", False))
                    ep_meta = getattr(ep_state, "metadata", None)
                    native_end_reason = (
                        ep_meta.get("stop_reason")
                        if ep_ended and isinstance(ep_meta, dict)
                        else None
                    )
                    if not native_end_reason and ep_ended:
                        rem = getattr(episode, "remaining_steps", None)
                        native_end_reason = (
                            "budget_exhausted"
                            if isinstance(rem, int) and not isinstance(rem, bool) and rem <= 0
                            else "native_end"
                        )
                    if ep_ended and native_end_reason:
                        reason = str(native_end_reason)
                    else:
                        reason = str(
                            stop_reason
                            or native_end_reason
                            or ("session_finished" if agent_result is None else "agent_stopped_early")
                        )
                outcome = episode.finalize(reason=reason)
                metadata = _normalize_outcome_metadata(outcome, episode.storage_errors)
                budget_exhausted = outcome.get("native_outcome") == "budget_exhausted"
                # Native exhaustion seals the physical result before the client finish RPC.
                if (already_sealed or budget_exhausted) and type(episode.task_success) is bool:
                    sealed_reason = (
                        (getattr(episode, "finish_request", None) or {}).get("reason")
                        or stop_reason
                        or "completion_claimed"
                    )
                    if budget_exhausted:
                        sealed_reason = "budget_exhausted"
                    elif sealed_reason in NON_ACCEPTED_FAILURE_CATEGORIES:
                        sealed_reason = "agent_stopped_early"
                    self.result = EpisodeOutcome(
                        success=episode.task_success,
                        accepted=True,
                        retryable=False,
                        failure_category=None if episode.task_success is True else sealed_reason,
                        metadata=metadata,
                    )
                elif episode.task_success is True:
                    self.result = EpisodeOutcome(
                        success=True,
                        accepted=True,
                        retryable=False,
                        failure_category=None,
                        metadata=metadata,
                    )
                elif is_interrupted:
                    self.result = EpisodeOutcome(
                        success=None,
                        accepted=False,
                        retryable=False,
                        failure_category="user_interrupted",
                        metadata=metadata,
                    )
                elif error or reason == "agent_error":
                    self.result = EpisodeOutcome(
                        success=None,
                        accepted=False,
                        retryable=False,
                        failure_category="agent_error",
                        metadata=metadata,
                    )
                elif reason in NON_ACCEPTED_FAILURE_CATEGORIES:
                    self.result = EpisodeOutcome(
                        success=None,
                        accepted=False,
                        retryable=False,
                        failure_category=reason,
                        metadata=metadata,
                    )
                elif episode.task_success is False:
                    self.result = EpisodeOutcome(
                        success=False,
                        accepted=True,
                        retryable=False,
                        failure_category=reason,
                        metadata=metadata,
                    )
                else:
                    self.result = EpisodeOutcome(
                        success=None,
                        accepted=False,
                        retryable=False,
                        failure_category="execution_uncertain",
                        metadata={**metadata, "execution_uncertain": True},
                    )
        return self.result

    def close(self):
        if not self.closed:
            self.closed = True
            for resource in reversed(self._resources):
                try:
                    resource.close()
                except Exception:
                    logger.exception("Could not close prepared session resource")
            if self.episode is not None:
                self.episode.close()
