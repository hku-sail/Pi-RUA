"""RoboLab identity and native outcome policy over the prepared lifecycle."""
from pi_rua.envs.adapters.base import EpisodeOutcome
from pi_rua.envs.adapters.gripper import configure_tools
from pi_rua.envs.adapters.prepared_episode import PreparedEpisodeSession
from pi_rua.envs.services.environment.client import EnvironmentRequestError, ExecutionUncertain


def configure(session):
    info = session.episode.description
    if info.integration != "robolab":
        raise ValueError("RoboLab requires a prepared robolab environment")
    if info.metadata.get("instruction_type") != session.args.instruction_type:
        raise ValueError("Episode instruction type does not match the expected CLI value")
    return configure_tools(session)


class Session(PreparedEpisodeSession):
    def finalize(self, *, agent_result, error):
        if self.result is not None:
            return self.result
        try:
            outcome = super().finalize(agent_result=agent_result, error=error)
        except (EnvironmentRequestError, ExecutionUncertain) as failure:
            # Native recording may already have flushed; never replay finalization.
            self.result = EpisodeOutcome(
                success=None,
                accepted=False,
                retryable=False,
                failure_category="execution_uncertain" if failure.execution_uncertain else "robolab_result_unavailable",
                metadata={
                    "execution_uncertain": failure.execution_uncertain,
                    "result_error": str(failure),
                },
            )
            return self.result
        category = outcome.metadata.get("failure_category")
        uncertain = bool(outcome.metadata.get("execution_uncertain", False))
        metadata = dict(outcome.metadata)
        if metadata.get("steps") is None and metadata.get("native_steps") is not None:
            metadata["steps"] = metadata["native_steps"]
        if uncertain:
            self.result = EpisodeOutcome(
                success=None,
                accepted=False,
                retryable=False,
                failure_category="execution_uncertain",
                metadata={**metadata, "execution_uncertain": True},
            )
        elif category == "environment_error":
            self.result = EpisodeOutcome(
                success=None,
                accepted=False,
                retryable=False,
                failure_category="environment_error",
                metadata=metadata,
            )
        elif not outcome.accepted:
            self.result = EpisodeOutcome(
                success=None,
                accepted=False,
                retryable=False,
                failure_category=outcome.failure_category,
                metadata=metadata,
            )
        else:
            self.result = EpisodeOutcome(
                success=outcome.success,
                accepted=True,
                retryable=False,
                failure_category=None if outcome.success is True else (category or outcome.failure_category),
                metadata=metadata,
            )
        return self.result


def create_session(context):
    return Session(context, configure_tools=configure)
