"""Declarative control tools for background jobs in the parallel runtime."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

from pi_rua.runtime.tools.toolkit import (
    ToolDef,
    ToolOutput,
    ToolProvider,
    ToolSpec,
    tool,
    validate_tool_arguments,
)

if TYPE_CHECKING:
    from pi_rua.runtime.execution import ExecutionResult
    from pi_rua.runtime.execution.scheduler import (
        JobRecord,
        JobRegistry,
        JobSnapshot,
        ResourceScheduler,
    )


def _no_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("boolean values are not valid numbers")
    return value


NonNegFloat = Annotated[float, Field(ge=0), BeforeValidator(_no_bool)]


class _JobIdArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_id: str


class _WaitForToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_id: str
    timeout: NonNegFloat | None = None


class _WaitForToolsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_ids: list[str] = Field(min_length=1, json_schema_extra={"uniqueItems": True})
    timeout: NonNegFloat | None = None

    @field_validator("job_ids")
    @classmethod
    def _unique_job_ids(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("job_ids must contain unique items")
        return value


class _EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _QueueStatusArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resource: str | None = None


class _FlushQueueArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resource: str


def tool_specs() -> list[ToolSpec]:
    return JobTools.declared_tool_specs_static()


class JobTools(ToolProvider):
    """Tool declarations and handlers for inspecting the parallel scheduler."""

    provider_id = "jobs"
    group = "@jobs"

    def __init__(self, registry: JobRegistry, scheduler: ResourceScheduler, *, projector=None) -> None:
        self._registry = registry
        self._scheduler = scheduler
        self._projector = projector
        self._tools = {item.name: item for item in self._build_tool_defs()}

    def get_tools(self) -> list[ToolDef]:
        return list(self._tools.values())

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return [item.spec for item in self._tools.values()]

    def get_tool_names(self) -> list[str]:
        return list(self._tools)

    def call(self, name: str, arguments: dict[str, Any]) -> ExecutionResult:
        tool_def = self._tools.get(name)
        if tool_def is None:
            return self._completed(ToolOutput(
                success=False,
                error=f"Unknown parallel control tool: {name}",
            ))
        validated, error_output = validate_tool_arguments(tool_def, arguments)
        if error_output is not None:
            return self._completed(error_output)
        result = tool_def.handler(validated) if tool_def.accepts_model else tool_def.handler(**validated)
        return self._completed(result) if isinstance(result, ToolOutput) else result

    @tool(
        description="Get the current status or final result of a background tool job.",
        args_model=_JobIdArgs,
        tags=("control",),
        readonly=True,
    )
    def get_tool_result(self, job_id: str) -> ExecutionResult:
        return self.result_for(
            self._registry.snapshot(job_id),
            missing_id=job_id,
        )

    @tool(
        description="Wait for a background tool job; timeout limits waiting and does not interrupt it.",
        args_model=_WaitForToolArgs,
        tags=("control",),
        readonly=True,
    )
    def wait_for_tool(
        self,
        job_id: str,
        timeout: float | None = None,
    ) -> ExecutionResult:
        job = self._registry.wait(
            job_id,
            float(timeout) if timeout is not None else None,
        )
        snap = self._registry.snapshot(job_id) if job is not None else None
        return self.result_for(snap if snap is not None else job, missing_id=job_id)

    @tool(
        description=(
            "Wait for several background tool jobs with one shared timeout and "
            "return their current or final results in input order."
        ),
        args_model=_WaitForToolsArgs,
        tags=("control", "aggregates_projected_outputs"),
        readonly=True,
    )
    def wait_for_tools(
        self,
        job_ids: list[str],
        timeout: float | None = None,
    ) -> ExecutionResult:
        # Share one deadline across jobs so N waits do not multiply the timeout.
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        jobs: list[JobRecord | None] = []
        for job_id in job_ids:
            remaining = (
                None if deadline is None else max(0.0, deadline - time.monotonic())
            )
            jobs.append(self._registry.wait(job_id, remaining))

        results: list[dict[str, Any]] = []
        images = []
        all_done = True
        all_succeeded = True
        for job_id, job in zip(job_ids, jobs, strict=True):
            if job is None:
                results.append({
                    "job_id": job_id,
                    "status": "missing",
                    "error": f"Unknown job: {job_id}",
                })
                all_done = False
                all_succeeded = False
                continue

            snap = self._registry.snapshot(job.job_id)
            if snap is None:
                snap = job.snapshot()
            item = snap.to_dict()
            if snap.status in {"queued", "running"}:
                all_done = False
                all_succeeded = False
            else:
                del item["status"]
                result = self.result_for(snap, include_job_metadata=False).output
                if result is not None:
                    if self._projector is not None:
                        item["output"] = self._projector.project(
                            snap.job_id,
                            snap.tool_name,
                            result,
                            delivery_context="job_result",
                        ).payload
                    else:
                        # Import lazily so ``pi_rua.runtime.tools.jobs`` remains safe to import first.
                        from pi_rua.runtime.context.projection import inject_image_sizes_wh

                        payload = result.to_dict(for_model=True)
                        inject_image_sizes_wh(payload, result.images)
                        item["output"] = payload
                    item["image_count"] = len(result.images)
                    images.extend(result.images)
                    all_succeeded = all_succeeded and result.success
                else:
                    all_succeeded = False
            results.append(item)

        return self._completed(
            ToolOutput(
                success=all_succeeded,
                extra={"all_done": all_done, "results": results},
                images=images,
            ),
            source_tool_name="wait_for_tools",
        )

    @tool(
        description="List background tool jobs and their statuses.",
        args_model=_EmptyArgs,
        tags=("control",),
        readonly=True,
    )
    def list_tool_jobs(self) -> ExecutionResult:
        jobs = [snap.to_dict() for snap in self._registry.list_snapshots()]
        return self._completed(ToolOutput(extra={"jobs": jobs}))

    @tool(
        description="Cancel a queued background tool job; running physical actions are not forcefully interrupted.",
        args_model=_JobIdArgs,
        tags=("control",),
    )
    def cancel_tool(self, job_id: str) -> ExecutionResult:
        if self._registry.get(job_id) is None:
            return self._missing_job(job_id)
        cancelled = self._scheduler.cancel(job_id)
        snap = self._registry.snapshot(job_id)
        current_status = snap.status if snap is not None else "unknown"
        return self._completed(ToolOutput(
            success=cancelled,
            error=None if cancelled else f"Job is already {current_status}",
            extra={
                "job_id": job_id,
                "status": "cancelled" if cancelled else current_status,
            },
        ))

    @tool(
        description="Inspect resource queues and background job statuses.",
        args_model=_QueueStatusArgs,
        tags=("control",),
        readonly=True,
    )
    def queue_status(self, resource: str | None = None) -> ExecutionResult:
        return self._completed(
            ToolOutput(extra=self._scheduler.queue_status(resource))
        )

    @tool(
        description="Cancel all queued jobs for a specified resource.",
        args_model=_FlushQueueArgs,
        tags=("control",),
    )
    def flush_queue(self, resource: str) -> ExecutionResult:
        cancelled = self._scheduler.flush(resource)
        return self._completed(ToolOutput(extra={
            "resource": resource,
            "cancelled": cancelled,
        }))

    def result_for(
        self,
        job: JobRecord | JobSnapshot | None,
        *,
        missing_id: str | None = None,
        include_job_metadata: bool = True,
    ) -> ExecutionResult:
        """Translate scheduler state into the public runtime result contract."""
        if job is None:
            return self._missing_job(missing_id)
        from pi_rua.runtime.execution.scheduler import JobSnapshot as _JobSnapshot

        if isinstance(job, _JobSnapshot):
            snap = job
        else:
            locked = self._registry.snapshot(job.job_id)
            snap = locked if locked is not None else job.snapshot()
        if snap.status in {"queued", "running"}:
            return self._execution_result(
                status="running",
                job_id=snap.job_id,
                resource_key=snap.resource,
                queue_position=snap.queue_position,
            )
        if snap.status == "succeeded":
            output = snap.result
            if not isinstance(output, ToolOutput):
                output = ToolOutput(success=False, error="Background job returned an invalid result")
        else:
            output = ToolOutput(
                success=False,
                error=snap.error or f"Job {snap.status}",
            )
        return self._completed(
            output,
            job_id=snap.job_id if include_job_metadata else None,
            result_id=snap.job_id,
            source_tool_name=snap.tool_name,
        )

    def _missing_job(self, job_id: str | None) -> ExecutionResult:
        return self._completed(ToolOutput(
            success=False,
            error=f"Unknown job: {job_id}",
        ))

    @staticmethod
    def _execution_result(**kwargs) -> ExecutionResult:
        # Import lazily so ``pi_rua.runtime.tools.jobs`` remains safe to import first.
        from pi_rua.runtime.execution import ExecutionResult

        return ExecutionResult(**kwargs)

    @classmethod
    def _completed(
        cls,
        output: ToolOutput,
        *,
        job_id: str | None = None,
        result_id: str | None = None,
        source_tool_name: str | None = None,
    ) -> ExecutionResult:
        return cls._execution_result(
            status="completed",
            output=output,
            job_id=job_id,
            result_id=result_id,
            source_tool_name=source_tool_name,
        )
