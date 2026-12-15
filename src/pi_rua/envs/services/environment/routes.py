"""Typed episode routes, mountable in native hosts and authenticated pools."""
import logging
from collections.abc import Callable
from typing import Any, Generic, TypeVar

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict

from pi_rua.core.contracts import (
    CaptureRequest,
    FinishRequest,
    GoalRegionRequest,
    PreviewRequest,
    ProtocolError,
    RequestIdentity,
    RequestRejected,
    StepRequest,
    SubtaskSubmitRequest,
)

from .service import EnvironmentService, ServiceError

log = logging.getLogger(__name__)
Payload = TypeVar("Payload")


class Envelope(BaseModel, Generic[Payload]):
    model_config = ConfigDict(extra="forbid")
    identity: RequestIdentity
    payload: Payload


class _EpisodeRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def guarded(request: Request):
            try:
                return await handler(request)
            except HTTPException:
                raise
            except RequestValidationError as error:
                failure = ProtocolError(
                    code="invalid_request",
                    message="Request does not match the protocol",
                    details={
                        "errors": [
                            {"loc": item["loc"], "msg": item["msg"], "type": item["type"]}
                            for item in error.errors()
                        ]
                    },
                )
                status = 422
            except ServiceError as error:
                failure = ProtocolError(
                    code=error.code,
                    message=str(error),
                    execution_status=error.execution_status,
                    details=dict(error.details),
                )
                status = error.status
            except RequestRejected as error:
                failure = ProtocolError(code="request_rejected", message=str(error))
                status = 422
            except LookupError as error:
                failure = ProtocolError(code="not_found", message=f"Resource is unavailable: {error}")
                status = 404
            except Exception:  # noqa: BLE001 - never misreport unknown physical completion.
                log.exception("Unhandled error on %s %s", request.method, request.url.path)
                failure = ProtocolError(
                    code="internal_error",
                    message="Episode service failed",
                    execution_status="unknown" if request.method == "POST" else "not_started",
                )
                status = 500
            service = getattr(request.state, "environment_service", None)
            if service is not None:
                failure.details["next_sequence"] = service.next_sequence
            try:
                body = await request.json()
                failure.request_id = RequestIdentity.model_validate(body["identity"]).request_id
            except (ValueError, KeyError, TypeError):
                pass
            return JSONResponse({"error": failure.model_dump(mode="json")}, status_code=status)

        return guarded


def _register_device_routes(router: APIRouter, current_dep: Any) -> None:
    from pi_rua.core.device_contracts import DeviceRequest, InterruptRequest

    @router.get("/device-state")
    def device_state(current: EnvironmentService = current_dep):
        return current.device_state()

    @router.post("/device-steps")
    def device_step(body: Envelope[DeviceRequest], current: EnvironmentService = current_dep):
        return current.device_step(body.identity, body.payload)

    @router.post("/device-previews")
    def device_preview(body: Envelope[DeviceRequest], current: EnvironmentService = current_dep):
        return current.device_preview(body.identity, body.payload)

    @router.post("/interrupts")
    def interrupt(body: InterruptRequest, current: EnvironmentService = current_dep):
        return current.interrupt(body)

    @router.get("/interrupts/{request_id}")
    def interrupt_status(request_id: str, current: EnvironmentService = current_dep):
        return current.interrupt_status(request_id)


def build_router(
    service: EnvironmentService | None = None,
    *,
    resolve_service: Callable[[Request], EnvironmentService] | None = None,
) -> APIRouter:
    """A pool can resolve and authorize a service from its real request peer."""
    if (service is None) == (resolve_service is None):
        raise ValueError("Provide exactly one service or resolver")
    router = APIRouter(route_class=_EpisodeRoute)

    def selected(request: Request) -> EnvironmentService:
        if service is not None:
            selected_service = service
        elif resolve_service is not None:
            selected_service = resolve_service(request)
        else:
            raise RuntimeError("No episode service configured")
        request.state.environment_service = selected_service
        episode_id = request.headers.get("X-Episode-ID")
        if episode_id is not None and episode_id != selected_service.episode_id:
            raise ServiceError("episode_mismatch", "The episode handle is no longer valid")
        return selected_service

    current_dep = Depends(selected)

    @router.get("/info")
    def info(current: EnvironmentService = current_dep):
        return current.info().model_dump(mode="json")

    @router.get("/snapshots/latest")
    def latest_snapshot(current: EnvironmentService = current_dep):
        return current.latest_snapshot()

    @router.get("/snapshots/{snapshot_id}")
    def snapshot(snapshot_id: str, current: EnvironmentService = current_dep):
        return current.snapshot(snapshot_id)

    @router.get("/records")
    def record(current: EnvironmentService = current_dep, index: int = -1):
        return current.record(index)

    @router.get("/artifacts/{artifact_id}")
    def artifact(artifact_id: str, current: EnvironmentService = current_dep):
        reference = current.artifacts.describe(artifact_id)
        return Response(current.artifacts.read_bytes(artifact_id), media_type=reference["media_type"])

    @router.get("/requests/{request_id}")
    def request_status(request_id: str, current: EnvironmentService = current_dep):
        return current.request_status(request_id)

    @router.get("/outcome")
    def outcome(current: EnvironmentService = current_dep):
        return current.outcome()

    @router.post("/steps")
    def step(body: Envelope[StepRequest], current: EnvironmentService = current_dep):
        """Execute one primitive command; high-level tools own orchestration."""
        return current.step(body.identity, body.payload)

    @router.post("/previews")
    def preview(body: Envelope[PreviewRequest], current: EnvironmentService = current_dep):
        return current.preview(body.identity, body.payload)

    @router.post("/goal-regions")
    def goal_region(body: Envelope[GoalRegionRequest], current: EnvironmentService = current_dep):
        return current.solve_goal_region(body.identity, body.payload)

    _register_device_routes(router, current_dep)

    @router.post("/captures")
    def capture(body: Envelope[CaptureRequest], current: EnvironmentService = current_dep):
        return current.capture(body.identity, body.payload)

    @router.post("/finish")
    def finish(body: Envelope[FinishRequest], current: EnvironmentService = current_dep):
        return current.finish(body.identity, body.payload)

    if service is None or service.supports_subtask_submit():
        @router.post("/subtasks/submit")
        def submit_subtask(body: Envelope[SubtaskSubmitRequest], current: EnvironmentService = current_dep):
            if not current.supports_subtask_submit():
                raise HTTPException(status_code=404, detail="Not Found")
            return current.submit_subtask(body.identity, body.payload)

    return router
