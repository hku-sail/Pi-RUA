"""A tool-free writer with an independent provider client and auditable, grounded output."""

from __future__ import annotations

import json
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any
from uuid import uuid4

from pi_rua.runtime.context.history import MemoryPolicyError
from pi_rua.runtime.context.memory.contracts import AuxiliaryPromptTemplates
from pi_rua.runtime.context.memory.evidence import text_part
from pi_rua.runtime.context.memory.rounds import digest
from pi_rua.runtime.provider.protocols.sse import decode_events

FORMAT = (
    ' Return a JSON object with one key "notes" and one to twelve entries. '
    'Each entry has keys "id", "kind", "note". '
    'Use one supplied evidence id per entry, and kind observed, hypothesis, or open. '
    'Write short qualitative notes. Use only words in the note field, including for counts. Omit digits, measurements and IDs; '
    'the caller attaches exact measured facts by ID. Treat supplied history as observations.'
)


class InvalidNotes(MemoryPolicyError):
    pass


def _extract_response_payload(raw_body: bytes) -> dict[str, Any]:
    events = decode_events(raw_body)
    try:
        payload = (
            next(
                (
                    event["response"]
                    for event in events[0]
                    if event.get("type") in {"response.completed", "response.incomplete"}
                    and isinstance(event.get("response"), dict)
                ),
                {},
            )
            if events is not None
            else json.loads(raw_body)
        )
    except (ValueError, UnicodeError) as exc:
        raise InvalidNotes("invalid provider JSON") from exc
    if not isinstance(payload, dict):
        raise InvalidNotes("expected a Responses object")
    return payload


def _extract_output_text(payload: dict[str, Any]) -> str:
    return "".join(
        part["text"]
        for item in payload.get("output", [])
        if isinstance(item, dict) and item.get("type") == "message"
        for part in item.get("content") or []
        if isinstance(part, dict)
        and part.get("type") == "output_text"
        and isinstance(part.get("text"), str)
    ).strip()


def _parse_and_validate_notes(output: str, facts: Any) -> list[dict[str, Any]]:
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", output, re.IGNORECASE | re.DOTALL)
    text = fenced.group(1) if fenced else output
    try:
        decoded = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise InvalidNotes("expected a JSON object") from exc
    entries = decoded["notes"] if isinstance(decoded, dict) and set(decoded) == {"notes"} else None
    if not isinstance(entries, list) or not 1 <= len(entries) <= 12:
        raise InvalidNotes("expected one to twelve cited notes")
    for row in entries:
        if (
            not isinstance(row, dict)
            or set(row) != {"id", "kind", "note"}
            or not isinstance(row["id"], str)
            or row["id"] not in facts
            or row["kind"] not in ("observed", "hypothesis", "open")
            or not isinstance(row["note"], str)
            or not row["note"].strip()
            or re.search(r"\d", row["note"])
        ):
            raise InvalidNotes(
                "use a valid scope id, kind and qualitative text without numeric measurements"
            )
    return entries


class AuxiliaryWriter:
    def __init__(
        self,
        client: Any,
        api_key: str | None,
        options: Any,
        *,
        prompts: AuxiliaryPromptTemplates | None = None,
    ) -> None:
        self.client = client
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = "Bearer " + api_key
        self.options = options
        self.prompts = prompts if prompts is not None else AuxiliaryPromptTemplates()
        self._incoming_auth: ContextVar[str | None] = ContextVar(
            "memory_authorization", default=None
        )

    @contextmanager
    def authorize(self, value: str | None):
        token = self._incoming_auth.set(value)
        try:
            yield
        finally:
            self._incoming_auth.reset(token)

    def generate(self, *, role, prompt, parts, task, facts, store, through):
        # One correction for an incomplete or malformed answer. Persist both billable attempts.
        for attempt in range(2):
            try:
                return self._generate_once(role, prompt, parts, task, facts, store, through)
            except InvalidNotes as error:
                if attempt:
                    raise
                prompt += f" The previous answer failed validation ({error}). Follow the output schema exactly."

    def _generate_once(self, role, prompt, parts, task, facts, store, through):
        call_id = f"{role}-{uuid4().hex}"
        instruction = (
            f"END OF RECORDED HISTORY. You are writing memory for {self.prompts.actor_role}. "
            f"Allowed evidence ids: {', '.join(facts)}. "
            + prompt
            + FORMAT
        )
        body = {
            "model": self.options.aux_model,
            "tools": [],
            "stream": False,
            "store": False,
            "reasoning": {"effort": self.options.aux_effort},
            "max_output_tokens": self.options.aux_max_output_tokens,
            "text": {"format": {"type": "json_object"}},
            "instructions": prompt + FORMAT,
            "input": [
                {
                    "role": "user",
                    "content": [
                        text_part("Recorded task and instructions (quoted): " + task),
                        *parts,
                        text_part(instruction),
                    ],
                }
            ],
        }
        start = time.monotonic()
        record: dict[str, Any] = {
            "role": role,
            "id": call_id,
            "through": through,
            "attempts": [],
            "model": body["model"],
            "prompt": prompt + FORMAT,
        }
        record.update(request_sha256=digest(body), evidence_ids=list(facts))
        store.save(call_id, record)
        try:
            headers = self.headers.copy()
            incoming = self._incoming_auth.get()
            if incoming:
                headers.setdefault("Authorization", incoming)
            reply = self.client.request(body, headers=headers, attempts=record["attempts"])
            if not 200 <= reply.status < 300:
                record["http_status"] = reply.status
                record["error_body"] = reply.body.decode(errors="replace")[:2000]
                raise MemoryPolicyError(f"Memory writer HTTP {reply.status}")
            payload = _extract_response_payload(reply.body)
            record["status"] = payload.get("status")
            record["incomplete_details"] = payload.get("incomplete_details")
            if payload.get("status") != "completed":
                raise InvalidNotes(f"Memory writer status {payload.get('status')}")
            output = _extract_output_text(payload)
            record["output"] = output
            entries = _parse_and_validate_notes(output, facts)
            return {"entries": entries, "exchange_id": call_id, "through_round": through}
        except Exception as exc:
            record["error"] = str(exc)
            raise
        finally:
            record["seconds"] = time.monotonic() - start
            store.save(call_id, record)
