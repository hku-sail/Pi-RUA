"""Optional ~100-line thin Harbor Bridge adapter over EnvironmentService HTTP endpoints.

Zero reverse dependencies in ``src/pi_rua`` or ``tools/exp_runner``: communicates strictly
over the versioned EnvironmentService HTTP JSON contract.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any
from uuid import uuid4


class HarborEnvironmentBridge:
    """Thin Harbor-compatible client wrapper over a prepared EnvironmentService HTTP URL."""

    def __init__(self, env_url: str, *, timeout_s: float = 120.0) -> None:
        self.env_url = env_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.episode_id: str | None = None
        self.info: dict[str, Any] | None = None
        self._next_sequence: int = 1

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.env_url}/{path.lstrip('/')}"
        headers = {"Content-Type": "application/json"}
        if self.episode_id is not None:
            headers["X-Episode-ID"] = self.episode_id
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"EnvironmentService HTTP {exc.code} on {method} {path}: {detail}") from exc

    def _post_envelope(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self.episode_id is None:
            self.connect()
        assert self.episode_id is not None
        identity = {
            "episode_id": self.episode_id,
            "request_id": uuid4().hex,
            "sequence": self._next_sequence,
        }
        result = self._request("POST", path, {"identity": identity, "payload": payload})
        self._next_sequence += 1
        return result

    def connect(self) -> dict[str, Any]:
        """Bind to the prepared episode and synchronize protocol sequence."""
        info = self._request("GET", "/info")
        self.info = info
        self.episode_id = str(info["episode_id"])
        self._next_sequence = int(info.get("next_sequence", 1))
        return info

    def observe(self, *, cameras: list[str] | None = None, high_resolution: bool = True) -> dict[str, Any]:
        """Capture a fresh snapshot manifest from the environment."""
        return self._post_envelope(
            "/captures",
            {"cameras": cameras, "high_resolution": bool(high_resolution)},
        )

    def step(self, command: dict[str, Any], *, expected_state_version: int) -> dict[str, Any]:
        """Submit one primitive pose/joint/native step."""
        return self._post_envelope(
            "/steps",
            {"command": command, "expected_state_version": int(expected_state_version)},
        )

    def submit_subtask(self, summary: str) -> dict[str, Any]:
        """Submit completion of the current subtask on a sequential_chain (agent_finish) episode."""
        return self._post_envelope("/subtasks/submit", {"summary": str(summary)})

    def finish(self, *, reason: str = "harbor_complete", status: str | None = "success") -> dict[str, Any]:
        """Finalize the episode and return the official outcome payload."""
        return self._post_envelope("/finish", {"reason": reason, "status": status})

    def grade(self) -> dict[str, Any]:
        """Return the finalized Harbor-ready grade summary from /outcome."""
        data = self._request("GET", "/outcome")
        outcome = data.get("outcome") if isinstance(data.get("outcome"), dict) else data
        return {
            "task_success": bool(outcome.get("task_success", False)),
            "reward": float(outcome.get("reward", 1.0 if outcome.get("task_success") else 0.0)),
            "chain_completed_len": outcome.get("chain_completed_len"),
            "oracle_assisted": bool(outcome.get("oracle_assisted", False)),
            "raw_outcome": outcome,
        }
