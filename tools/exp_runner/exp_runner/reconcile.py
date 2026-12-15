"""Compare all attempt ledger usages against saved provider response bytes (legacy & dynamic_worklist)."""

from __future__ import annotations

import gzip
import logging
import re
from pathlib import Path
from typing import Any

from pi_rua.runtime.provider.preflight import extract_terminal_response as provider_response

from .archive import locate_attempt_artifact_root
from .batch import is_dynamic_worklist_run
from .metrics import attempt_requests
from .utils import JsonLines, read_json_optional
from .worklist import parse_attempt_number, sort_attempt_ids

logger = logging.getLogger(__name__)
_ATTEMPT_DIR_RE = re.compile(r"^attempt_\d+$")


def _parse_provider_response_gz(raw_path: Path, *, is_claude: bool) -> tuple[dict[str, Any], bool]:
    """Read and parse a gzipped provider response safely, reusing `traj_store.ingest` when available."""
    try:
        with gzip.open(raw_path, "rb") as fh:
            raw_bytes = fh.read()
    except (OSError, EOFError, ValueError):
        return {}, True

    try:
        from traj_store.ingest import parse_provider_response_usage

        parsed = parse_provider_response_usage(raw_bytes, is_claude=is_claude)
        if parsed.get("usage") is not None or parsed.get("status") not in (None, "empty", "incomplete"):
            return {"status": parsed.get("status"), "usage": parsed.get("usage")}, False
    except ImportError:
        pass
    except Exception as exc:
        logger.debug("traj_store parse_provider_response_usage failed for %s (%s); falling back", raw_path, exc)

    if is_claude:
        try:
            from pi_rua.runtime.provider.protocols.messages import message_response

            msg = message_response(raw_bytes)
            if isinstance(msg, dict):
                return {
                    "status": msg.get("stop_reason") or msg.get("type"),
                    "usage": msg.get("usage"),
                }, False
        except (ImportError, ValueError, TypeError, KeyError, AttributeError) as exc:
            logger.debug("Claude message_response parse failed for %s (%s); falling back to generic parser", raw_path, exc)

    try:
        body = provider_response(raw_bytes)
        return (body if isinstance(body, dict) else {}), False
    except Exception:
        return {}, True


def _reconcile_attempt_sessions(
    *,
    worker_label: str,
    job_id: str,
    attempt_dir: Path,
    art_root: Path | None,
    selected: bool | None = None,
    run_id: str | None = None,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    if art_root is None or not (art_root / "runs").is_dir():
        return checks
    for session in sorted((art_root / "runs").glob("*")):
        if not session.is_dir():
            continue
        ledger = JsonLines(session / "model_metrics.jsonl")
        ledger.refresh()
        requests, _ = attempt_requests(ledger.records)
        for request in requests:
            if ":" not in str(request.get("id", "")):
                continue
            exchange, number = request["id"].rsplit(":", 1)
            attempt_fname = f"attempt_{int(number):03d}.response.gz"
            raw = session / "codex_responses" / exchange / attempt_fname
            is_claude = False
            if not raw.exists():
                for wire_subdir, wire_is_claude in (
                    ("claude_messages", True),
                    ("pi_agent_responses", False),
                ):
                    cand = session / wire_subdir / exchange / attempt_fname
                    if cand.exists():
                        raw = cand
                        is_claude = wire_is_claude
                        break

            raw_present = raw.exists()
            raw_corrupt = False
            if raw_present:
                body, raw_corrupt = _parse_provider_response_gz(raw, is_claude=is_claude)
            else:
                body = {}
            actual = body.get("usage")
            recorded = request.get("usage")
            match_val = False if raw_corrupt else (recorded == actual if raw_present else None)
            entry: dict[str, Any] = {
                "worker": worker_label,
                "job": job_id,
                "attempt": attempt_dir.name,
                "session": session.name,
                "provider_attempt": request["id"],
                "ledger_usage": recorded,
                "provider_usage": actual,
                "raw_present": raw_present,
                "raw_corrupt": raw_corrupt,
                "provider_status": body.get("status"),
                "match": match_val,
                "usage_unknown": not bool(recorded),
            }
            if run_id is not None:
                entry["run_id"] = run_id
            if selected is not None:
                entry["selected"] = selected
            if _ATTEMPT_DIR_RE.match(attempt_dir.name):
                entry["attempt_number"] = parse_attempt_number(attempt_dir.name)
            checks.append(entry)
    return checks


def _reconcile_worker(directory: Path) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    manifest = read_json_optional(directory / "manifest.json")
    for job in manifest.get("jobs", []):
        jdir = directory / "episodes" / job["id"]
        if not jdir.is_dir():
            continue
        for attempt in sorted(jdir.glob("attempt_*")):
            status = read_json_optional(attempt / "status.json")
            art_root = attempt / "artifacts" if status.get("archived") else Path(status.get("scratch", attempt))
            checks.extend(
                _reconcile_attempt_sessions(
                    worker_label=directory.name,
                    job_id=job["id"],
                    attempt_dir=attempt,
                    art_root=art_root,
                )
            )
    return checks


def _resolve_selected_attempt_id_from_facts(jdir: Path, attempt_names: list[str]) -> str | None:
    """Derive selected_attempt_id strictly from authoritative immutable outcome.json files."""
    valid_ids: list[str] = []
    for aid in attempt_names:
        out = read_json_optional(jdir / aid / "outcome.json")
        raw_dec = out.get("decision")
        dec: dict[str, Any] = raw_dec if isinstance(raw_dec, dict) else {}
        if dec.get("classification") in ("success", "task_failure"):
            valid_ids.append(aid)
    return valid_ids[0] if len(valid_ids) == 1 else None


def _reconcile_dynamic_worklist(root: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Reconcile ALL attempts (including retries) in numeric order across a dynamic_worklist run (§8.1)."""
    checks: list[dict[str, Any]] = []
    run_id = manifest.get("run_id")

    for job in manifest.get("jobs", []):
        jid = job["id"]
        jdir = root / "episodes" / jid
        if not jdir.is_dir():
            continue
        attempt_names = sort_attempt_ids(
            p.name for p in jdir.iterdir() if p.is_dir() and _ATTEMPT_DIR_RE.match(p.name)
        )
        # Always derive `selected` from authoritative outcome.json facts (never stale views!)
        selected_aid = _resolve_selected_attempt_id_from_facts(jdir, attempt_names)
        for aid in attempt_names:
            adir = jdir / aid
            status = read_json_optional(adir / "status.json")
            outcome = read_json_optional(adir / "outcome.json")
            archive_commit = read_json_optional(adir / "archive_commit.json")
            art_root = locate_attempt_artifact_root(adir, status=status, archive_commit=archive_commit)
            slot_label = str(outcome.get("slot_id") or status.get("slot_id") or root.name)
            checks.extend(
                _reconcile_attempt_sessions(
                    worker_label=slot_label,
                    job_id=jid,
                    attempt_dir=adir,
                    art_root=art_root,
                    selected=(aid == selected_aid) if selected_aid is not None else False,
                    run_id=run_id,
                )
            )
    return checks


def reconcile(directory: str | Path) -> dict[str, Any]:
    root = Path(directory).resolve()
    experiment = read_json_optional(root / "experiment.json")
    manifest = read_json_optional(root / "manifest.json")
    checks: list[dict[str, Any]] = []
    if is_dynamic_worklist_run(experiment, manifest):
        checks.extend(_reconcile_dynamic_worklist(root, manifest))
    elif experiment and isinstance(experiment.get("workers"), list):
        for worker in experiment["workers"]:
            wdir = Path(worker["directory"])
            if not wdir.is_dir():
                wdir = root / Path(worker["directory"]).name
            checks.extend(_reconcile_worker(wdir))
    else:
        checks.extend(_reconcile_worker(root))
    return {
        "checks": checks,
        "mismatches": sum(c["match"] is False for c in checks),
        "missing_raw": sum(not c["raw_present"] for c in checks),
        "unknown_usage": sum(c["usage_unknown"] for c in checks),
    }
