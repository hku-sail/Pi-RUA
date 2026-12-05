"""Pure-Python Trace Viewer study and episode builders for work_dirs, raw sessions, ATIF, and Parquet stores."""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from exp_runner.archive import locate_attempt_artifact_root, locate_attempt_atif_source
from exp_runner.run_store.projector import JobSnapshot, project_dynamic_run
from traj_store.ingest.wire_claude import parse_claude_response_body
from traj_store.ingest.wire_codex import parse_responses_body
from traj_store.reader import (
    detect_source_kind,
    list_episode_wire_files,
    list_store_episodes,
    load_episode_bundle,
    load_episode_media,
    read_episode_wire_request,
)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


RAW_RECORDS = frozenset(
    {
        "trajectory.jsonl",
        "tools.json",
        "effective_prompt.md",
        "result.json",
        "native_outcome.json",
        "episode_outcome.json",
        "train.jsonl",
        "model_metrics.jsonl",
        "trajectory.json",
    }
)

EXTERNAL_CAMS = ("agentview", "triangulate_agentview", "scene", "render_camera")
WRIST_CAMS = ("robot0_eye_in_hand", "triangulate_robot0_eye_in_hand", "front", "base_camera")
TRACKED_TOOLS = frozenset(
    {
        "move",
        "grasp",
        "release",
        "hold",
        "capture_scene",
        "view_env_state",
        "wait_for_tool",
        "wait_for_tools",
        "get_tool_result",
        "locate",
    }
)
_ATTEMPT_RE = re.compile(r"^attempt_(\d+)$")
_EXCHANGE_RE = re.compile(r"^exchange_(\d+)$")
_WIRE_FILE_RE = re.compile(r"^wire_(\d+)(_effective)?\.json$")
_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def sanitize_id(raw: Any) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", str(raw))


def parse_attempt_number(name: str) -> int:
    m = _ATTEMPT_RE.match(str(name or ""))
    return int(m.group(1)) if m else -1


def sort_attempt_names_numeric(names: list[str]) -> list[str]:
    valid = [n for n in names if _ATTEMPT_RE.match(n)]
    return sorted(valid, key=parse_attempt_number)


def read_json_safe(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_gz_json_safe(path: Path) -> Any:
    try:
        raw = path.read_bytes()
        if path.suffix == ".gz":
            raw = gzip.decompress(raw)
        return json.loads(raw.decode("utf-8", errors="replace"))
    except (OSError, EOFError, ValueError):
        return None


def read_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def to_timestamp(val: Any) -> float:
    if isinstance(val, (int, float)) and math.isfinite(val):
        return float(val)
    if isinstance(val, str) and val:
        try:
            dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
            return dt.timestamp()
        except ValueError:
            return 0.0
    return 0.0


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def is_dynamic_worklist(exp: Any, manifest: Any) -> bool:
    for doc in (exp, manifest):
        if isinstance(doc, dict) and doc.get("scheduler") == "dynamic_worklist" and doc.get("layout_version") == 2:
            return True
    return False


def is_work_dir(root: Path) -> bool:
    if not root.is_dir():
        return False
    if (root / "experiment.json").is_file() or (root / "summary.json").is_file():
        return True
    manifest = read_json_safe(root / "manifest.json")
    return isinstance(manifest, dict) and isinstance(manifest.get("jobs"), list)


def is_traj_store_source(root: Path) -> bool:
    return detect_source_kind(root) in ("parquet_store", "atif_store", "atif_dir", "raw_session")


def _locate_attempt_artifacts_root(attempt_dir: Path, status: dict[str, Any], archive_commit: Any) -> Path:
    commit_dict = archive_commit if isinstance(archive_commit, dict) else None
    located = locate_attempt_artifact_root(attempt_dir, status=status, archive_commit=commit_dict)
    if located is not None:
        return located
    local_art = attempt_dir / "artifacts"
    if (local_art / "runs").is_dir():
        return local_art
    scratch = status.get("scratch")
    if isinstance(scratch, str) and scratch and Path(scratch).is_dir():
        return Path(scratch)
    return local_art


def _find_session_dir(artifacts_root: Path) -> Path | None:
    runs_root = artifacts_root / "runs"
    if not runs_root.is_dir():
        return None
    try:
        names = sorted(p.name for p in runs_root.iterdir() if p.is_dir())
    except OSError:
        return None
    return (runs_root / names[-1]) if names else None


def _find_atif_source_for_attempt(
    run_root: Path,
    attempt_dir: Path,
    archive_commit: Any,
    *,
    run_id: str | None = None,
    job_id: str | None = None,
    attempt_id: str | None = None,
) -> tuple[Path, str | None] | None:
    return locate_attempt_atif_source(
        run_root,
        attempt_dir,
        archive_commit if isinstance(archive_commit, dict) else None,
        run_id=run_id,
        job_id=job_id,
        attempt_id=attempt_id,
    )


def _inspect_dynamic_attempt(
    root: Path,
    manifest: dict[str, Any],
    jid: str,
    job_root: Path,
    aid: str,
) -> dict[str, Any]:
    att_dir = job_root / aid
    st_raw = read_json_safe(att_dir / "status.json")
    st: dict[str, Any] = st_raw if isinstance(st_raw, dict) else {}
    outcome_raw = read_json_safe(att_dir / "outcome.json")
    outcome: dict[str, Any] | None = outcome_raw if isinstance(outcome_raw, dict) else None
    archive_commit = read_json_safe(att_dir / "archive_commit.json")
    dec = _as_dict(outcome.get("decision")) if outcome else {}
    cls = dec.get("classification") or st.get("classification")

    art_root = _locate_attempt_artifacts_root(att_dir, st, archive_commit)
    session_dir = _find_session_dir(art_root)
    run_id_str = str(manifest.get("run_id") or "") or None
    atif_loc = (
        None
        if session_dir is not None
        else _find_atif_source_for_attempt(
            root,
            att_dir,
            archive_commit,
            run_id=run_id_str,
            job_id=jid,
            attempt_id=aid,
        )
    )
    return {
        "attemptId": aid,
        "attemptNumber": parse_attempt_number(aid),
        "attemptDir": att_dir,
        "status": st,
        "outcome": outcome,
        "classification": cls,
        "sessionDir": session_dir,
        "atifDir": atif_loc[0] if atif_loc is not None else None,
        "atifEpisodeKey": atif_loc[1] if atif_loc is not None else None,
    }


def _build_dynamic_job_entries(
    root: Path,
    manifest: dict[str, Any],
    job: dict[str, Any],
    idx: int,
    job_snap: JobSnapshot | None,
    task_map: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    jid = str(job["id"])
    job_root = root / "episodes" / jid
    attempt_names = sort_attempt_names_numeric([p.name for p in job_root.iterdir()]) if job_root.is_dir() else []
    attempt_infos = [_inspect_dynamic_attempt(root, manifest, jid, job_root, aid) for aid in attempt_names]

    job_state = str(job_snap.state) if job_snap is not None else "PENDING"
    selected_attempt_id = job_snap.selected_attempt_id if job_snap is not None else None

    with_source = [a for a in attempt_infos if a["sessionDir"] is not None or a["atifDir"] is not None]
    if not with_source:
        return None, []

    selected_info = (
        next((a for a in attempt_infos if a["attemptId"] == selected_attempt_id), None)
        if selected_attempt_id
        else None
    )
    chosen = (
        next((a for a in with_source if a["attemptId"] == selected_attempt_id), None)
        if selected_attempt_id
        else None
    ) or with_source[-1]
    selected_session_missing = bool(selected_attempt_id and chosen["attemptId"] != selected_attempt_id)

    tmeta = task_map.get(str(job.get("task") or ""), {})
    m_model = manifest.get("model")
    model_fallback = m_model.get("model") if isinstance(m_model, dict) else m_model
    m_base = manifest.get("baseline")
    baseline_name = m_base.get("name") if isinstance(m_base, dict) else (m_base or "baseline")
    base_meta: dict[str, Any] = {
        "isDynamic": True,
        "runId": manifest.get("run_id"),
        "jobId": jid,
        "jobState": job_state,
        "selectedAttemptId": selected_attempt_id,
        "selectedOutcome": selected_info["outcome"] if selected_info else None,
        "selectedSessionMissing": selected_session_missing,
        "modelFallback": model_fallback,
        "baselineName": baseline_name or "baseline",
        "initIndex": tmeta.get("initial_state_index", job.get("seed", idx)),
        "allAttempts": [
            {
                "attempt_id": a["attemptId"],
                "attempt_number": a["attemptNumber"],
                "selected": a["attemptId"] == selected_attempt_id,
                "classification": a["classification"],
                "has_session": bool(a["sessionDir"] or a["atifDir"]),
                "episode_key": sanitize_id(f"{jid}__{a['attemptId']}"),
            }
            for a in attempt_infos
        ],
    }

    primary: dict[str, Any] = {
        "episodeId": sanitize_id(jid),
        "attemptId": chosen["attemptId"],
        "isHistoricalAttempt": False,
        "job": job,
        "taskMeta": tmeta,
        "status": chosen["status"],
        "outcome": chosen["outcome"],
        "sessionDir": chosen["sessionDir"],
        "atifDir": chosen["atifDir"],
        "atifEpisodeKey": chosen.get("atifEpisodeKey"),
        **base_meta,
    }
    all_entries = [primary]
    for info in with_source:
        all_entries.append(
            {
                "episodeId": sanitize_id(f"{jid}__{info['attemptId']}"),
                "attemptId": info["attemptId"],
                "isHistoricalAttempt": True,
                "job": job,
                "taskMeta": tmeta,
                "status": info["status"],
                "outcome": info["outcome"],
                "sessionDir": info["sessionDir"],
                "atifDir": info["atifDir"],
                "atifEpisodeKey": info.get("atifEpisodeKey"),
                **base_meta,
            }
        )
    return primary, all_entries


def collect_dynamic_entries(
    root: Path,
    manifest: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Collect authoritative dynamic_worklist v2 episodes using `project_dynamic_run`."""
    jobs = manifest.get("jobs")
    if not isinstance(jobs, list):
        return [], [], False

    snapshot = project_dynamic_run(
        root,
        manifest=manifest,
        liveness="none",
        trust_consistent_views=True,
    )
    task_map = {str(t["id"]): t for t in (manifest.get("tasks") or []) if isinstance(t, dict) and "id" in t}
    entries: list[dict[str, Any]] = []
    all_attempt_entries: list[dict[str, Any]] = []

    for idx, job in enumerate(jobs):
        if not isinstance(job, dict) or not job.get("id"):
            continue
        jid = str(job["id"])
        primary, job_attempts = _build_dynamic_job_entries(
            root,
            manifest,
            job,
            idx,
            snapshot.jobs_by_id.get(jid),
            task_map,
        )
        if primary is not None:
            entries.append(primary)
            all_attempt_entries.extend(job_attempts)

    dynamic_complete = snapshot.run_state == "completed" and snapshot.counts.archive_pending == 0
    return entries, all_attempt_entries, dynamic_complete


def _locate_worker_session_dir(att_dir: Path, st: dict[str, Any]) -> Path | None:
    archived_root = att_dir / "artifacts"
    if st.get("archived"):
        return _find_session_dir(archived_root)
    scratch = st.get("scratch")
    if isinstance(scratch, str) and scratch:
        found = _find_session_dir(Path(scratch))
        if found is not None:
            return found
    return _find_session_dir(archived_root)


def collect_worker_entries(worker_dir: Path) -> list[dict[str, Any]]:
    manifest = read_json_safe(worker_dir / "manifest.json")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("jobs"), list):
        return []
    task_map = {str(t["id"]): t for t in (manifest.get("tasks") or []) if isinstance(t, dict) and "id" in t}
    m_model = manifest.get("model")
    model_fallback = m_model.get("model") if isinstance(m_model, dict) else m_model
    m_base = manifest.get("baseline")
    baseline_name = m_base.get("name") if isinstance(m_base, dict) else (m_base or "baseline")
    items: list[dict[str, Any]] = []

    for idx, job in enumerate(manifest["jobs"]):
        if not isinstance(job, dict) or not job.get("id"):
            continue
        job_root = worker_dir / "episodes" / str(job["id"])
        if not job_root.is_dir():
            continue
        attempts = sort_attempt_names_numeric([p.name for p in job_root.iterdir()])
        if not attempts:
            continue
        latest = attempts[-1]
        att_dir = job_root / latest
        st_raw = read_json_safe(att_dir / "status.json")
        st: dict[str, Any] = st_raw if isinstance(st_raw, dict) else {}
        session_dir = _locate_worker_session_dir(att_dir, st)
        atif_source = (
            None
            if session_dir is not None
            else _find_atif_source_for_attempt(
                worker_dir,
                att_dir,
                read_json_safe(att_dir / "archive_commit.json"),
                run_id=str(manifest.get("run_id") or "") or None,
                job_id=str(job.get("id") or "") or None,
                attempt_id=latest,
            )
        )
        atif_dir = atif_source[0] if atif_source is not None else None
        atif_ep_key = atif_source[1] if atif_source is not None else None
        if session_dir is None and atif_dir is None:
            continue
        tmeta = task_map.get(str(job.get("task") or ""), {})
        ep_id = sanitize_id(f"{job['id']}_{latest}" if len(attempts) > 1 else job["id"])
        items.append(
            {
                "episodeId": ep_id,
                "attemptId": latest,
                "isHistoricalAttempt": False,
                "isDynamic": False,
                "job": job,
                "taskMeta": tmeta,
                "status": st,
                "outcome": None,
                "sessionDir": session_dir,
                "atifDir": atif_dir,
                "atifEpisodeKey": atif_ep_key,
                "modelFallback": model_fallback,
                "baselineName": baseline_name or "baseline",
                "initIndex": tmeta.get("initial_state_index", job.get("seed", idx)),
            }
        )
    return items


def discover_workdir_episodes(root: Path) -> dict[str, Any]:
    exp = read_json_safe(root / "experiment.json")
    manifest_raw = read_json_safe(root / "manifest.json")
    manifest: dict[str, Any] = manifest_raw if isinstance(manifest_raw, dict) else {}
    if is_dynamic_worklist(exp, manifest):
        entries, all_attempts, dyn_complete = collect_dynamic_entries(root, manifest)
        return {
            "meta": exp or manifest,
            "entries": entries,
            "allAttemptEntries": all_attempts,
            "isDynamic": True,
            "dynamicRunComplete": dyn_complete,
        }
    if isinstance(exp, dict) and isinstance(exp.get("workers"), list):
        entries: list[dict[str, Any]] = []
        for w in exp["workers"]:
            if not isinstance(w, dict) or not w.get("directory"):
                continue
            wdir = Path(str(w["directory"]))
            if not wdir.is_dir():
                wdir = root / wdir.name
            entries.extend(collect_worker_entries(wdir))
        return {
            "meta": exp,
            "entries": entries,
            "allAttemptEntries": entries,
            "isDynamic": False,
            "dynamicRunComplete": False,
        }
    entries = collect_worker_entries(root)
    return {
        "meta": exp or manifest,
        "entries": entries,
        "allAttemptEntries": entries,
        "isDynamic": False,
        "dynamicRunComplete": False,
    }


def _contained_file(candidate: Path, base: Path) -> Path | None:
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    if not resolved.is_relative_to(base) or not resolved.is_file():
        return None
    return resolved


def index_session_media(session_dir: Path) -> dict[str, Path]:
    media: dict[str, Path] = {}
    base = session_dir.resolve()
    for sub in ("images", "environment/artifacts/images", "environment/images"):
        d = session_dir / sub
        try:
            d_resolved = d.resolve()
        except OSError:
            continue
        if not d_resolved.is_relative_to(base) or not d_resolved.is_dir():
            continue
        try:
            children = list(d.iterdir())
        except OSError:
            continue
        for p in children:
            if p.suffix.lower() not in _IMAGE_EXTS or p.name in media:
                continue
            resolved = _contained_file(p, base)
            if resolved is not None:
                media[p.name] = resolved
    mp4 = _contained_file(session_dir / "environment" / "native" / "recording.mp4", base)
    if mp4 is not None:
        media["rollout.mp4"] = mp4
    return media


def _vec_dist3(a: Any, b: Any) -> float | None:
    if not isinstance(a, list) or not isinstance(b, list) or len(a) < 3 or len(b) < 3:
        return None
    try:
        d = math.dist((float(a[0]), float(a[1]), float(a[2])), (float(b[0]), float(b[1]), float(b[2])))
        return d if math.isfinite(d) else None
    except (TypeError, ValueError):
        return None


def _vec4(v: Any) -> list[float] | None:
    if not isinstance(v, list) or len(v) < 4:
        return None
    try:
        q = [float(v[0]), float(v[1]), float(v[2]), float(v[3])]
        return q if all(math.isfinite(x) for x in q) else None
    except (TypeError, ValueError):
        return None


def _quat_angle_rad(a: Any, b: Any) -> float | None:
    qa, qb = _vec4(a), _vec4(b)
    if qa is None or qb is None:
        return None
    na = math.sqrt(sum(x * x for x in qa))
    nb = math.sqrt(sum(x * x for x in qb))
    if na < 1e-8 or nb < 1e-8:
        return None
    dot = abs(sum(x * y for x, y in zip(qa, qb, strict=True)) / (na * nb))
    ang = 2.0 * math.acos(min(1.0, dot))
    return ang if math.isfinite(ang) else None


def resolve_camera_slots(imgs: dict[str, str | None]) -> tuple[str | None, str | None, str | None, str | None]:
    ext_key = next((k for k in EXTERNAL_CAMS if imgs.get(k)), None)
    wrist_key = next((k for k in WRIST_CAMS if imgs.get(k)), None)
    known = set(EXTERNAL_CAMS) | set(WRIST_CAMS)
    extras = [k for k, v in imgs.items() if v and k not in known]
    if not ext_key and extras:
        ext_key = extras.pop(0)
    if not wrist_key and extras:
        wrist_key = extras.pop(0)
    ext_url = imgs.get(ext_key) if ext_key else None
    wrist_url = imgs.get(wrist_key) if (wrist_key and wrist_key != ext_key) else None
    return ext_url, wrist_url, ext_key, (wrist_key if wrist_key != ext_key else None)


def _extract_execution_feedback(
    fb: dict[str, Any],
    tool_name: Any,
    arm: dict[str, Any],
    ctrl_pose: dict[str, Any],
) -> dict[str, Any]:
    fb_arms = _as_dict(fb.get("arms"))
    raw_arm_fb = fb_arms.get("arm") or (next(iter(fb_arms.values()), None) if fb_arms else None)
    arm_fb: dict[str, Any] = raw_arm_fb if isinstance(raw_arm_fb, dict) else {}

    t_pos = arm_fb.get("target_position")
    if not isinstance(t_pos, list):
        tp = arm_fb.get("target_pose")
        t_pos = tp[:3] if isinstance(tp, list) else None
    a_pos = arm_fb.get("actual_position")
    if not isinstance(a_pos, list):
        ap = arm_fb.get("actual_pose")
        a_pos = ap[:3] if isinstance(ap, list) else ctrl_pose.get("position")

    pose_reached = arm_fb.get("pose_reached")
    if not isinstance(pose_reached, bool):
        fb_pr = fb.get("pose_reached")
        fb_tr = fb.get("targets_reached")
        pose_reached = fb_pr if isinstance(fb_pr, bool) else (fb_tr if isinstance(fb_tr, bool) else None)

    act_grip = arm_fb.get("actual_gripper")
    if not isinstance(act_grip, (int, float)):
        act_grip = arm.get("gripper") if isinstance(arm.get("gripper"), (int, float)) else None

    return {
        "tool": tool_name or fb.get("action") or "act",
        "profile": fb.get("profile"),
        "target_position": t_pos,
        "actual_position": a_pos,
        "target_quaternion": _vec4(arm_fb.get("target_quaternion")),
        "actual_quaternion": _vec4(arm_fb.get("actual_quaternion")) or _vec4(ctrl_pose.get("quaternion")),
        "position_error_m": arm_fb["position_error_m"] if isinstance(arm_fb.get("position_error_m"), (int, float)) else None,
        "position_tolerance_m": arm_fb["position_tolerance_m"] if isinstance(arm_fb.get("position_tolerance_m"), (int, float)) else None,
        "orientation_error_rad": arm_fb["orientation_error_rad"] if isinstance(arm_fb.get("orientation_error_rad"), (int, float)) else None,
        "orientation_tolerance_rad": arm_fb["orientation_tolerance_rad"] if isinstance(arm_fb.get("orientation_tolerance_rad"), (int, float)) else None,
        "pose_reached": pose_reached,
        "steps_executed": fb.get("steps_executed") if fb.get("steps_executed") is not None else fb.get("executed_native_steps"),
        "requested_steps": fb.get("requested_max_steps") if fb.get("requested_max_steps") is not None else fb.get("requested_steps"),
        "stop_reason": fb.get("stop_reason"),
        "stop_evidence": fb.get("stop_evidence") if isinstance(fb.get("stop_evidence"), dict) else None,
        "target_gripper": arm_fb["target_gripper"] if isinstance(arm_fb.get("target_gripper"), (int, float)) else None,
        "actual_gripper": act_grip,
        "no_execution": bool(fb.get("no_execution")),
    }


def _collect_event_images(
    ev: dict[str, Any],
    cal: dict[str, Any],
    to_url: Callable[[Any], str | None],
) -> dict[str, str | None]:
    imgs: dict[str, str | None] = {}
    for img in ev.get("images") or []:
        if isinstance(img, dict) and img.get("path"):
            imgs[str(img.get("name") or "")] = to_url(img["path"])
    for cam, val in cal.items():
        if isinstance(val, dict) and val.get("image_path") and not imgs.get(cam):
            imgs[str(cam)] = to_url(val["image_path"])
    return imgs


def extract_frames_from_events(
    events: list[dict[str, Any]],
    ep_id: str,
    media_map: dict[str, Path],
) -> list[dict[str, Any]]:
    def to_url(p: Any) -> str | None:
        if not p:
            return None
        base = Path(str(p)).name
        return f"/media/{ep_id}/{base}" if base in media_map else None

    frames: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ev in events:
        if ev.get("type") != "ToolResult":
            continue
        payload = _as_dict(ev.get("output"))
        cal = _as_dict(payload.get("camera_calibration"))
        imgs = _collect_event_images(ev, cal, to_url)
        ext_url, wrist_url, ext_cam, wrist_cam = resolve_camera_slots(imgs)
        if not ext_url and not wrist_url:
            continue

        snap = payload.get("snapshot_id")
        key = f"{snap}|{ext_url}|{wrist_url}"
        if key in seen:
            continue
        seen.add(key)

        state = _as_dict(payload.get("state"))
        arms = _as_dict(state.get("arms"))
        arm = _as_dict(arms.get("arm"))
        ctrl_pose = _as_dict(arm.get("control_pose"))
        tool_name = ev.get("tool_name")

        fb = payload.get("feedback")
        execution = _extract_execution_feedback(fb, tool_name, arm, ctrl_pose) if isinstance(fb, dict) else None
        locate = (
            {
                "method": payload.get("method") or "triangulate",
                "coordinate_order": payload.get("coordinate_order") or "row_col",
                "source_snapshot_id": snap,
                "source_state_version": payload.get("state_version"),
                "observations": payload["observations"] if isinstance(payload.get("observations"), list) else [],
                "geometry": payload.get("geometry"),
            }
            if (tool_name == "locate" or payload.get("method") == "triangulate")
            else None
        )

        ext_cal_size = _as_dict(cal.get(ext_cam or "") or cal.get("agentview")).get("image_size")
        wrist_cal_size = _as_dict(cal.get(wrist_cam or "") or cal.get("robot0_eye_in_hand")).get("image_size")
        image_sizes = {"external": ext_cal_size, "wrist": wrist_cal_size} if (ext_cal_size or wrist_cal_size) else None

        frames.append(
            {
                "index": len(frames),
                "simulation_frame": payload.get("image_state_version")
                if payload.get("image_state_version") is not None
                else state.get("native_steps"),
                "snapshot_id": snap,
                "tool_name": tool_name,
                "remaining_steps": payload.get("remaining_steps"),
                "observation": {**state, "eef_pos": ctrl_pose.get("position")},
                "action": None,
                "execution": execution,
                "locate": locate,
                "image_sizes": image_sizes,
                "external_image": ext_url,
                "wrist_image": wrist_url,
            }
        )
    return frames


def _frame_stage(frame: dict[str, Any]) -> str:
    return str((frame.get("execution") or {}).get("tool") or frame.get("tool_name") or "")


def select_storyboard_frames(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    non_loc = [f for f in frames if f.get("external_image") and _frame_stage(f) != "locate"]
    visual = non_loc if non_loc else [f for f in frames if f.get("external_image") or f.get("wrist_image")]
    if not visual:
        return []
    picked: dict[int, dict[str, Any]] = {}
    seen_urls: set[str] = set()

    def add(frame: dict[str, Any] | None, tag: str) -> None:
        if not frame or frame["index"] in picked:
            return
        url = frame.get("external_image") or frame.get("wrist_image")
        if not url or url in seen_urls:
            return
        seen_urls.add(url)
        obs = frame.get("observation") or {}
        picked[frame["index"]] = {
            "index": frame["index"],
            "step": obs.get("native_steps") if obs.get("native_steps") is not None else frame.get("simulation_frame"),
            "stage": _frame_stage(frame) or "observe",
            "tag": tag,
            "url": url,
        }

    add(visual[0], "Start")
    for stage, tag in (("move", "Approach"), ("grasp", "Grasp"), ("release", "Release")):
        match = next((f for f in visual if _frame_stage(f) == stage), None)
        add(match, tag)
    add(visual[-1], "End")

    unique_urls = {f.get("external_image") or f.get("wrist_image") for f in visual}
    unique_urls.discard(None)
    target_count = min(5, len(unique_urls))
    _fill_storyboard_slots(visual, picked, target_count, add)
    return sorted(picked.values(), key=lambda x: x["index"])[:5]


def _fill_storyboard_slots(
    visual: list[dict[str, Any]],
    picked: dict[int, dict[str, Any]],
    target_count: int,
    add: Callable[[dict[str, Any] | None, str], None],
) -> None:
    if len(picked) < target_count:
        denom = target_count - 1 or 1
        for slot in range(1, target_count):
            if len(picked) >= target_count:
                break
            idx = min(len(visual) - 1, round((slot / denom) * (len(visual) - 1)))
            cand = visual[idx]
            add(cand, _frame_stage(cand) or f"F{cand['index']}")
    if len(picked) < target_count:
        for cand in visual:
            if len(picked) >= target_count:
                break
            add(cand, _frame_stage(cand) or f"F{cand['index']}")


class _QualityAccumulator:
    """Mutable accumulator keeping `summarize_quality` linear and low-complexity."""

    def __init__(self) -> None:
        self.prev_pos: list[float] | None = None
        self.prev_quat: list[float] | None = None
        self.prev_move_target: list[float] | None = None
        self.prev_move_target_quat: list[float] | None = None
        self.path_length = 0.0
        self.move_count = 0
        self.unreached_moves = 0
        self.low_motion = 0
        self.repeated_targets = 0
        self.grasp_count = 0
        self.release_count = 0
        self.hold_count = 0
        self.locate_count = 0
        self.invalid_locates = 0
        self.both_cams = 0
        self.min_gripper: float | None = None
        self.max_gripper: float | None = None
        self.pos_errors_mm: list[float] = []

    def _update_motion(self, obs: dict[str, Any], exec_fb: dict[str, Any]) -> tuple[float | None, float | None]:
        pos = obs.get("eef_pos")
        delta_m: float | None = None
        if isinstance(pos, list) and len(pos) >= 3:
            if self.prev_pos is not None:
                delta_m = _vec_dist3(pos, self.prev_pos)
                if delta_m is not None:
                    self.path_length += delta_m
            self.prev_pos = pos

        arms_ctrl = ((obs.get("arms") or {}).get("arm") or {}).get("control_pose") or {}
        quat = _vec4(exec_fb.get("actual_quaternion")) or _vec4(arms_ctrl.get("quaternion"))
        delta_rot: float | None = None
        if quat is not None:
            if self.prev_quat is not None:
                delta_rot = _quat_angle_rad(quat, self.prev_quat)
            self.prev_quat = quat
        stop_ev = _as_dict(exec_fb.get("stop_evidence"))
        if delta_rot is None and isinstance(stop_ev.get("total_rotation_rad"), (int, float)):
            delta_rot = float(stop_ev["total_rotation_rad"])
        return delta_m, delta_rot

    def _update_gripper(self, obs: dict[str, Any]) -> None:
        grip = ((obs.get("arms") or {}).get("arm") or {}).get("gripper")
        if isinstance(grip, (int, float)) and math.isfinite(grip):
            gf = float(grip)
            self.min_gripper = gf if self.min_gripper is None else min(self.min_gripper, gf)
            self.max_gripper = gf if self.max_gripper is None else max(self.max_gripper, gf)

    def _record_move(self, exec_fb: dict[str, Any], delta_m: float | None, delta_rot: float | None) -> None:
        self.move_count += 1
        if exec_fb.get("pose_reached") is False:
            self.unreached_moves += 1
        if isinstance(exec_fb.get("position_error_m"), (int, float)):
            self.pos_errors_mm.append(float(exec_fb["position_error_m"]) * 1000.0)
        rot_small = delta_rot is None or delta_rot < 0.05
        if delta_m is not None and delta_m < 0.01 and rot_small:
            self.low_motion += 1
        target = exec_fb.get("target_position")
        target_quat = _vec4(exec_fb.get("target_quaternion"))
        if isinstance(target, list) and self.prev_move_target is not None:
            t_gap = _vec_dist3(target, self.prev_move_target)
            tq_gap = (
                _quat_angle_rad(target_quat, self.prev_move_target_quat)
                if (target_quat and self.prev_move_target_quat)
                else None
            )
            if t_gap is not None and t_gap < 0.002 and (tq_gap is None or tq_gap < 0.05):
                self.repeated_targets += 1
        if isinstance(target, list):
            self.prev_move_target = target
        if target_quat is not None:
            self.prev_move_target_quat = target_quat

    def consume(self, frame: dict[str, Any]) -> None:
        if frame.get("external_image") and frame.get("wrist_image"):
            self.both_cams += 1
        obs = frame.get("observation") or {}
        exec_fb = frame.get("execution") or {}
        delta_m, delta_rot = self._update_motion(obs, exec_fb)
        self._update_gripper(obs)
        stage = _frame_stage(frame)
        if stage == "move":
            self._record_move(exec_fb, delta_m, delta_rot)
        elif stage == "grasp":
            self.grasp_count += 1
        elif stage == "release":
            self.release_count += 1
        elif stage == "hold":
            self.hold_count += 1
        elif stage == "locate" or frame.get("locate"):
            self.locate_count += 1
            if ((frame.get("locate") or {}).get("geometry") or {}).get("valid") is False:
                self.invalid_locates += 1


def _compute_quality_flags(acc: _QualityAccumulator, frame_count: int, *, has_video: bool, ended: bool | None) -> list[str]:
    checks = (
        (frame_count == 0, "no_frames"),
        (not has_video, "no_video"),
        (acc.unreached_moves > 0, "unreached_moves"),
        (acc.repeated_targets > 0, "repeated_targets"),
        (acc.low_motion > 0, "low_motion"),
        (frame_count > 0 and acc.grasp_count == 0, "no_grasp"),
        (acc.invalid_locates > 0, "invalid_locate"),
        (ended is False, "not_ended"),
    )
    return [flag for cond, flag in checks if cond]


def summarize_quality(frames: list[dict[str, Any]], *, has_video: bool) -> dict[str, Any]:
    acc = _QualityAccumulator()
    for frame in frames:
        acc.consume(frame)

    ended: bool | None = None
    for f in reversed(frames):
        val = (f.get("observation") or {}).get("ended")
        if isinstance(val, bool):
            ended = val
            break

    max_err = round(max(acc.pos_errors_mm), 1) if acc.pos_errors_mm else None
    mean_err = round(sum(acc.pos_errors_mm) / len(acc.pos_errors_mm), 1) if acc.pos_errors_mm else None
    flags = _compute_quality_flags(acc, len(frames), has_video=has_video, ended=ended)
    return {
        "close_actions": acc.grasp_count if frames else None,
        "low_motion_actions": acc.low_motion if frames else None,
        "quality": {
            "frame_count": len(frames),
            "both_cameras_frames": acc.both_cams,
            "physical_actions": acc.move_count + acc.grasp_count + acc.release_count + acc.hold_count,
            "move_count": acc.move_count,
            "unreached_moves": acc.unreached_moves,
            "low_motion_actions": acc.low_motion,
            "repeated_targets": acc.repeated_targets,
            "grasp_count": acc.grasp_count,
            "release_count": acc.release_count,
            "hold_count": acc.hold_count,
            "locate_count": acc.locate_count,
            "invalid_locates": acc.invalid_locates,
            "max_pos_error_mm": max_err,
            "mean_pos_error_mm": mean_err,
            "path_length_m": round(acc.path_length, 3) if frames else None,
            "min_gripper": round(acc.min_gripper, 3) if acc.min_gripper is not None else None,
            "max_gripper": round(acc.max_gripper, 3) if acc.max_gripper is not None else None,
            "has_video": has_video,
            "ended": ended,
            "flags": flags,
        },
        "storyboard": select_storyboard_frames(frames),
    }


def _parse_chat_sse_fallback(text: str) -> dict[str, Any]:
    answer: dict[str, Any] = {"role": "assistant", "content": "", "reasoning_content": ""}
    calls: dict[int, dict[str, Any]] = {}
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            ev = json.loads(payload)
        except ValueError:
            continue
        if not isinstance(ev, dict) or not isinstance(ev.get("choices"), list):
            continue
        for ch in ev["choices"]:
            delta = (ch or {}).get("delta") or {}
            if delta.get("content"):
                answer["content"] += str(delta["content"])
            if delta.get("reasoning_content"):
                answer["reasoning_content"] += str(delta["reasoning_content"])
            _merge_chat_tool_deltas(calls, delta.get("tool_calls") or [])
    if calls:
        answer["tool_calls"] = [calls[k] for k in sorted(calls)]
    if answer["content"] or answer["reasoning_content"] or calls:
        return {"kind": "chat", "message": answer}
    return {"kind": "unknown"}


def _merge_chat_tool_deltas(calls: dict[int, dict[str, Any]], deltas: list[Any]) -> None:
    for tc in deltas:
        if not isinstance(tc, dict):
            continue
        idx = int(tc.get("index") or 0)
        cur = calls.setdefault(idx, {"id": "", "function": {"name": "", "arguments": ""}})
        if tc.get("id"):
            cur["id"] += str(tc["id"])
        fn = tc.get("function") or {}
        if fn.get("name"):
            cur["function"]["name"] += str(fn["name"])
        if fn.get("arguments"):
            cur["function"]["arguments"] += str(fn["arguments"])


def _parse_provider_response(raw_bytes: bytes, *, is_claude: bool) -> dict[str, Any]:
    """Decode saved response bytes reusing traj_store's Codex/Claude parsers (plus Chat Completions fallback)."""
    if is_claude:
        parsed_c = parse_claude_response_body(raw_bytes)
        if parsed_c.content_blocks:
            return {"kind": "messages", "content": parsed_c.content_blocks, "stop_reason": parsed_c.stop_reason}
    parsed_x = parse_responses_body(raw_bytes)
    if parsed_x.output_items:
        return {"kind": "responses", "output": parsed_x.output_items, "status": parsed_x.status}

    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if text.startswith("{"):
        try:
            val = json.loads(text)
        except ValueError:
            return {"kind": "unknown"}
        if isinstance(val, dict) and isinstance(val.get("choices"), list) and val["choices"]:
            msg = val["choices"][0].get("message") or val
            return {"kind": "chat", "message": msg}
        return {"kind": "unknown"}
    if text.startswith("data:") or text.startswith("event:"):
        return _parse_chat_sse_fallback(text)
    return {"kind": "unknown"}


def _normalize_anthropic_blocks(role: str, blocks: Any, ex_name: str) -> list[dict[str, Any]]:
    if not isinstance(blocks, list):
        return [{"role": role, "content": blocks if blocks is not None else "", "viewer_exchange": ex_name}]
    if role == "assistant":
        return [_normalize_anthropic_assistant_blocks(blocks, ex_name)]
    return _normalize_anthropic_user_blocks(role, blocks, ex_name)


def _normalize_anthropic_assistant_blocks(blocks: list[Any], ex_name: str) -> dict[str, Any]:
    content_parts: list[dict[str, Any]] = []
    thinking_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for blk in blocks:
        if not isinstance(blk, dict):
            continue
        bt = blk.get("type")
        if bt == "thinking" and blk.get("thinking"):
            thinking_parts.append(str(blk["thinking"]))
        elif bt == "text":
            content_parts.append({"type": "text", "text": str(blk.get("text") or "")})
        elif bt == "tool_use":
            inp = blk.get("input")
            args_str = inp if isinstance(inp, str) else json.dumps(inp if inp is not None else {}, ensure_ascii=False)
            tool_calls.append({"id": blk.get("id") or "", "function": {"name": blk.get("name") or "", "arguments": args_str}})
    return {
        "role": "assistant",
        "content": content_parts,
        "reasoning_content": "\n\n".join(thinking_parts),
        "tool_calls": tool_calls,
        "viewer_exchange": ex_name,
    }


def _normalize_anthropic_user_blocks(role: str, blocks: list[Any], ex_name: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    non_tool: list[Any] = []
    for blk in blocks:
        if isinstance(blk, dict) and blk.get("type") == "tool_result":
            if non_tool:
                out.append({"role": role, "content": list(non_tool), "viewer_exchange": ex_name})
                non_tool.clear()
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": blk.get("tool_use_id"),
                    "content": blk.get("content") if blk.get("content") is not None else "",
                    "viewer_exchange": ex_name,
                }
            )
        else:
            non_tool.append(blk)
    if non_tool:
        out.append({"role": role, "content": non_tool, "viewer_exchange": ex_name})
    return out


def _normalize_anthropic_request(prov_req: dict[str, Any], ex_name: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    sys_val = prov_req.get("system")
    if sys_val:
        if isinstance(sys_val, list):
            sys_text = "\n\n".join(
                (b if isinstance(b, str) else str(b.get("text") or ""))
                for b in sys_val
                if (isinstance(b, str) and b) or (isinstance(b, dict) and b.get("text"))
            )
        else:
            sys_text = str(sys_val)
        if sys_text:
            out.append({"role": "system", "content": [{"type": "text", "text": sys_text}], "viewer_exchange": ex_name})
    for msg in prov_req.get("messages") or []:
        if isinstance(msg, dict):
            out.extend(_normalize_anthropic_blocks(str(msg.get("role") or "user"), msg.get("content"), ex_name))
    return out


def _new_pending_assistant(ex_name: str) -> dict[str, Any]:
    return {"role": "assistant", "content": [], "reasoning_content": "", "tool_calls": [], "viewer_exchange": ex_name}


def _normalize_responses_content(raw_content: Any) -> list[Any]:
    if isinstance(raw_content, list):
        return [
            {"type": "text", "text": str(p.get("text") or "")}
            if isinstance(p, dict) and p.get("type") in ("input_text", "output_text")
            else p
            for p in raw_content
        ]
    return [{"type": "text", "text": raw_content if isinstance(raw_content, str) else ""}]


def _normalize_responses_tool_output(out_val: Any) -> list[Any]:
    if isinstance(out_val, list):
        return [
            {"type": "text", "text": str(p.get("text") or "")}
            if isinstance(p, dict) and p.get("type") == "input_text"
            else p
            for p in out_val
        ]
    text = out_val if isinstance(out_val, str) else json.dumps(out_val if out_val is not None else "", ensure_ascii=False)
    return [{"type": "text", "text": text}]


def _normalize_responses_items(items: list[Any], ex_name: str) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None

    def flush() -> None:
        nonlocal pending
        if pending is not None:
            normalized.append(pending)
            pending = None

    for item in items or []:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "reasoning":
            pending = pending or _new_pending_assistant(ex_name)
            r_parts = [str(c.get("text") or "") for c in (item.get("content") or []) if isinstance(c, dict) and c.get("text")]
            r_parts += [str(s.get("text") or "") for s in (item.get("summary") or []) if isinstance(s, dict) and s.get("text")]
            if r_parts:
                pending["reasoning_content"] += ("\n\n" if pending["reasoning_content"] else "") + "\n".join(r_parts)
        elif itype in ("function_call", "custom_tool_call"):
            pending = pending or _new_pending_assistant(ex_name)
            full_name = f"{item['namespace']}__{item['name']}" if item.get("namespace") else str(item.get("name") or "")
            raw_args = item.get("input") if itype == "custom_tool_call" else item.get("arguments")
            args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args or {}, ensure_ascii=False)
            pending["tool_calls"].append({"id": item.get("call_id") or item.get("id"), "function": {"name": full_name, "arguments": args_str}})
        elif itype in ("function_call_output", "custom_tool_call_output"):
            flush()
            normalized.append(
                {
                    "role": "tool",
                    "tool_call_id": item.get("call_id"),
                    "content": _normalize_responses_tool_output(item.get("output")),
                    "viewer_exchange": ex_name,
                }
            )
        else:
            role = str(item.get("role") or "user")
            parts = _normalize_responses_content(item.get("content"))
            if role == "assistant":
                pending = pending or _new_pending_assistant(ex_name)
                pending["content"].extend(parts)
            else:
                flush()
                normalized.append({"role": "system" if role == "developer" else role, "content": parts, "viewer_exchange": ex_name})
    flush()
    return normalized


def _message_sig(m: dict[str, Any]) -> str:
    content = m.get("content")
    if isinstance(content, list):
        text_content = "\n".join(
            str(p["text"]) if isinstance(p, dict) and p.get("text") else json.dumps(p, sort_keys=True, ensure_ascii=False)
            for p in content
        )
    else:
        text_content = str(content or "")
    calls = [
        {"id": c.get("id"), "name": (c.get("function") or {}).get("name"), "args": (c.get("function") or {}).get("arguments")}
        for c in (m.get("tool_calls") or [])
        if isinstance(c, dict)
    ]
    return json.dumps(
        {
            "role": m.get("role"),
            "text": text_content,
            "reasoning": str(m.get("reasoning_content") or "").strip(),
            "tool_call_id": m.get("tool_call_id"),
            "calls": calls or None,
        },
        sort_keys=True,
        ensure_ascii=False,
    )


def _extract_image_ref(obj: Any) -> str | None:
    if not isinstance(obj, dict):
        return None
    for key in ("$pi_rua_image", "$uni_robot_agent_image"):
        val = obj.get(key)
        if isinstance(val, str) and val:
            return val
    return None


def _collect_objects(val: Any, out: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    if out is None:
        out = []
    if isinstance(val, list):
        for v in val:
            _collect_objects(v, out)
    elif isinstance(val, dict):
        out.append(val)
        for v in val.values():
            _collect_objects(v, out)
    return out


def _extract_tool_payloads(content: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []

    def visit(val: Any, depth: int = 0) -> None:
        if depth > 8 or val is None:
            return
        if isinstance(val, str):
            idx = val.find("Output:\n")
            cands = [val, val[idx + 8 :]] if idx >= 0 else [val]
            for c in cands:
                try:
                    visit(json.loads(c), depth + 1)
                    break
                except ValueError:
                    continue
        elif isinstance(val, list):
            for item in val:
                visit(item, depth + 1)
        elif isinstance(val, dict):
            found.append(val)
            for item in val.values():
                visit(item, depth + 1)

    visit(content)
    return found


def resolve_exchange_root(session_dir: Path) -> tuple[Path, bool]:
    for subdir, is_claude in (
        ("codex_responses", False),
        ("claude_messages", True),
        ("pi_agent_responses", False),
    ):
        cand = session_dir / subdir
        if cand.is_dir():
            return cand, is_claude
    return session_dir / "codex_responses", False


def _list_exchange_names(ex_root: Path) -> list[str]:
    if not ex_root.is_dir():
        return []
    try:
        return sorted(p.name for p in ex_root.iterdir() if p.is_dir() and _EXCHANGE_RE.match(p.name))
    except OSError:
        return []


def _read_exchange_response_bytes(ex_dir: Path) -> bytes | None:
    for resp_name in (
        "response.body.gz",
        "response.training.body.gz",
        "response.training.body",
        "response.codex.body.gz",
        "response.claude.body.gz",
        "response.pi_agent.body.gz",
    ):
        rp = ex_dir / resp_name
        if rp.is_file():
            try:
                data = rp.read_bytes()
                return gzip.decompress(data) if rp.suffix == ".gz" else data
            except (OSError, EOFError):
                return None
    return None


def _normalize_request_messages(prov_req: dict[str, Any], ex_name: str, *, is_claude: bool) -> list[dict[str, Any]]:
    if isinstance(prov_req.get("input"), list):
        msgs: list[dict[str, Any]] = []
        if prov_req.get("instructions"):
            msgs.append(
                {"role": "system", "content": [{"type": "text", "text": str(prov_req["instructions"])}], "viewer_exchange": ex_name}
            )
        msgs.extend(_normalize_responses_items(prov_req["input"], ex_name))
        return msgs
    if isinstance(prov_req.get("messages"), list):
        if is_claude or "system" in prov_req:
            return _normalize_anthropic_request(prov_req, ex_name)
        return [{**m, "viewer_exchange": ex_name} for m in prov_req["messages"] if isinstance(m, dict)]
    return []


def _normalize_reply_messages(decoded_resp: dict[str, Any], ex_name: str) -> list[dict[str, Any]]:
    kind = decoded_resp.get("kind")
    if kind == "responses" and isinstance(decoded_resp.get("output"), list):
        return _normalize_responses_items(decoded_resp["output"], ex_name)
    if kind == "messages" and isinstance(decoded_resp.get("content"), list):
        return _normalize_anthropic_blocks("assistant", decoded_resp["content"], ex_name)
    if kind == "chat" and isinstance(decoded_resp.get("message"), dict):
        m = decoded_resp["message"]
        if m.get("content") or m.get("reasoning_content") or m.get("tool_calls"):
            return [{**m, "viewer_exchange": ex_name}]
    return []


def _index_provider_files(meta: dict[str, Any], media_map: dict[str, Path] | None, file_images: dict[str, str]) -> None:
    if media_map is None:
        return
    for f in meta.get("provider_files") or []:
        if not isinstance(f, dict) or not f.get("sha256") or not f.get("file_id"):
            continue
        prefix = f"{f['sha256']}."
        for mname in media_map:
            if mname.startswith(prefix):
                file_images[str(f["file_id"])] = mname


def _merge_wire_exchanges(
    ex_root: Path,
    is_claude: bool,
    exchange_names: list[str],
    media_map: dict[str, Path] | None = None,
) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]], dict[str, str]]:
    merged: list[dict[str, Any]] = []
    previous_chain: list[dict[str, Any]] = []
    context_resets = 0
    timeline: list[dict[str, Any]] = []
    file_images: dict[str, str] = {}

    for ex_name in sorted(exchange_names):
        ex_dir = ex_root / ex_name
        meta_raw = read_json_safe(ex_dir / "meta.json")
        meta: dict[str, Any] = meta_raw if isinstance(meta_raw, dict) else {}
        prov_req = (
            read_gz_json_safe(ex_dir / "request.provider.json.gz")
            or read_gz_json_safe(ex_dir / "request.training.json.gz")
            or read_gz_json_safe(ex_dir / "request.training.json")
            or read_gz_json_safe(ex_dir / "request.pi_agent.json.gz")
            or read_gz_json_safe(ex_dir / "request.codex.json.gz")
            or read_gz_json_safe(ex_dir / "request.claude.json.gz")
        )
        resp_raw = _read_exchange_response_bytes(ex_dir)
        _index_provider_files(meta, media_map, file_images)

        decoded_resp = _parse_provider_response(resp_raw, is_claude=is_claude) if resp_raw else {"kind": "unknown"}
        timeline.append(
            {
                "id": ex_name,
                "type": "tool_call",
                "title": f"{ex_name} · HTTP {meta.get('http_status', '—')}",
                "timestamp": to_timestamp(meta.get("started_at")),
                "server": "ProviderGateway exchange",
                "status": "error" if meta.get("error") else "completed",
                "arguments": {"usage": meta.get("usage"), "retries": meta.get("provider_retry_count")},
                "result": decoded_resp,
                "error": meta.get("error") or "",
            }
        )
        if not isinstance(prov_req, dict):
            continue

        current_msgs = _normalize_request_messages(prov_req, ex_name, is_claude=is_claude)
        common = 0
        limit = min(len(previous_chain), len(current_msgs))
        while common < limit and _message_sig(previous_chain[common]) == _message_sig(current_msgs[common]):
            common += 1
        if previous_chain and common < len(previous_chain):
            context_resets += 1
            merged.append(
                {
                    "role": "system",
                    "content": f"[Viewer context boundary at {ex_name}: retained earlier history above.]",
                    "viewer_exchange": ex_name,
                }
            )
        merged.extend(current_msgs[common:])

        reply_msgs = _normalize_reply_messages(decoded_resp, ex_name)
        if reply_msgs:
            merged.extend(reply_msgs)
            previous_chain = current_msgs + reply_msgs
        else:
            previous_chain = current_msgs

    return merged, context_resets, timeline, file_images


def _attach_frame_action(
    frames: list[dict[str, Any]],
    frame_idx: Any,
    short_name: str,
    args_dict: dict[str, Any],
    paired: dict[str, Any] | None,
) -> None:
    if not isinstance(frame_idx, int) or not (0 <= frame_idx < len(frames)):
        return
    fr = frames[frame_idx]
    if paired and not fr.get("paired_command"):
        fr["paired_command"] = paired
    ex_fb = fr.get("execution")
    fr["action"] = {
        "command": {"stage": short_name, **args_dict},
        "feedback": {
            "steps_executed": ex_fb.get("steps_executed"),
            "target_error_m": ex_fb.get("position_error_m"),
            "orientation_error_rad": ex_fb.get("orientation_error_rad"),
            "resolved_target": ex_fb.get("target_position"),
        }
        if isinstance(ex_fb, dict)
        else {},
    }


def _build_action_links(messages: list[dict[str, Any]], frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tool_by_id: dict[str, dict[str, Any]] = {}
    tool_by_base: dict[str, dict[str, Any]] = {}
    for m in messages:
        if m.get("role") == "tool" and m.get("tool_call_id"):
            tid = str(m["tool_call_id"])
            tool_by_id[tid] = m
            base = tid.split("|", 1)[0]
            if base:
                tool_by_base.setdefault(base, m)
    queued_cmds: dict[str, dict[str, Any]] = {}
    action_links: list[dict[str, Any]] = []
    for m in messages:
        for c in m.get("tool_calls") or []:
            short_name = str(c.get("name") or "").split("__")[-1]
            if short_name not in TRACKED_TOOLS:
                continue
            cid = str(c.get("id") or "")
            receipt = tool_by_id.get(cid) or (tool_by_base.get(cid.split("|", 1)[0]) if cid else None)
            frame_idx = receipt.get("frame") if receipt else None
            if short_name in ("move", "grasp", "release", "hold") and receipt:
                queued = next((p for p in _extract_tool_payloads(receipt.get("content")) if isinstance(p.get("job_id"), str)), None)
                if queued:
                    queued_cmds[queued["job_id"]] = {
                        "id": c.get("id"),
                        "name": short_name,
                        "assistant_index": m["index"],
                        "tool_index": receipt["index"],
                        "arguments": c.get("arguments"),
                    }
            args_dict = c.get("arguments") if isinstance(c.get("arguments"), dict) else {}
            waited_jid = args_dict.get("job_id") if isinstance(args_dict.get("job_id"), str) else None
            paired = queued_cmds.get(waited_jid) if waited_jid else None
            link: dict[str, Any] = {
                "id": c.get("id"),
                "sequence": len(action_links),
                "kind": "observe" if short_name in ("capture_scene", "view_env_state", "locate") else "act",
                "call_id": c.get("id"),
                "name": short_name,
                "arguments": c.get("arguments"),
                "stage": short_name,
                "assistant_index": m["index"],
                "tool_index": receipt["index"] if receipt else None,
                "frame": frame_idx,
                "status": receipt["status"] if receipt else "missing",
            }
            if paired:
                link["paired_command_id"] = paired["id"]
                link["paired_command_name"] = paired["name"]
            action_links.append(link)
            _attach_frame_action(frames, frame_idx, short_name, args_dict, paired)
    return action_links


def _extract_atif_parts(raw_content: Any, ep_id: str, label: str) -> tuple[list[str], list[dict[str, str]]]:
    texts: list[str] = []
    images: list[dict[str, str]] = []
    if isinstance(raw_content, str):
        texts.append(raw_content)
        return texts, images
    if not isinstance(raw_content, list):
        return texts, images
    for part in raw_content:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text":
            texts.append(str(part.get("text") or ""))
        elif part.get("type") == "image":
            path_ref = str(((part.get("source") or {}).get("path")) or "")
            if path_ref.startswith("media://"):
                bid = path_ref[len("media://") :]
                images.append({"label": label, "url": f"/media/{ep_id}/{bid}.png"})
            elif path_ref:
                images.append({"label": label, "url": f"/media/{ep_id}/{Path(path_ref).name}"})
    return texts, images


def _build_atif_frames(
    img_obs: list[dict[str, Any]],
    ep_id: str,
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    by_group: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
    for obs in img_obs:
        if isinstance(obs, dict) and obs.get("blob_id"):
            by_group.setdefault((obs.get("step_id"), obs.get("snapshot_id")), []).append(obs)

    frames: list[dict[str, Any]] = []
    step_to_frame: dict[int, int] = {}
    for (step_id, snap_id), group in sorted(by_group.items(), key=lambda kv: (kv[0][0] or 0, str(kv[0][1] or ""))):
        imgs: dict[str, str | None] = {}
        for obs_idx, obs in enumerate(group):
            cam = str(obs.get("camera") or obs.get("camera_name") or obs.get("source_role") or "agentview")
            slot_key = cam if cam not in imgs else f"{cam}_{obs_idx}"
            imgs[slot_key] = f"/media/{ep_id}/{obs['blob_id']}.png"
        ext_url, wrist_url, _ec, _wc = resolve_camera_slots(imgs)
        if not ext_url and not wrist_url:
            continue
        f_idx = len(frames)
        if isinstance(step_id, int):
            step_to_frame[step_id] = f_idx
        frames.append(
            {
                "index": f_idx,
                "simulation_frame": step_id,
                "snapshot_id": snap_id,
                "tool_name": group[0].get("tool_name") or group[0].get("source_role"),
                "remaining_steps": None,
                "observation": {"native_steps": step_id, "eef_pos": None},
                "action": None,
                "execution": None,
                "locate": None,
                "image_sizes": None,
                "external_image": ext_url,
                "wrist_image": wrist_url,
            }
        )
    return frames, step_to_frame


def _build_atif_messages(
    steps: list[Any],
    ep_id: str,
    step_to_frame: dict[int, int],
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        src = str(step.get("source") or "assistant")
        role = "assistant" if src == "agent" else src
        sid = step.get("step_id")
        frame_idx = step_to_frame.get(sid) if isinstance(sid, int) else None
        text_parts, images = _extract_atif_parts(step.get("message"), ep_id, "ATIF image")
        calls = [
            {
                "id": tc.get("tool_call_id") or "",
                "name": tc.get("function_name") or "",
                "arguments": tc.get("arguments") or {},
            }
            for tc in (step.get("tool_calls") or [])
            if isinstance(tc, dict)
        ]
        msg_idx = len(messages)
        messages.append(
            {
                "id": f"message-{msg_idx}",
                "index": msg_idx,
                "role": role,
                "content": "\n".join(text_parts),
                "thinking": str(step.get("reasoning_content") or ""),
                "tool_calls": calls,
                "tool_call_id": None,
                "frame": frame_idx,
                "images": images,
                "request_call": 0,
                "status": "completed",
                "origin": "atif_v1_8",
            }
        )
        obs_obj = step.get("observation")
        if isinstance(obs_obj, dict):
            for res in obs_obj.get("results") or []:
                if not isinstance(res, dict):
                    continue
                r_texts, r_imgs = _extract_atif_parts(res.get("content"), ep_id, "ATIF observation")
                t_idx = len(messages)
                messages.append(
                    {
                        "id": f"message-{t_idx}",
                        "index": t_idx,
                        "role": "tool",
                        "content": "\n".join(r_texts),
                        "thinking": "",
                        "tool_calls": [],
                        "tool_call_id": res.get("source_call_id"),
                        "frame": frame_idx,
                        "images": r_imgs,
                        "request_call": 0,
                        "status": "completed",
                        "origin": "atif_v1_8",
                    }
                )
    return messages


def _count_message_roles(messages: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for m in messages:
        role = str(m.get("role") or "unknown")
        counts[role] = counts.get(role, 0) + 1
    return counts


def build_atif_episode_summary_and_detail(
    source: Path,
    ep_id: str,
    *,
    episode_key: str | None = None,
    orig_episode: str | None = None,
    arm_label: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Trace Viewer episode summary + detail directly from ATIF/Parquet via `traj_store.reader`."""
    bundle = load_episode_bundle(source, episode_key=episode_key, include_media=False)
    traj = bundle.trajectory
    extra = _as_dict(traj.get("extra"))
    outcome = _as_dict(extra.get("outcome"))
    scalars = bundle.scalars
    img_obs: list[dict[str, Any]] = (
        [o.model_dump(mode="json") for o in bundle.image_observations]
        if bundle.image_observations
        else [item for item in _as_list(extra.get("image_observations")) if isinstance(item, dict)]
    )

    frames, step_to_frame = _build_atif_frames(img_obs, ep_id)
    messages = _build_atif_messages(traj.get("steps") or [], ep_id, step_to_frame)
    action_links = _build_action_links(messages, frames)
    has_video = bool((_as_dict(extra.get("viz")).get("video_relpath")) or bundle.extra.get("video_local_path"))
    metrics = summarize_quality(frames, has_video=has_video)
    exchanges: list[dict[str, Any]] = (
        [e.model_dump(mode="json") for e in bundle.exchanges]
        if bundle.exchanges
        else [item for item in _as_list(extra.get("exchanges")) if isinstance(item, dict)]
    )

    model_name = str(scalars.get("model") or (traj.get("agent") or {}).get("model_name") or "unknown")
    suite = str(scalars.get("suite") or extra.get("suite") or "default")
    task = str(scalars.get("task") or extra.get("task") or bundle.episode_key)
    success = bool(scalars.get("task_success") if scalars.get("task_success") is not None else outcome.get("task_success"))
    accepted = scalars.get("accepted") if scalars.get("accepted") is not None else outcome.get("accepted")
    run_error = accepted is False
    steps_n = int(scalars.get("num_steps") or outcome.get("native_steps") or len(frames))
    num_calls = int(scalars.get("num_tool_calls") or len(action_links))

    summary: dict[str, Any] = {
        "episode": ep_id,
        "orig_episode": orig_episode or bundle.episode_key,
        "episode_key": bundle.episode_key,
        "run_id": scalars.get("run_id") or extra.get("run_id"),
        "job_id": scalars.get("episode_id") or extra.get("episode_id") or bundle.episode_key,
        "attempt_id": scalars.get("attempt_id") or extra.get("attempt_id"),
        "selected_attempt_id": scalars.get("attempt_id") or extra.get("attempt_id"),
        "job_state": "COMPLETED_VALID" if not run_error else "EXHAUSTED_INVALID",
        "attempts": None,
        "arm": arm_label or f"{model_name} · {suite}",
        "task": task,
        "suite": suite,
        "repeat": scalars.get("repeat") or 0,
        "init": scalars.get("seed") or 0,
        "model": model_name,
        "completed": True,
        "success": success,
        "run_error": run_error,
        "actions": num_calls,
        "steps": steps_n,
        "close_actions": metrics["close_actions"],
        "low_motion_actions": metrics["low_motion_actions"],
        "quality": metrics["quality"],
        "storyboard": metrics["storyboard"],
        "termination": scalars.get("failure_category") or ("success" if success else "task_failure"),
        "execution_verified": True,
        "audit_verified": True,
        "wall_seconds": scalars.get("elapsed_s"),
        "model_calls": len(exchanges),
        "conversation_messages": len(messages),
        "context_resets": 0,
        "backend_calls": len(exchanges),
        "format": "traj_store",
        "video": f"/media/{ep_id}/rollout.mp4" if has_video else None,
        "poster": frames[0]["external_image"] if frames else None,
        **{k: v for k, v in (extra_meta or {}).items() if v is not None or k == "attempts"},
    }

    detail: dict[str, Any] = {
        **summary,
        "run_summary": outcome,
        "frames": frames,
        "timeline": [
            {
                "id": str(ex.get("exchange_id") or f"exchange_{i:04d}"),
                "type": "tool_call",
                "title": f"{ex.get('exchange_id', f'exchange_{i:04d}')} · {ex.get('status', 'completed')}",
                "timestamp": to_timestamp(ex.get("started_at")),
                "server": "ATIF exchange",
                "status": ex.get("status") or "completed",
                "arguments": {"usage": ex.get("usage")},
                "result": ex,
                "error": ex.get("error") or "",
            }
            for i, ex in enumerate(exchanges, start=1)
            if isinstance(ex, dict)
        ],
        "final_message": messages[-1]["content"] if messages and messages[-1]["role"] == "assistant" else "",
        "file_images": {},
        "raw_records": ["trajectory.json"],
        "conversation": {
            "source": "atif_v1_8",
            "reconstructed": True,
            "label": f"ATIF-v1.8 trajectory ({scalars.get('completeness') or 'wire_complete'})",
            "note": "Loaded via traj_store.reader (Parquet / ATIF / raw session).",
            "messages": messages,
            "action_links": action_links,
            "counts": _count_message_roles(messages),
        },
    }
    return summary, detail


def _summary_from_store_row(
    row: dict[str, Any],
    pub_id: str,
    *,
    orig_episode: str,
    arm_label: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build lightweight episode summary directly from `list_store_episodes` scalar manifest row."""
    ep_key = str(row.get("episode_key") or row.get("episode_file_key") or orig_episode)
    model_name = str(row.get("model") or "unknown")
    suite = str(row.get("suite") or "default")
    task = str(row.get("task") or ep_key)
    success = bool(row.get("task_success"))
    accepted = row.get("accepted")
    run_error = accepted is False
    steps_n = int(row.get("num_steps") or 0)
    num_calls = int(row.get("num_tool_calls") or 0)
    num_turns = int(row.get("num_turns") or row.get("billing_http_attempts") or 0)
    img_count = int(row.get("num_image_observations") or 0)

    summary: dict[str, Any] = {
        "episode": pub_id,
        "orig_episode": orig_episode,
        "episode_key": ep_key,
        "run_id": row.get("run_id"),
        "job_id": row.get("episode_id") or ep_key,
        "attempt_id": row.get("attempt_id"),
        "selected_attempt_id": row.get("attempt_id"),
        "job_state": "COMPLETED_VALID" if not run_error else "EXHAUSTED_INVALID",
        "attempts": None,
        "arm": arm_label or f"{model_name} · {suite}",
        "task": task,
        "suite": suite,
        "repeat": int(row.get("repeat") or 0),
        "init": int(row.get("seed") or 0),
        "model": model_name,
        "completed": True,
        "success": success,
        "run_error": run_error,
        "actions": num_calls,
        "steps": steps_n,
        "close_actions": None,
        "low_motion_actions": None,
        "quality": {
            "frame_count": img_count,
            "both_cameras_frames": 0,
            "physical_actions": num_calls,
            "move_count": 0,
            "unreached_moves": 0,
            "low_motion_actions": 0,
            "repeated_targets": 0,
            "grasp_count": 0,
            "release_count": 0,
            "hold_count": 0,
            "locate_count": 0,
            "invalid_locates": 0,
            "max_pos_error_mm": None,
            "mean_pos_error_mm": None,
            "path_length_m": None,
            "min_gripper": None,
            "max_gripper": None,
            "has_video": False,
            "ended": None,
            "flags": [] if img_count > 0 else ["no_frames"],
        },
        "storyboard": [],
        "termination": row.get("failure_category") or ("success" if success else "task_failure"),
        "execution_verified": True,
        "audit_verified": True,
        "wall_seconds": row.get("elapsed_s"),
        "model_calls": num_turns,
        "conversation_messages": None,
        "context_resets": 0,
        "backend_calls": num_turns,
        "format": "traj_store",
        "video": None,
        "poster": None,
        **{k: v for k, v in (extra_meta or {}).items() if v is not None or k == "attempts"},
    }
    return summary


def _compute_entry_verdict(
    entry: dict[str, Any],
    *,
    is_dyn: bool,
    result: dict[str, Any] | None = None,
) -> tuple[bool, bool, bool, str | None]:
    verdict_outcome = entry.get("selectedOutcome") if entry.get("selectedSessionMissing") else entry.get("outcome")
    v_dec = _as_dict(verdict_outcome.get("decision")) if isinstance(verdict_outcome, dict) else {}
    st = entry.get("status") or {}
    cls = v_dec.get("classification") or (None if is_dyn else st.get("classification"))
    if is_dyn:
        jstate = entry.get("jobState")
        completed = jstate in ("COMPLETED_VALID", "EXHAUSTED_INVALID")
        success = jstate == "COMPLETED_VALID" and cls == "success"
        run_error = jstate == "EXHAUSTED_INVALID"
        return completed, success, run_error, cls
    completed = st.get("state") == "completed" or bool(result)
    success = (isinstance(result, dict) and result.get("task_success") is True) or cls == "success"
    run_error = cls == "invalid" or (isinstance(result, dict) and result.get("accepted") is False)
    return completed, success, run_error, cls


def _build_workdir_atif_summary(
    entry: dict[str, Any],
    pub_id: str,
    orig_id: str,
    *,
    id_prefix: str,
    arm_name: str | None,
    is_dyn: bool,
    store_rows_cache: dict[Path, list[dict[str, Any]]],
) -> dict[str, Any]:
    atif_dir: Path = entry["atifDir"]
    att_prefixed = (
        [{**a, "public_episode_key": f"{id_prefix}{a['episode_key']}"} for a in entry["allAttempts"]]
        if entry.get("allAttempts")
        else None
    )
    completed, success, run_error, cls = _compute_entry_verdict(entry, is_dyn=is_dyn)
    st = entry.get("status") or {}
    atif_meta: dict[str, Any] = {
        "attempts": att_prefixed,
        "job_state": entry.get("jobState"),
        "attempt_id": entry.get("attemptId"),
        "selected_attempt_id": entry.get("selectedAttemptId"),
        "is_historical_attempt": bool(entry.get("isHistoricalAttempt")),
    }
    if is_dyn and entry.get("jobState"):
        atif_meta.update(
            {
                "completed": completed,
                "success": success,
                "run_error": run_error,
                "termination": cls
                or (("success" if success else "task_failure") if completed else str(st.get("state") or "running")),
            }
        )
    elif cls is not None:
        atif_meta.update(
            {
                "completed": True,
                "success": cls == "success",
                "run_error": cls == "invalid",
                "termination": cls,
            }
        )

    rows = store_rows_cache.get(atif_dir)
    if rows is None:
        rows = list_store_episodes(atif_dir)
        store_rows_cache[atif_dir] = rows
    ep_key = entry.get("atifEpisodeKey")
    matched = next((r for r in rows if ep_key and r.get("episode_key") == ep_key), None) or (
        rows[0] if len(rows) == 1 else None
    )
    if matched is not None:
        return _summary_from_store_row(
            matched,
            pub_id,
            orig_episode=orig_id,
            arm_label=arm_name,
            extra_meta=atif_meta,
        )
    ep_summary, _ = build_atif_episode_summary_and_detail(
        atif_dir,
        pub_id,
        episode_key=ep_key,
        orig_episode=orig_id,
        arm_label=arm_name,
        extra_meta=atif_meta,
    )
    return ep_summary


def _build_workdir_session_summary(
    entry: dict[str, Any],
    pub_id: str,
    orig_id: str,
    *,
    id_prefix: str,
    arm_name: str | None,
    is_dyn: bool,
) -> dict[str, Any]:
    """Build lightweight session summary with ZERO `.json.gz` decompression."""
    session_dir: Path = entry["sessionDir"]
    result_raw = read_json_safe(session_dir / "result.json") or read_json_safe(session_dir / "episode_outcome.json")
    result: dict[str, Any] | None = result_raw if isinstance(result_raw, dict) else None
    native_raw = read_json_safe(session_dir / "native_outcome.json")
    native_outcome: dict[str, Any] | None = native_raw if isinstance(native_raw, dict) else None
    events = read_jsonl_safe(session_dir / "trajectory.jsonl")
    media_map = index_session_media(session_dir)
    frames = extract_frames_from_events(events, pub_id, media_map)
    ex_root, _ = resolve_exchange_root(session_dir)
    exchange_count = len(_list_exchange_names(ex_root))

    completed, success, run_error, cls = _compute_entry_verdict(entry, is_dyn=is_dyn, result=result)
    st = entry.get("status") or {}
    model_name = (result.get("model") if result else None) or entry.get("modelFallback") or "unknown"
    job = entry["job"]
    arm_label = arm_name or f"{model_name} · {job.get('suite') or entry.get('baselineName') or 'baseline'}"
    has_video = "rollout.mp4" in media_map
    metrics = summarize_quality(frames, has_video=has_video)
    att_prefixed = (
        [{**a, "public_episode_key": f"{id_prefix}{a['episode_key']}"} for a in entry["allAttempts"]]
        if entry.get("allAttempts")
        else None
    )
    last_sim = frames[-1]["simulation_frame"] if frames else 0
    if native_outcome and native_outcome.get("native_steps") is not None:
        steps_val = native_outcome["native_steps"]
    elif result and result.get("steps") is not None:
        steps_val = result["steps"]
    else:
        steps_val = last_sim or 0

    return {
        "episode": pub_id,
        "orig_episode": orig_id,
        "run_id": entry.get("runId"),
        "job_id": entry.get("jobId") or job.get("id"),
        "attempt_id": entry.get("attemptId"),
        "selected_attempt_id": entry.get("selectedAttemptId"),
        "job_state": entry.get("jobState"),
        "attempts": att_prefixed,
        "arm": arm_label,
        "task": job.get("task"),
        "suite": job.get("suite") or "default",
        "repeat": job.get("repeat", 0),
        "init": entry.get("initIndex", 0),
        "model": model_name,
        "completed": completed,
        "success": success,
        "run_error": run_error,
        "actions": sum(
            1
            for e in events
            if e.get("type") == "ToolCall" or (e.get("type") == "ToolExecution" and e.get("phase") == "started")
        ),
        "steps": steps_val,
        "close_actions": metrics["close_actions"],
        "low_motion_actions": metrics["low_motion_actions"],
        "quality": metrics["quality"],
        "storyboard": metrics["storyboard"],
        "termination": cls
        or (result.get("failure_category") if result else None)
        or (("success" if success else "task_failure") if completed else (st.get("state") or "running")),
        "execution_verified": True,
        "audit_verified": True,
        "wall_seconds": (result.get("elapsed_s") if result else None) or st.get("elapsed_s"),
        "model_calls": exchange_count,
        "conversation_messages": None,
        "context_resets": 0,
        "backend_calls": exchange_count,
        "format": "work_dir",
        "video": f"/media/{pub_id}/rollout.mp4" if has_video else None,
        "poster": frames[0]["external_image"] if frames else None,
    }


def build_workdir_study(
    root: Path,
    label: str | None = None,
    *,
    id_prefix: str = "",
    arm_name: str | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Build study payload and episode lookup table for a work_dir (0 `.json.gz` decompressions)."""
    disc = discover_workdir_episodes(root)
    meta = disc["meta"] if isinstance(disc["meta"], dict) else {}
    entries = disc["entries"]
    all_attempts = disc["allAttemptEntries"]
    is_dyn = bool(disc["isDynamic"])
    dyn_complete = bool(disc["dynamicRunComplete"])

    entry_by_public_id = {f"{id_prefix}{att['episodeId']}": att for att in all_attempts}
    store_rows_cache: dict[Path, list[dict[str, Any]]] = {}
    episodes: list[dict[str, Any]] = []

    for entry in entries:
        orig_id = entry["episodeId"]
        pub_id = f"{id_prefix}{orig_id}"
        if entry.get("sessionDir") is None and entry.get("atifDir") is not None:
            episodes.append(
                _build_workdir_atif_summary(
                    entry,
                    pub_id,
                    orig_id,
                    id_prefix=id_prefix,
                    arm_name=arm_name,
                    is_dyn=is_dyn,
                    store_rows_cache=store_rows_cache,
                )
            )
            continue
        if entry.get("sessionDir") is None:
            raise ValueError(f"Episode {pub_id!r} has neither sessionDir nor atifDir")
        episodes.append(
            _build_workdir_session_summary(
                entry,
                pub_id,
                orig_id,
                id_prefix=id_prefix,
                arm_name=arm_name,
                is_dyn=is_dyn,
            )
        )

    bench = meta.get("benchmark")
    proto = meta.get("protocol")
    base_cfg = meta.get("baseline")
    study: dict[str, Any] = {
        "name": root.name,
        "label": label or root.name,
        "root": str(root),
        "format": "work_dir",
        "generated_at": utc_now_iso(),
        "complete": dyn_complete if is_dyn else (bool(episodes) and all(e["completed"] for e in episodes)),
        "task": meta.get("taskset") or (base_cfg.get("name") if isinstance(base_cfg, dict) else base_cfg) or root.name,
        "protocol": {
            "benchmark": bench.get("name") if isinstance(bench, dict) else (bench or "libero"),
            "protocol": proto.get("name")
            if isinstance(proto, dict)
            else (proto or (base_cfg.get("name") if isinstance(base_cfg, dict) else "direct")),
            "concurrency": meta.get("concurrency") or 1,
            "repeats": meta.get("repeats") or (base_cfg.get("repeats") if isinstance(base_cfg, dict) else 1) or 1,
        },
        "conclusions": None,
        "validation": {
            "checks": {
                "zero_symlinks": True,
                "in_place_work_dir": True,
                "episodes_discovered": len(episodes),
            }
        },
        "aggregates": _compute_aggregates(episodes),
        "artifacts": [],
        "input_parity": [],
        "limitations": [
            "Pure-Python Trace Viewer: reads work_dirs, ATIF directories, and Parquet stores directly via traj_store.reader.",
        ],
        "totals": _compute_totals(episodes),
        "episodes": episodes,
    }
    return study, entry_by_public_id


def build_traj_store_study(
    root: Path,
    label: str | None = None,
    *,
    id_prefix: str = "",
    arm_name: str | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Build Trace Viewer study payload from scalar manifest rows only (0 per-episode bundle loads)."""
    rows = list_store_episodes(root)
    episodes: list[dict[str, Any]] = []
    ep_key_by_public_id: dict[str, str] = {}
    for row in rows:
        ek = str(row.get("episode_key") or row.get("episode_file_key") or "episode_0")
        orig_id = sanitize_id(row.get("episode_file_key") or ek)
        pub_id = f"{id_prefix}{orig_id}"
        ep_key_by_public_id[pub_id] = ek
        episodes.append(
            _summary_from_store_row(row, pub_id, orig_episode=orig_id, arm_label=arm_name)
        )

    study: dict[str, Any] = {
        "name": root.name,
        "label": label or root.name,
        "root": str(root),
        "format": "traj_store",
        "generated_at": utc_now_iso(),
        "complete": True,
        "task": root.name,
        "protocol": {
            "benchmark": (rows[0].get("benchmark") if rows else None) or "unknown",
            "protocol": (rows[0].get("protocol") if rows else None) or "atif",
            "concurrency": 1,
            "repeats": 1,
        },
        "conclusions": None,
        "validation": {"checks": {"traj_store_reader": True, "episodes_discovered": len(episodes)}},
        "aggregates": _compute_aggregates(episodes),
        "artifacts": [],
        "input_parity": [],
        "limitations": [
            "Backed by traj_store.reader (Parquet / ATIF-v1.8 / raw session).",
        ],
        "totals": _compute_totals(episodes),
        "episodes": episodes,
    }
    return study, ep_key_by_public_id


def _build_detail_messages(
    merged_raw: list[dict[str, Any]],
    frames: list[dict[str, Any]],
    alias_to_snapshot: dict[str, Any],
    file_images: dict[str, str],
    to_url: Callable[[Any], str | None],
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for number, msg in enumerate(merged_raw):
        raw_content = msg.get("content") if msg.get("content") is not None else ""
        parts = raw_content if isinstance(raw_content, list) else [{"type": "text", "text": str(raw_content)}]
        images = _collect_message_images(parts, file_images, to_url)
        payloads = _extract_tool_payloads(raw_content)
        frame_idx = _match_message_frame(payloads, alias_to_snapshot, images, frames)
        calls = _parse_message_tool_calls(msg.get("tool_calls") or [])
        failed = any(p.get("call_ok") is False or p.get("success") is False for p in payloads)
        text_body = "\n".join(
            str(p.get("text") or "")
            for p in parts
            if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text")
        )
        ex_str = str(msg.get("viewer_exchange") or "0")
        try:
            req_call = int(ex_str.split("_")[-1])
        except ValueError:
            req_call = 0

        messages.append(
            {
                "id": f"message-{number}",
                "index": number,
                "role": msg.get("role") or "assistant",
                "content": text_body,
                "thinking": msg.get("reasoning_content") or "",
                "tool_calls": calls,
                "tool_call_id": msg.get("tool_call_id"),
                "frame": frame_idx,
                "images": images,
                "request_call": req_call,
                "status": "failed" if failed else "completed",
                "origin": "in_place_provider_history",
            }
        )
    return messages


def _collect_message_images(
    parts: list[Any],
    file_images: dict[str, str],
    to_url: Callable[[Any], str | None],
) -> list[dict[str, str]]:
    images: list[dict[str, str]] = []
    for part in parts:
        if isinstance(part, dict) and part.get("file_id") and part["file_id"] in file_images:
            u = to_url(file_images[part["file_id"]])
            if u:
                images.append({"label": "Recorded model image", "url": u})
        for obj in _collect_objects(part):
            img_ref = _extract_image_ref(obj)
            if img_ref:
                u = to_url(img_ref)
                if u:
                    images.append({"label": "Recorded model image", "url": u})
    return images


def _match_message_frame(
    payloads: list[dict[str, Any]],
    alias_to_snapshot: dict[str, Any],
    images: list[dict[str, str]],
    frames: list[dict[str, Any]],
) -> int | None:
    raw_snap = next((p.get("snapshot_id") for p in payloads if p.get("snapshot_id")), None)
    snap = alias_to_snapshot.get(raw_snap, raw_snap) if raw_snap else None
    if not snap:
        return None
    img_urls = {i["url"] for i in images}
    matched_frames = [
        f
        for f in frames
        if f.get("snapshot_id") == snap
        and (not img_urls or all(u in (f.get("external_image"), f.get("wrist_image")) for u in img_urls))
    ]
    exact_matches = (
        [
            f
            for f in matched_frames
            if len(img_urls) == sum(1 for u in (f.get("external_image"), f.get("wrist_image")) if u)
        ]
        if img_urls
        else []
    )
    chosen = exact_matches or matched_frames
    return int(chosen[-1]["index"]) if chosen else None


def _parse_message_tool_calls(raw_calls: list[Any]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for tc in raw_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        parsed_args = fn.get("arguments", "{}")
        if isinstance(parsed_args, str):
            try:
                parsed_args = json.loads(parsed_args)
            except ValueError:
                pass
        calls.append({"id": tc.get("id"), "name": fn.get("name") or "", "arguments": parsed_args})
    return calls


def _build_workdir_atif_detail(entry: dict[str, Any], summary: dict[str, Any], ep_id: str) -> dict[str, Any]:
    att_outcome = entry.get("outcome")
    att_dec = _as_dict(att_outcome.get("decision")) if isinstance(att_outcome, dict) else {}
    att_cls = att_dec.get("classification")
    detail_meta: dict[str, Any] = {
        "attempts": summary.get("attempts"),
        "job_state": entry.get("jobState") or summary.get("job_state"),
        "attempt_id": entry.get("attemptId") or summary.get("attempt_id"),
        "selected_attempt_id": entry.get("selectedAttemptId") or summary.get("selected_attempt_id"),
        "is_historical_attempt": bool(entry.get("isHistoricalAttempt")),
    }
    if att_cls is not None:
        detail_meta.update(
            {
                "success": att_cls == "success",
                "run_error": att_cls == "invalid",
                "termination": att_cls,
            }
        )
    elif not entry.get("isHistoricalAttempt"):
        for k in ("completed", "success", "run_error", "termination"):
            if summary.get(k) is not None:
                detail_meta[k] = summary[k]
    _, detail = build_atif_episode_summary_and_detail(
        entry["atifDir"],
        ep_id,
        episode_key=entry.get("atifEpisodeKey"),
        orig_episode=summary.get("orig_episode"),
        arm_label=summary.get("arm"),
        extra_meta=detail_meta,
    )
    return detail


def build_workdir_episode_detail(entry: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    """Build full Trace Viewer episode payload for a work_dir session (or ATIF fallback)."""
    ep_id = str(summary["episode"])
    session_dir: Path | None = entry.get("sessionDir")
    if session_dir is None and entry.get("atifDir") is not None:
        return _build_workdir_atif_detail(entry, summary, ep_id)
    if session_dir is None:
        raise ValueError(f"Episode {ep_id!r} has neither sessionDir nor atifDir")

    result_raw = read_json_safe(session_dir / "result.json") or read_json_safe(session_dir / "episode_outcome.json")
    result: dict[str, Any] | None = result_raw if isinstance(result_raw, dict) else None
    native_raw = read_json_safe(session_dir / "native_outcome.json")
    native_outcome: dict[str, Any] | None = native_raw if isinstance(native_raw, dict) else None
    events = read_jsonl_safe(session_dir / "trajectory.jsonl")
    media_map = index_session_media(session_dir)
    snap_aliases = _as_dict(read_json_safe(session_dir / "snapshot_aliases.json"))
    alias_to_snapshot = _as_dict(snap_aliases.get("alias_to_snapshot"))

    def to_url(p: Any) -> str | None:
        if not p:
            return None
        name = Path(str(p)).name
        return f"/media/{ep_id}/{name}" if name in media_map else None

    frames = extract_frames_from_events(events, ep_id, media_map)
    ex_root, is_claude = resolve_exchange_root(session_dir)
    exchange_names = _list_exchange_names(ex_root)
    merged_raw, ctx_resets, timeline, file_images = _merge_wire_exchanges(ex_root, is_claude, exchange_names, media_map)

    for ev in events:
        timeline.append(
            {
                "id": f"event-{ev.get('event_seq', len(timeline))}",
                "type": "tool_call",
                "title": ev.get("type"),
                "timestamp": ev.get("timestamp") or 0,
                "server": "trajectory.jsonl",
                "status": "failed" if ev.get("success") is False else "recorded",
                "arguments": {"timestamp": ev.get("timestamp"), "event_seq": ev.get("event_seq")},
                "result": ev,
            }
        )
    timeline.sort(key=lambda x: x.get("timestamp") or 0)

    messages = _build_detail_messages(merged_raw, frames, alias_to_snapshot, file_images, to_url)
    action_links = _build_action_links(messages, frames)
    raw_records = [r for r in sorted(RAW_RECORDS) if (session_dir / r).is_file()]
    outcome = entry.get("outcome") or {}
    st = entry.get("status") or {}
    att_cls = ((outcome.get("decision") or {}).get("classification") if isinstance(outcome, dict) else None) or st.get("classification")

    if native_outcome and native_outcome.get("native_steps") is not None:
        att_steps = native_outcome["native_steps"]
    elif result and result.get("steps") is not None:
        att_steps = result["steps"]
    else:
        att_steps = frames[-1]["simulation_frame"] if frames else summary.get("steps", 0)

    att_actions = sum(
        1
        for e in events
        if e.get("type") == "ToolCall" or (e.get("type") == "ToolExecution" and e.get("phase") == "started")
    )
    is_hist = bool(entry.get("isHistoricalAttempt"))
    att_success = (
        (att_cls == "success" or (result is not None and result.get("accepted") is True and result.get("task_success") is True))
        if is_hist
        else summary.get("success")
    )
    att_run_error = (
        (att_cls == "invalid" or (result is not None and result.get("accepted") is False))
        if is_hist
        else summary.get("run_error")
    )
    att_term = (
        (att_cls or (result.get("failure_category") if result else None) or st.get("state") or "unknown")
        if is_hist
        else summary.get("termination")
    )
    has_video = "rollout.mp4" in media_map
    att_metrics = summarize_quality(frames, has_video=has_video) if is_hist else None

    hist_overrides: dict[str, Any] = (
        {
            "close_actions": att_metrics["close_actions"],
            "low_motion_actions": att_metrics["low_motion_actions"],
            "quality": att_metrics["quality"],
            "storyboard": att_metrics["storyboard"],
            "model_calls": len(exchange_names),
            "backend_calls": len(exchange_names),
        }
        if att_metrics
        else {}
    )
    return {
        **summary,
        **hist_overrides,
        "attempt_id": entry.get("attemptId") or summary.get("attempt_id"),
        "steps": att_steps,
        "actions": att_actions,
        "success": att_success,
        "run_error": att_run_error,
        "termination": att_term,
        "conversation_messages": len(messages),
        "context_resets": ctx_resets,
        "wall_seconds": (result.get("elapsed_s") if result else None)
        or (outcome.get("elapsed_s") if isinstance(outcome, dict) else None)
        or st.get("elapsed_s")
        or summary.get("wall_seconds"),
        "video": f"/media/{ep_id}/rollout.mp4" if has_video else None,
        "poster": frames[0]["external_image"] if frames else None,
        "run_summary": result or st,
        "frames": frames,
        "timeline": timeline,
        "final_message": (result.get("agent_message") if result else None) or "",
        "file_images": file_images,
        "raw_records": raw_records,
        "conversation": {
            "source": "provider_history",
            "reconstructed": True,
            "label": f"Recorded provider requests and responses · Context resets: {ctx_resets}",
            "note": "Reads request.provider.json.gz and response.body.gz from the archived run. Supports Responses API, Chat Completions, and Claude Messages.",
            "messages": messages,
            "action_links": action_links,
            "counts": _count_message_roles(messages),
        },
    }


def resolve_preview_images(val: Any, media_url_fn: Callable[[str], str | None]) -> Any:
    if isinstance(val, list):
        return [resolve_preview_images(v, media_url_fn) for v in val]
    if isinstance(val, dict):
        img_ref = _extract_image_ref(val)
        if img_ref:
            url = media_url_fn(Path(img_ref).name)
            return url if url else val
        if isinstance(val.get("path"), str) and val["path"].startswith("media://"):
            bid = val["path"][len("media://") :]
            url = media_url_fn(f"{bid}.png")
            return {**val, "preview_url": url} if url else val
        return {k: resolve_preview_images(v, media_url_fn) for k, v in val.items()}
    return val


def read_workdir_wire_request(
    session_dir: Path,
    ep_id: str,
    filename: str | None,
    *,
    raw: bool = False,
) -> dict[str, Any]:
    ex_root, is_claude = resolve_exchange_root(session_dir)
    if not filename:
        names = _list_exchange_names(ex_root)
        files: list[str] = []
        for n in names:
            num = n[9:]
            files.extend([f"wire_{num}.json", f"wire_{num}_effective.json"])
        return {"files": files}

    m = _WIRE_FILE_RE.match(filename)
    if not m:
        raise FileNotFoundError("Invalid request filename")
    num, effective = m.group(1), bool(m.group(2))
    ex_dir = ex_root / f"exchange_{num}"
    if effective:
        candidates = ("request.provider.json.gz", "request.training.json.gz", "request.training.json")
    elif is_claude:
        candidates = ("request.claude.json.gz", "request.training.json.gz", "request.provider.json.gz")
    elif ex_root.name == "pi_agent_responses":
        candidates = ("request.pi_agent.json.gz", "request.training.json.gz", "request.provider.json.gz")
    else:
        candidates = ("request.codex.json.gz", "request.training.json.gz", "request.provider.json.gz")
    req_data = None
    for cname in candidates:
        p = ex_dir / cname
        if p.is_file():
            req_data = read_gz_json_safe(p)
            break
    if not isinstance(req_data, dict):
        raise FileNotFoundError(f"Request not available: {filename}")
    if raw:
        return req_data

    media_map = index_session_media(session_dir)
    resolved = resolve_preview_images(req_data, lambda name: f"/media/{ep_id}/{name}" if name in media_map else None)
    return {
        **resolved,
        "viewer_note": (
            "In-place zero-symlink preview: resolves $pi_rua_image / $uni_robot_agent_image references directly "
            "to session images. Download preserves original archived JSON."
        ),
    }


def read_traj_store_wire_request(
    source: Path,
    ep_id: str,
    episode_key: str | None,
    filename: str | None,
    *,
    raw: bool = False,
) -> dict[str, Any]:
    if not filename:
        wires = list_episode_wire_files(source, episode_key=episode_key)
        return {"files": [f"wire_{int(w['index']):04d}_effective.json" for w in wires]}
    m = _WIRE_FILE_RE.match(filename)
    if not m:
        raise FileNotFoundError("Invalid request filename")
    ex_idx = int(m.group(1))
    req_data = read_episode_wire_request(source, ex_idx, episode_key=episode_key)
    if raw:
        return req_data
    resolved = resolve_preview_images(req_data, lambda name: f"/media/{ep_id}/{name}")
    return {**resolved, "viewer_note": "Reconstructed from ATIF-v1.8 / Parquet store via traj_store.reader."}


def episodes_to_csv(episodes: list[dict[str, Any]]) -> str:
    fields = [
        "episode",
        "arm",
        "task",
        "suite",
        "repeat",
        "model",
        "completed",
        "success",
        "run_error",
        "actions",
        "steps",
        "termination",
        "wall_seconds",
        "model_calls",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for ep in episodes:
        writer.writerow(ep)
    return buf.getvalue()


def _compute_aggregates(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    arms = list(dict.fromkeys(e["arm"] for e in episodes))
    out: list[dict[str, Any]] = []
    for arm in arms:
        rows = [e for e in episodes if e["arm"] == arm]
        valid = [e for e in rows if e.get("completed") and not e.get("run_error")]
        successes = sum(1 for e in valid if e.get("success"))
        with_close = sum(1 for e in rows if isinstance(e.get("close_actions"), (int, float)) and e["close_actions"] > 0)
        has_close = any(isinstance(e.get("close_actions"), (int, float)) for e in rows)
        out.append(
            {
                "arm": arm,
                "scheduled": len(rows),
                "completed": sum(1 for e in rows if e.get("completed")),
                "valid": len(valid),
                "successes": successes,
                "success_rate_valid": (successes / len(valid)) if valid else 0.0,
                "runtime_errors": sum(1 for e in rows if e.get("run_error")),
                "episodes_with_close_action": with_close if has_close else "—",
                "execution_audits_verified": len(rows),
                "audits_verified": len(rows),
            }
        )
    return out


def _compute_totals(episodes: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "episodes": len(episodes),
        "completed": sum(1 for e in episodes if e.get("completed")),
        "successes": sum(1 for e in episodes if e.get("success")),
        "runtime_errors": sum(1 for e in episodes if e.get("run_error")),
        "actions": sum(int(e.get("actions") or 0) for e in episodes),
        "simulation_steps": sum(int(e.get("steps") or 0) for e in episodes),
        "verified": len(episodes),
    }


__all__ = [
    "EXTERNAL_CAMS",
    "RAW_RECORDS",
    "TRACKED_TOOLS",
    "WRIST_CAMS",
    "build_atif_episode_summary_and_detail",
    "build_traj_store_study",
    "build_workdir_episode_detail",
    "build_workdir_study",
    "collect_dynamic_entries",
    "collect_worker_entries",
    "discover_workdir_episodes",
    "episodes_to_csv",
    "extract_frames_from_events",
    "index_session_media",
    "is_dynamic_worklist",
    "is_traj_store_source",
    "is_work_dir",
    "load_episode_media",
    "parse_attempt_number",
    "read_gz_json_safe",
    "read_json_safe",
    "read_jsonl_safe",
    "read_traj_store_wire_request",
    "read_workdir_wire_request",
    "resolve_camera_slots",
    "resolve_exchange_root",
    "resolve_preview_images",
    "sanitize_id",
    "select_storyboard_frames",
    "sort_attempt_names_numeric",
    "summarize_quality",
    "to_timestamp",
    "utc_now_iso",
]
