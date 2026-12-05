"""Stage 4: Media deduplication, ATIF block conversion, and crop/locate/camera calibration enrichment."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from traj_store.alignment import AlignmentOutcome, InternalToolResultSpec, strip_tool_namespace
from traj_store.ingest.stages.contracts import (
    Stage1Artifacts,
    Stage2Turns,
    Stage3Aligned,
    Stage4Media,
    safe_resolve_session_relpath,
)
from traj_store.media import MediaRegistry, derive_crop_calibration
from traj_store.models import (
    EpisodeCalibrationPrecision,
    ObsCalibrationPrecision,
)

_OVERLAY_PREFIXES = ("triangulate_", "locate_", "crop_zoom_", "overlay_")


def _strip_overlay_prefix(cam_name: str) -> str:
    for prefix in _OVERLAY_PREFIXES:
        if cam_name.startswith(prefix):
            return cam_name[len(prefix) :]
    return cam_name


def _parse_int_box_xyxy(raw_box: Any) -> list[int] | None:
    if not isinstance(raw_box, list) or len(raw_box) != 4:
        return None
    parsed: list[int] = []
    for item in raw_box:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        val = float(item)
        if not math.isfinite(val):
            return None
        parsed.append(int(round(val)))
    return parsed


def _parse_float_pair(raw: Any) -> list[float] | None:
    if not isinstance(raw, list) or len(raw) != 2:
        return None
    parsed: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        val = float(item)
        if not math.isfinite(val):
            return None
        parsed.append(val)
    return parsed


def convert_blocks_to_atif(
    raw_value: Any,
    *,
    session_dir: Path,
    media_registry: MediaRegistry,
    source_role: str,
    step_id: int,
    tool_call_id: str | None,
    register_observations: bool,
    text_block_types: frozenset[str],
    image_block_types: frozenset[str],
    extract_image_ref_fn: Callable[[dict[str, Any]], tuple[str | None, str | None]],
    unarchived_note: str,
    none_as_empty: bool = False,
    untyped_dict_as_json: bool = False,
    obs_ids_out: list[str] | None = None,
    image_sha256s_out: list[str] | None = None,
    blob_id_by_ref_out: dict[str, str] | None = None,
) -> tuple[str | list[dict[str, Any]], list[str]]:
    """Convert wire text/image blocks to ATIF string or ordered ContentPart list."""
    notes: list[str] = []
    if none_as_empty and raw_value is None:
        return "", notes
    if isinstance(raw_value, str):
        return raw_value, notes
    if isinstance(raw_value, dict):
        if untyped_dict_as_json and not raw_value.get("type"):
            return json.dumps(raw_value, ensure_ascii=False), notes
        blocks: list[Any] = [raw_value]
    elif isinstance(raw_value, list):
        blocks = raw_value
    else:
        return json.dumps(raw_value, ensure_ascii=False, default=str), notes

    parts: list[dict[str, Any]] = []
    has_image = False

    for block in blocks:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype in text_block_types:
            parts.append({"type": "text", "text": str(block.get("text") or "")})
        elif btype in image_block_types:
            rel_path, declared_mime = extract_image_ref_fn(block)
            if rel_path is None:
                notes.append(unarchived_note)
                continue
            resolved = safe_resolve_session_relpath(session_dir, rel_path)
            if resolved is None:
                notes.append(f"missing_image_file:{rel_path}")
                continue
            blob = media_registry.register_file(resolved, declared_media_type=declared_mime)
            has_image = True
            if blob_id_by_ref_out is not None:
                blob_id_by_ref_out[rel_path] = blob.blob_id
            if image_sha256s_out is not None:
                image_sha256s_out.append(blob.sha256)
            if register_observations:
                obs = media_registry.add_observation(
                    blob_id=blob.blob_id,
                    source_role="user_initial" if source_role == "user_initial" else "tool_output",
                    step_id=step_id,
                    tool_call_id=tool_call_id,
                )
                if obs_ids_out is not None:
                    obs_ids_out.append(obs.obs_id)
            parts.append(
                {
                    "type": "image",
                    "source": {
                        "media_type": blob.media_type,
                        "path": f"media://{blob.blob_id}",
                    },
                }
            )

    if not parts:
        return "", notes
    if not has_image and len(parts) == 1:
        return parts[0]["text"], notes
    return parts, notes


def _resolve_camera_name(
    *,
    blob: Any,
    idx_obs: int,
    tr_cam_by_sha: dict[str, list[str]],
    used_cam_idx: dict[str, int],
    tr_images: list[dict[str, Any]],
    image_cameras: list[Any],
) -> str | None:
    cam_name: str | None = None
    if blob is not None and blob.sha256 in tr_cam_by_sha:
        cam_list = tr_cam_by_sha[blob.sha256]
        use_i = used_cam_idx.get(blob.sha256, 0)
        if use_i < len(cam_list):
            cam_name = cam_list[use_i]
            used_cam_idx[blob.sha256] = use_i + 1
    if cam_name is None and idx_obs < len(tr_images):
        raw_n = tr_images[idx_obs].get("name")
        if isinstance(raw_n, str):
            cam_name = raw_n
    if cam_name is None and idx_obs < len(image_cameras):
        cam_name = str(image_cameras[idx_obs])
    return cam_name


def _enrich_crop_zoom_observation(
    *,
    oid: str,
    idx_obs: int,
    blob: Any,
    cam_name: str | None,
    output: dict[str, Any],
    snapshot_id: str | None,
    short_snap: str | None,
    media_registry: MediaRegistry,
    obs_by_id: dict[str, Any],
    calibrated_crops: dict[str, dict[str, Any]] | None,
) -> ObsCalibrationPrecision:
    crop_entry: dict[str, Any] = output
    crops_list = output.get("crops")
    if isinstance(crops_list, list) and crops_list:
        matched_obs = next(
            (
                item
                for item in crops_list
                if isinstance(item, dict) and cam_name and item.get("image_camera") == cam_name
            ),
            None,
        )
        if matched_obs is None and idx_obs < len(crops_list) and isinstance(crops_list[idx_obs], dict):
            matched_obs = crops_list[idx_obs]
        if matched_obs is not None:
            crop_entry = matched_obs

    raw_src_cam = crop_entry.get("camera")
    src_camera = raw_src_cam if isinstance(raw_src_cam, str) else None
    if src_camera is None and cam_name:
        src_camera = _strip_overlay_prefix(cam_name)
    parent_obs = media_registry.find_parent_observation(
        snapshot_id, src_camera, exclude_obs_id=oid
    )
    parent_cal = (
        json.loads(parent_obs.calibration_json)
        if parent_obs is not None and parent_obs.calibration_json
        else None
    )
    crop_box = _parse_int_box_xyxy(crop_entry.get("crop_box_xyxy"))
    raw_scale = _parse_float_pair(crop_entry.get("scale_xy"))
    derived_cal, cal_prec = derive_crop_calibration(
        parent_cal,
        crop_box,
        output_width=blob.width if blob is not None else None,
        output_height=blob.height if blob is not None else None,
        scale_xy=raw_scale,
        parent_calibration_precision=(
            parent_obs.calibration_precision if parent_obs is not None else None
        ),
    )
    derived_scale = (
        derived_cal["scale_xy"]
        if isinstance(derived_cal, dict) and isinstance(derived_cal.get("scale_xy"), list)
        else raw_scale
    )
    updated = media_registry.update_observation(
        oid,
        camera=cam_name or (f"crop_zoom_{src_camera}" if src_camera else "crop_zoom"),
        snapshot_id=snapshot_id,
        short_snapshot_id=short_snap,
        parent_obs_id=parent_obs.obs_id if parent_obs is not None else None,
        crop_box_xyxy=crop_box,
        scale_xy=derived_scale,
        calibration_precision=cal_prec,
        calibration_dict=derived_cal,
    )
    obs_by_id[oid] = updated
    if calibrated_crops is not None and isinstance(derived_cal, dict):
        calibrated_crops[oid] = derived_cal
    return cal_prec


def _enrich_locate_observation(
    *,
    oid: str,
    cam_name: str | None,
    output: dict[str, Any],
    snapshot_id: str | None,
    short_snap: str | None,
    alias_to_snapshot: dict[str, str],
    snapshot_to_alias: dict[str, str],
    media_registry: MediaRegistry,
    obs_by_id: dict[str, Any],
) -> ObsCalibrationPrecision:
    req_snap_raw = output.get("requested_snapshot_id") or output.get("snapshot_id")
    req_snap = alias_to_snapshot.get(req_snap_raw, req_snap_raw) if isinstance(req_snap_raw, str) else snapshot_id
    base_cam = _strip_overlay_prefix(cam_name) if cam_name else None
    parent_obs = media_registry.find_parent_observation(req_snap, base_cam, exclude_obs_id=oid)
    cal_prec: ObsCalibrationPrecision = (
        parent_obs.calibration_precision if parent_obs is not None else "unavailable"
    )
    cal_json = parent_obs.calibration_json if parent_obs is not None else None
    updated = media_registry.update_observation(
        oid,
        camera=cam_name,
        snapshot_id=req_snap,
        short_snapshot_id=snapshot_to_alias.get(req_snap) if req_snap else short_snap,
        parent_obs_id=parent_obs.obs_id if parent_obs is not None else None,
        calibration_precision=cal_prec,
        calibration_json=cal_json,
    )
    obs_by_id[oid] = updated
    return cal_prec


def _enrich_standard_observation(
    *,
    oid: str,
    cam_name: str | None,
    cam_cal_map: dict[str, Any],
    obs_count: int,
    snapshot_id: str | None,
    short_snap: str | None,
    episode_cal_precision: EpisodeCalibrationPrecision,
    media_registry: MediaRegistry,
    obs_by_id: dict[str, Any],
) -> ObsCalibrationPrecision:
    cal_dict = cam_cal_map.get(cam_name) if cam_name else None
    if not isinstance(cal_dict, dict) and len(cam_cal_map) == 1 and obs_count == 1:
        only_cam, only_cal = next(iter(cam_cal_map.items()))
        if isinstance(only_cal, dict):
            cam_name = cam_name or str(only_cam)
            cal_dict = only_cal
    if isinstance(cal_dict, dict) and "intrinsic_K" in cal_dict:
        cal_prec: ObsCalibrationPrecision = episode_cal_precision
    else:
        cal_prec = "unavailable"
        cal_dict = None
    updated = media_registry.update_observation(
        oid,
        camera=cam_name,
        snapshot_id=snapshot_id,
        short_snapshot_id=short_snap,
        calibration_precision=cal_prec,
        calibration_dict=cal_dict,
    )
    obs_by_id[oid] = updated
    return cal_prec


def _enrich_observations_from_result(
    *,
    matched: InternalToolResultSpec,
    obs_ids: list[str],
    obs_by_id: dict[str, Any],
    media_registry: MediaRegistry,
    alias_to_snapshot: dict[str, str],
    snapshot_to_alias: dict[str, str],
    episode_cal_precision: EpisodeCalibrationPrecision,
    calibrated_crops: dict[str, dict[str, Any]] | None = None,
) -> list[ObsCalibrationPrecision]:
    output: dict[str, Any] = matched.output if isinstance(matched.output, dict) else {}
    snapshot_id = matched.snapshot_id
    short_snap = snapshot_to_alias.get(snapshot_id) if snapshot_id else None
    raw_cam_cal = output.get("camera_calibration")
    cam_cal_map: dict[str, Any] = raw_cam_cal if isinstance(raw_cam_cal, dict) else {}
    norm_tool = strip_tool_namespace(matched.tool_name)
    tr_images = matched.images
    raw_img_cams = output.get("image_cameras")
    image_cameras: list[Any] = raw_img_cams if isinstance(raw_img_cams, list) else []

    tr_cam_by_sha: dict[str, list[str]] = {}
    for idx_img, img_meta in enumerate(tr_images):
        img_sha = matched.image_sha256s[idx_img] if idx_img < len(matched.image_sha256s) else None
        if img_sha is None:
            continue
        cam_n = img_meta.get("name")
        if not isinstance(cam_n, str) and idx_img < len(image_cameras):
            cam_n = str(image_cameras[idx_img])
        if isinstance(cam_n, str):
            tr_cam_by_sha.setdefault(img_sha, []).append(cam_n)

    used_cam_idx: dict[str, int] = {}
    obs_cal_precisions: list[ObsCalibrationPrecision] = []

    for idx_obs, oid in enumerate(obs_ids):
        obs = obs_by_id.get(oid)
        if obs is None:
            continue
        blob = media_registry.get_blob(obs.blob_id)
        cam_name = _resolve_camera_name(
            blob=blob,
            idx_obs=idx_obs,
            tr_cam_by_sha=tr_cam_by_sha,
            used_cam_idx=used_cam_idx,
            tr_images=tr_images,
            image_cameras=image_cameras,
        )
        if norm_tool == "crop_zoom":
            prec = _enrich_crop_zoom_observation(
                oid=oid,
                idx_obs=idx_obs,
                blob=blob,
                cam_name=cam_name,
                output=output,
                snapshot_id=snapshot_id,
                short_snap=short_snap,
                media_registry=media_registry,
                obs_by_id=obs_by_id,
                calibrated_crops=calibrated_crops,
            )
        elif norm_tool == "locate":
            prec = _enrich_locate_observation(
                oid=oid,
                cam_name=cam_name,
                output=output,
                snapshot_id=snapshot_id,
                short_snap=short_snap,
                alias_to_snapshot=alias_to_snapshot,
                snapshot_to_alias=snapshot_to_alias,
                media_registry=media_registry,
                obs_by_id=obs_by_id,
            )
        else:
            prec = _enrich_standard_observation(
                oid=oid,
                cam_name=cam_name,
                cam_cal_map=cam_cal_map,
                obs_count=len(obs_ids),
                snapshot_id=snapshot_id,
                short_snap=short_snap,
                episode_cal_precision=episode_cal_precision,
                media_registry=media_registry,
                obs_by_id=obs_by_id,
            )
        obs_cal_precisions.append(prec)

    return obs_cal_precisions


def _find_v1_wait_for_tool_source(
    tc: dict[str, Any],
    obs_ids: list[str],
    obs_by_id: dict[str, Any],
    media_registry: MediaRegistry,
    results_by_execution_id: dict[str, list[InternalToolResultSpec]],
) -> InternalToolResultSpec | None:
    """In legacy v1 async sessions, link `wait_for_tool(job_id=...)` observations via unique execution_id + image SHA256."""
    if strip_tool_namespace(str(tc.get("function_name") or "")) != "wait_for_tool":
        return None
    if not obs_ids or not results_by_execution_id:
        return None
    args = tc.get("arguments")
    if not isinstance(args, dict):
        return None
    job_id = args.get("job_id")
    if not isinstance(job_id, str) or not job_id:
        return None
    cands = results_by_execution_id.get(job_id) or []
    if len(cands) != 1:
        return None
    cand = cands[0]
    obs_shas = [
        blob.sha256
        for oid in obs_ids
        if (obs := obs_by_id.get(oid)) is not None
        and (blob := media_registry.get_blob(obs.blob_id)) is not None
    ]
    if not obs_shas or Counter(obs_shas) != Counter(cand.valid_image_sha256s):
        return None
    return cand


def _summarize_obs_precision(
    obs_cal_precisions: list[ObsCalibrationPrecision],
) -> ObsCalibrationPrecision:
    for level in ("derived_crop", "float64_raw", "v1_quantized"):
        if level in obs_cal_precisions:
            return level
    return "unavailable"


def _apply_matched_result_enrichment(
    *,
    tc_extra: dict[str, Any],
    obs_res: dict[str, Any] | None,
    matched: InternalToolResultSpec,
    obs_ids: list[str],
    obs_by_id: dict[str, Any],
    media_registry: MediaRegistry,
    alias_to_snapshot: dict[str, str],
    snapshot_to_alias: dict[str, str],
    episode_cal_precision: EpisodeCalibrationPrecision,
    calibrated_crops: dict[str, dict[str, Any]] | None,
) -> None:
    if matched.duration_s is not None:
        tc_extra["duration_s"] = round(matched.duration_s, 6)
    if matched.physics_step_range is not None:
        tc_extra["physics_step_range"] = [
            matched.physics_step_range[0],
            matched.physics_step_range[1],
        ]
    if matched.stop_reason is not None:
        tc_extra["stop_reason"] = matched.stop_reason
    if matched.subtask_index is not None:
        tc_extra["subtask_index"] = matched.subtask_index

    output: dict[str, Any] = matched.output if isinstance(matched.output, dict) else {}
    snapshot_id = matched.snapshot_id
    short_snap = snapshot_to_alias.get(snapshot_id) if snapshot_id else None

    obs_cal_precisions = _enrich_observations_from_result(
        matched=matched,
        obs_ids=obs_ids,
        obs_by_id=obs_by_id,
        media_registry=media_registry,
        alias_to_snapshot=alias_to_snapshot,
        snapshot_to_alias=snapshot_to_alias,
        episode_cal_precision=episode_cal_precision,
        calibrated_crops=calibrated_crops,
    )
    if obs_res is None:
        return

    res_extra = obs_res.setdefault("extra", {})
    res_extra["alignment_status"] = "matched"
    if snapshot_id is not None:
        res_extra["snapshot_id"] = snapshot_id
    if short_snap is not None:
        res_extra["short_snapshot_id"] = short_snap
    if obs_ids:
        res_extra["obs_ids"] = obs_ids
    res_extra["calibration_precision"] = _summarize_obs_precision(obs_cal_precisions)
    if isinstance(output.get("state"), dict):
        res_extra["robot_state"] = output["state"]
    if isinstance(output.get("feedback"), dict):
        res_extra["feedback"] = output["feedback"]
    if matched.physics_steps:
        res_extra["physics_schema"] = "robouse_ee_v1"
        res_extra["physics_steps"] = matched.physics_steps


def enrich_aligned_steps_and_observations(
    *,
    steps: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    alignment: AlignmentOutcome,
    media_registry: MediaRegistry,
    obs_ids_by_call_id: dict[str, list[str]],
    alias_to_snapshot: dict[str, str],
    snapshot_to_alias: dict[str, str],
    episode_cal_precision: EpisodeCalibrationPrecision,
    results_by_execution_id: dict[str, list[InternalToolResultSpec]] | None = None,
    calibrated_crops_out: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Attach offline high-precision truth to steps/tool_calls/observations ONLY on matched calls (P0-2/P0-4)."""
    obs_by_id = {obs.obs_id: obs for obs in media_registry.observations}
    exec_map = results_by_execution_id or {}

    for step in steps:
        if step.get("source") != "agent":
            continue
        obs_results = (step.get("observation") or {}).get("results") or []
        obs_result_by_call_id: dict[str, dict[str, Any]] = {
            str(r.get("source_call_id")): r
            for r in obs_results
            if isinstance(r, dict) and r.get("source_call_id") is not None
        }

        for tc in step.get("tool_calls") or []:
            wire_id = str(tc.get("tool_call_id") or "")
            rec = alignment.records_by_wire_id.get(wire_id)
            tc_extra = tc.setdefault("extra", {})
            if rec is not None:
                tc_extra["alignment"] = rec.model_dump(mode="json")

            matched = alignment.matched_results_by_wire_id.get(wire_id)
            obs_ids = list(obs_ids_by_call_id.get(wire_id) or [])
            obs_res = obs_result_by_call_id.get(wire_id)

            if matched is None:
                wait_src = (
                    _find_v1_wait_for_tool_source(tc, obs_ids, obs_by_id, media_registry, exec_map)
                    if (rec is None or rec.status == "unmatched")
                    else None
                )
                if wait_src is not None:
                    _enrich_observations_from_result(
                        matched=wait_src,
                        obs_ids=obs_ids,
                        obs_by_id=obs_by_id,
                        media_registry=media_registry,
                        alias_to_snapshot=alias_to_snapshot,
                        snapshot_to_alias=snapshot_to_alias,
                        episode_cal_precision=episode_cal_precision,
                        calibrated_crops=calibrated_crops_out,
                    )
                if obs_res is not None:
                    res_extra = obs_res.setdefault("extra", {})
                    res_extra["alignment_status"] = rec.status if rec is not None else "unmatched"
                    if obs_ids:
                        res_extra["obs_ids"] = obs_ids
                    if wait_src is not None:
                        res_extra["async_source_execution_id"] = wait_src.execution_id
                continue

            _apply_matched_result_enrichment(
                tc_extra=tc_extra,
                obs_res=obs_res,
                matched=matched,
                obs_ids=obs_ids,
                obs_by_id=obs_by_id,
                media_registry=media_registry,
                alias_to_snapshot=alias_to_snapshot,
                snapshot_to_alias=snapshot_to_alias,
                episode_cal_precision=episode_cal_precision,
                calibrated_crops=calibrated_crops_out,
            )


def run_stage4_media_calibration(
    stage1: Stage1Artifacts,
    stage2: Stage2Turns,
    stage3: Stage3Aligned,
) -> Stage4Media:
    """Execute Stage 4: enrich aligned steps/observations and compute derived crop calibrations."""
    calibrated_crops: dict[str, dict[str, Any]] = {}
    enrich_aligned_steps_and_observations(
        steps=stage3.enriched_steps,
        alignment=stage3.alignment,
        media_registry=stage2.media_registry,
        obs_ids_by_call_id=stage2.obs_ids_by_call_id,
        alias_to_snapshot=stage1.artifacts.alias_to_snapshot,
        snapshot_to_alias=stage1.artifacts.snapshot_to_alias,
        episode_cal_precision=stage1.episode_cal_precision,
        results_by_execution_id=stage1.artifacts.results_by_execution_id,
        calibrated_crops_out=calibrated_crops,
    )
    blob_id_by_ref = {blob.sha256: blob.blob_id for blob in stage2.media_registry.blobs}
    return Stage4Media(
        registry=stage2.media_registry,
        blob_id_by_ref=blob_id_by_ref,
        calibrated_crops=calibrated_crops,
    )
