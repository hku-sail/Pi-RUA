"""Command-line interface for traj_store (`python -m traj_store <cmd>` / `traj-store <cmd>`)."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Literal, TextIO

from traj_store.atif_io import load_atif_directory_bundle, unpack_episode
from traj_store.config import StoreLockTimeoutError, load_storage_config
from traj_store.exporter import export_dataset
from traj_store.saver import _refresh_save_report_after_compact, pack_run, pack_session
from traj_store.storage.parquet_store import (
    TrajectoryReader,
    compact_store,
    gc_store,
)
from traj_store.verifier import verify_store


def _parse_outputs_arg(raw: str | list[str] | None) -> list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, list):
        return [str(part).strip() for part in raw if str(part).strip()]
    return [part.strip() for part in raw.split(",") if part.strip()]


def _parse_duration_s(raw: str) -> float:
    text = raw.strip().lower()
    if text.endswith("h"):
        return float(text[:-1]) * 3600.0
    if text.endswith("m"):
        return float(text[:-1]) * 60.0
    if text.endswith("d"):
        return float(text[:-1]) * 86400.0
    if text.endswith("s"):
        return float(text[:-1])
    return float(text)


EXIT_STORE_LOCK_CONFLICT = 75


def _is_lock_conflict_error(message: str | None) -> bool:
    if not message:
        return False
    return (
        message.startswith("BlockingIOError:")
        or message.startswith("StoreLockTimeoutError:")
        or message.startswith("TimeoutError:")
        or "store_lock_conflict" in message
    )


def _build_storage_config_from_mapping(opts: dict[str, Any]) -> Any:
    cli_overrides: dict[str, Any] = {}
    outputs = _parse_outputs_arg(opts.get("outputs"))
    if outputs is not None:
        cli_overrides["outputs"] = outputs
    if opts.get("link_mode") is not None:
        cli_overrides["raw"] = {"link_mode": opts["link_mode"]}
    if opts.get("container") is not None:
        cli_overrides.setdefault("atif", {})["container"] = opts["container"]
    if opts.get("shard_size") is not None:
        cli_overrides.setdefault("atif", {}).setdefault("parquet", {})["shard_size"] = int(
            opts["shard_size"]
        )
    if opts.get("row_group_rows") is not None:
        cli_overrides.setdefault("atif", {}).setdefault("parquet", {})["row_group_rows"] = int(
            opts["row_group_rows"]
        )
    if opts.get("max_row_group_mb") is not None:
        cli_overrides.setdefault("atif", {}).setdefault("parquet", {})["max_row_group_mb"] = int(
            opts["max_row_group_mb"]
        )
    if opts.get("video") is not None:
        cli_overrides["video"] = bool(opts["video"])

    raw_scenario = str(opts.get("scenario") or "offline")
    if raw_scenario == "online":
        scenario: Literal["offline", "online"] = "online"
    elif raw_scenario == "offline":
        scenario = "offline"
    else:
        raise ValueError(f"Unsupported scenario: {raw_scenario!r}")
    cfg_path = Path(opts["config"]) if opts.get("config") is not None else None
    return load_storage_config(
        config_path=cfg_path,
        cli_overrides=cli_overrides,
        scenario=scenario,
    )


def _build_storage_config_from_args(args: argparse.Namespace) -> Any:
    return _build_storage_config_from_mapping(
        {
            "outputs": getattr(args, "outputs", None),
            "link_mode": getattr(args, "link_mode", None),
            "container": getattr(args, "container", None),
            "shard_size": getattr(args, "shard_size", None),
            "row_group_rows": getattr(args, "row_group_rows", None),
            "max_row_group_mb": getattr(args, "max_row_group_mb", None),
            "video": getattr(args, "video", None),
            "scenario": getattr(args, "scenario", None),
            "config": getattr(args, "config", None),
        }
    )


def _add_storage_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=None, help="YAML config path")
    parser.add_argument(
        "--outputs",
        type=str,
        default=None,
        help="Comma-separated outputs: raw | atif | raw,atif",
    )
    parser.add_argument(
        "--container",
        choices=["parquet", "directory"],
        default=None,
        help="ATIF storage container",
    )
    parser.add_argument(
        "--link-mode",
        choices=["copy", "hardlink"],
        default=None,
        help="Raw archive link mode",
    )
    parser.add_argument("--shard-size", type=int, default=None)
    parser.add_argument("--row-group-rows", type=int, default=None)
    parser.add_argument("--max-row-group-mb", type=int, default=None)
    parser.add_argument(
        "--video",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable copying replay video to viz/videos/",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing conflicting outputs")


def _cmd_pack_episode(args: argparse.Namespace) -> int:
    cfg = _build_storage_config_from_args(args)
    run_meta: dict[str, Any] = {}
    if getattr(args, "meta_json", None) is not None:
        raw_meta = json.loads(Path(args.meta_json).read_text(encoding="utf-8"))
        if not isinstance(raw_meta, dict):
            raise ValueError(f"--meta-json must contain a JSON object, got {type(raw_meta).__name__}")
        run_meta.update(raw_meta)
    if args.run_id:
        run_meta["run_id"] = args.run_id
    if args.episode_id:
        run_meta["episode_id"] = args.episode_id
    if args.attempt_id:
        run_meta["attempt_id"] = args.attempt_id

    res = pack_session(
        args.session_dir,
        args.out,
        run_meta=run_meta or None,
        config=cfg,
        overwrite=args.overwrite,
    )
    lock_conflict = any(
        item.status == "failed" and _is_lock_conflict_error(item.error)
        for item in res.outputs.values()
    )
    payload: dict[str, Any] = {
        "ok": res.ok,
        "episode_key": res.episode_key,
        "episode_file_key": res.episode_file_key,
        "outputs": {k: v.to_dict() for k, v in res.outputs.items()},
    }
    if lock_conflict:
        payload["error_type"] = "store_lock_conflict"
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if res.ok:
        return 0
    return EXIT_STORE_LOCK_CONFLICT if lock_conflict else 1


def _write_ndjson(stream: TextIO, obj: dict[str, Any]) -> None:
    stream.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
    stream.flush()


def _extract_worker_pack_params(
    req: dict[str, Any],
) -> tuple[Path, Path, dict[str, Any] | None, Any, bool, float | None]:
    raw_opts = req.get("options")
    opts: dict[str, Any] = dict(raw_opts) if isinstance(raw_opts, dict) else {}
    for key in (
        "outputs",
        "link_mode",
        "container",
        "shard_size",
        "row_group_rows",
        "max_row_group_mb",
        "video",
        "scenario",
        "config",
    ):
        if key in req and req[key] is not None:
            opts[key] = req[key]

    session_raw = req.get("session_dir") or req.get("raw_source_dir")
    out_raw = req.get("store_root") or req.get("out")
    if not session_raw:
        raise ValueError("pack request requires 'session_dir' or 'raw_source_dir'")
    if not out_raw:
        raise ValueError("pack request requires 'store_root' or 'out'")

    run_meta: dict[str, Any] = {}
    if isinstance(opts.get("run_meta"), dict):
        run_meta.update(opts["run_meta"])
    if isinstance(req.get("run_meta"), dict):
        run_meta.update(req["run_meta"])
    if req.get("run_id"):
        run_meta["run_id"] = str(req["run_id"])
    ep_id = req.get("episode_id") or req.get("job_id")
    if ep_id:
        run_meta["episode_id"] = str(ep_id)
    if req.get("attempt_id"):
        run_meta["attempt_id"] = str(req["attempt_id"])

    cfg = _build_storage_config_from_mapping(opts)
    overwrite = bool(req.get("overwrite", opts.get("overwrite", False)))
    raw_timeout = req.get("lock_timeout_s", opts.get("lock_timeout_s"))
    lock_timeout_s = float(raw_timeout) if raw_timeout is not None else None
    return Path(str(session_raw)), Path(str(out_raw)), (run_meta or None), cfg, overwrite, lock_timeout_s


def _handle_pack_worker_request(req: dict[str, Any]) -> dict[str, Any]:
    req_id = req.get("request_id")
    session_dir, store_root, run_meta, cfg, overwrite, lock_timeout_s = _extract_worker_pack_params(req)

    prev_timeout = os.environ.get("TRAJ_STORE_LOCK_TIMEOUT_S")
    try:
        if lock_timeout_s is not None:
            os.environ["TRAJ_STORE_LOCK_TIMEOUT_S"] = str(lock_timeout_s)
        res = pack_session(
            session_dir,
            store_root,
            run_meta=run_meta,
            config=cfg,
            overwrite=overwrite,
        )
    finally:
        if lock_timeout_s is not None:
            if prev_timeout is None:
                os.environ.pop("TRAJ_STORE_LOCK_TIMEOUT_S", None)
            else:
                os.environ["TRAJ_STORE_LOCK_TIMEOUT_S"] = prev_timeout

    lock_conflict = any(
        item.status == "failed" and _is_lock_conflict_error(item.error)
        for item in res.outputs.values()
    )
    failed_errs = [
        f"{k}: {v.error}" for k, v in res.outputs.items() if v.status == "failed" and v.error
    ]
    atif_out = res.outputs.get("atif")
    if atif_out is not None and atif_out.size_bytes is not None:
        total_bytes = int(atif_out.size_bytes)
    else:
        total_bytes = sum(int(item.size_bytes) for item in res.outputs.values() if item.size_bytes is not None)
    payload: dict[str, Any] = {
        "ok": res.ok,
        "episode_key": res.episode_key,
        "episode_file_key": res.episode_file_key,
        "atif_dir": atif_out.path if atif_out is not None else None,
        "manifest_sha256": atif_out.sha256 if atif_out is not None else None,
        "total_bytes": total_bytes,
        "outputs": {k: v.to_dict() for k, v in res.outputs.items()},
        "error": "; ".join(failed_errs) if failed_errs else None,
    }
    if req_id is not None:
        payload["request_id"] = req_id
    if lock_conflict:
        payload["error_type"] = "store_lock_conflict"
    return payload


def _cmd_pack_worker(_args: argparse.Namespace) -> int:
    """Persistent NDJSON pack-worker: logs strictly to stderr, NDJSON strictly on stdout."""
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)
    protocol_out = sys.stdout
    _write_ndjson(protocol_out, {"op": "ready", "version": 1})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError as exc:
            _write_ndjson(protocol_out, {"ok": False, "error": f"invalid_json: {exc}"})
            continue
        if not isinstance(req, dict):
            _write_ndjson(protocol_out, {"ok": False, "error": "request must be a JSON object"})
            continue

        req_id = req.get("request_id")
        op = str(req.get("op") or "pack").strip().lower()
        if op in {"shutdown", "close", "exit"}:
            resp: dict[str, Any] = {"op": "shutdown", "ok": True}
            if req_id is not None:
                resp["request_id"] = req_id
            _write_ndjson(protocol_out, resp)
            return 0
        if op == "ping":
            resp = {"op": "pong", "ok": True}
            if req_id is not None:
                resp["request_id"] = req_id
            _write_ndjson(protocol_out, resp)
            continue
        if op not in {"pack", "pack_episode"}:
            resp = {"ok": False, "error": f"unsupported_op: {op!r}"}
            if req_id is not None:
                resp["request_id"] = req_id
            _write_ndjson(protocol_out, resp)
            continue

        try:
            with contextlib.redirect_stdout(sys.stderr):
                resp = _handle_pack_worker_request(req)
        except (BlockingIOError, StoreLockTimeoutError) as exc:
            resp = {
                "ok": False,
                "error_type": "store_lock_conflict",
                "error": f"{type(exc).__name__}: {exc}",
            }
            if req_id is not None:
                resp["request_id"] = req_id
        except Exception as exc:
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if req_id is not None:
                resp["request_id"] = req_id
        _write_ndjson(protocol_out, resp)
    return 0


def _cmd_pack_run(args: argparse.Namespace) -> int:
    cfg = _build_storage_config_from_args(args)
    rep = pack_run(
        args.run_dir,
        args.out,
        compact_after=not args.no_compact,
        config=cfg,
        overwrite=args.overwrite,
    )
    lock_conflict = any(
        item.status == "failed" and _is_lock_conflict_error(item.error)
        for ep in rep.episodes
        for item in ep.outputs.values()
    )
    payload: dict[str, Any] = {
        "ok": rep.ok,
        "run_id": rep.run_id,
        "store_root": str(rep.store_root),
        "total_episodes": len(rep.episodes),
        "succeeded": rep.succeeded_count,
        "failed": rep.failed_count,
        "compacted_shards": rep.compact_report.shards_written if rep.compact_report else [],
    }
    if lock_conflict:
        payload["error_type"] = "store_lock_conflict"
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if rep.ok:
        return 0
    return EXIT_STORE_LOCK_CONFLICT if lock_conflict else 1


def _cmd_compact(args: argparse.Namespace) -> int:
    rep = compact_store(
        args.store_root,
        shard_size=args.shard_size,
        row_group_rows=args.row_group_rows,
        max_row_group_mb=args.max_row_group_mb,
        recompact_all=args.recompact_all,
    )
    if rep.compacted_episode_paths:
        _refresh_save_report_after_compact(Path(args.store_root), rep.compacted_episode_paths)
    print(
        json.dumps(
            {
                "store_root": str(rep.store_root),
                "previous_manifest_version": rep.previous_manifest_version,
                "new_manifest_version": rep.new_manifest_version,
                "episodes_compacted": rep.episodes_compacted,
                "shards_written": rep.shards_written,
                "warnings": rep.warnings,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_gc(args: argparse.Namespace) -> int:
    older_s = _parse_duration_s(args.older_than)
    rep = gc_store(
        args.store_root,
        older_than_s=older_s,
        keep_manifests=args.keep_manifests,
        dry_run=args.dry_run,
    )
    print(
        json.dumps(
            {
                "store_root": str(rep.store_root),
                "current_manifest_version": rep.current_manifest_version,
                "kept_manifests": rep.kept_manifests,
                "deleted_files": rep.deleted_files,
                "skipped_recent_files": rep.skipped_recent_files,
                "reclaimed_bytes": rep.reclaimed_bytes,
                "dry_run": rep.dry_run,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    root = Path(args.store_root)
    if not (root / "data" / "CURRENT").is_file() and (root / "atif").is_dir():
        raise ValueError(
            f"Store {root} uses ATIF directory container ('atif/'), not Parquet ('data/CURRENT'); "
            f"DuckDB SQL query requires a Parquet container."
        )
    with TrajectoryReader(root) as reader:
        rows = reader.query_sql(args.sql)
    print(json.dumps(rows, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    root = Path(args.store_root)
    bundle = None
    if (root / "data" / "CURRENT").is_file():
        with TrajectoryReader(root) as reader:
            bundle = reader.get_episode(args.episode_key, include_media=args.include_media)
    elif (root / "atif").is_dir():
        for ep_dir in sorted(p for p in (root / "atif").iterdir() if p.is_dir() and not p.is_symlink()):
            if ep_dir.name.startswith("."):
                continue
            traj_p = ep_dir / "trajectory.json"
            if traj_p.is_symlink() or not traj_p.is_file():
                continue
            try:
                head = json.loads(traj_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(head, dict) and (
                head.get("session_id") == args.episode_key or ep_dir.name == args.episode_key
            ):
                bundle = load_atif_directory_bundle(ep_dir, include_media=args.include_media)
                break
        if bundle is None:
            raise KeyError(f"Episode {args.episode_key!r} not found in {root / 'atif'}")
    else:
        raise FileNotFoundError(f"No Parquet or ATIF directory container found in {root}")

    payload: dict[str, Any] = {
        "episode_key": bundle.episode_key,
        "episode_file_key": bundle.episode_file_key,
        "revision": bundle.revision,
        "scalars": bundle.scalars,
        "num_exchanges": len(bundle.exchanges),
        "num_steps_atif": len(bundle.trajectory.get("steps") or []),
        "num_image_observations": len(bundle.image_observations),
        "extra": bundle.extra,
    }
    if args.include_media and bundle.media_blobs is not None:
        payload["media_blobs"] = [b.metadata_dict() for b in bundle.media_blobs]
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    rep = export_dataset(
        args.store_roots,
        args.output,
        fmt=args.format,
        only_success=args.only_success,
        only_trainable=not args.include_untrainable,
        require_same_tools_sha256=not args.allow_mixed_tools,
        allow_oracle_assisted=args.allow_oracle_assisted,
        image_mode=args.image_mode,
        image_path_mode=args.image_path_mode,
        max_seq_tokens=args.max_seq_tokens,
        vision_patch_factor=args.vision_patch_factor,
        tokenizer_json=args.tokenizer_json,
        reasoning_effort=args.reasoning_effort,
        thinking_mode=args.thinking_mode,
        require_reasoning=args.require_reasoning,
        allow_partial=not args.disallow_partial,
    )
    print(
        json.dumps(
            {
                "output_dir": str(rep.output_dir),
                "format": rep.fmt,
                "exported_episodes": rep.exported_episodes,
                "exported_samples": rep.exported_samples,
                "skipped_count": len(rep.skipped_episodes),
                "effective_tools_sha256": rep.effective_tools_sha256,
                "dataset_path": str(rep.dataset_path) if rep.dataset_path else None,
                "manifest_path": str(rep.manifest_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_unpack(args: argparse.Namespace) -> int:
    res = unpack_episode(
        args.store_root,
        args.episode_key,
        args.output,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {
                "episode_key": res.episode_key,
                "episode_file_key": res.episode_file_key,
                "target_dir": str(res.target_dir),
                "trajectory_path": str(res.trajectory_path),
                "image_count": res.image_count,
                "total_bytes": res.total_bytes,
                "skipped": res.skipped,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    rep = verify_store(args.store_root, source_run=args.source_run)
    print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
    return 0 if rep.ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="traj_store", description="Robot GPT Trajectory Store CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ep = sub.add_parser("pack-episode", help="Pack a single episode session")
    p_ep.add_argument("session_dir", type=Path)
    p_ep.add_argument("--out", type=Path, required=True)
    p_ep.add_argument("--run-id", type=str, default=None)
    p_ep.add_argument("--episode-id", type=str, default=None)
    p_ep.add_argument("--attempt-id", type=str, default=None)
    p_ep.add_argument(
        "--meta-json",
        type=Path,
        default=None,
        help="Optional JSON file containing full run_meta fields (benchmark, suite, task, seed, model, etc.)",
    )
    p_ep.add_argument(
        "--scenario",
        choices=["offline", "online"],
        default="offline",
        help="Default storage configuration preset (offline=[atif], online=[raw, atif])",
    )
    _add_storage_flags(p_ep)
    p_ep.set_defaults(func=_cmd_pack_episode)

    p_pw = sub.add_parser(
        "pack-worker",
        help="Run persistent NDJSON pack worker over stdin/stdout (logs isolated to stderr)",
    )
    p_pw.set_defaults(func=_cmd_pack_worker)

    p_run = sub.add_parser("pack-run", help="Pack all episodes discovered in a run work_dir")
    p_run.add_argument("run_dir", type=Path)
    p_run.add_argument("--out", type=Path, default=None)
    p_run.add_argument("--no-compact", action="store_true")
    _add_storage_flags(p_run)
    p_run.set_defaults(func=_cmd_pack_run)

    p_cmp = sub.add_parser("compact", help="Compact staged Parquet files into immutable shards")
    p_cmp.add_argument("store_root", type=Path)
    p_cmp.add_argument("--shard-size", type=int, default=100)
    p_cmp.add_argument("--row-group-rows", type=int, default=10)
    p_cmp.add_argument("--max-row-group-mb", type=int, default=64)
    p_cmp.add_argument("--recompact-all", action="store_true")
    p_cmp.set_defaults(func=_cmd_compact)

    p_gc = sub.add_parser("gc", help="Garbage collect unreferenced staging/shard/manifest/tmp files")
    p_gc.add_argument("store_root", type=Path)
    p_gc.add_argument("--older-than", type=str, default="3600", help="Age threshold (e.g. 3600, 1h, 30m)")
    p_gc.add_argument("--keep-manifests", type=int, default=3)
    p_gc.add_argument("--dry-run", action="store_true")
    p_gc.set_defaults(func=_cmd_gc)

    p_q = sub.add_parser("query", help="Run DuckDB SQL query over episodes")
    p_q.add_argument("store_root", type=Path)
    p_q.add_argument("sql", type=str)
    p_q.set_defaults(func=_cmd_query)

    p_ins = sub.add_parser("inspect", help="Inspect one episode's metadata and structure")
    p_ins.add_argument("store_root", type=Path)
    p_ins.add_argument("episode_key", type=str)
    p_ins.add_argument("--include-media", action="store_true")
    p_ins.set_defaults(func=_cmd_inspect)

    p_exp = sub.add_parser("export", help="Export training dataset from one or more stores")
    p_exp.add_argument("store_roots", type=Path, nargs="+")
    p_exp.add_argument("-o", "--output", type=Path, required=True)
    p_exp.add_argument(
        "--format",
        choices=["openai_messages", "ms_swift", "atif_dir", "qwen3_sft"],
        default="openai_messages",
    )
    p_exp.add_argument("--only-success", action="store_true")
    p_exp.add_argument("--include-untrainable", action="store_true")
    p_exp.add_argument("--allow-mixed-tools", action="store_true")
    p_exp.add_argument("--allow-oracle-assisted", action="store_true")
    p_exp.add_argument("--image-mode", choices=["files", "base64"], default="files")
    p_exp.add_argument(
        "--image-path-mode",
        choices=["relative", "absolute", "base64"],
        default="relative",
        help="Image reference mode in exported JSONL (default: relative to output dir)",
    )
    p_exp.add_argument(
        "--max-seq-tokens",
        type=int,
        default=None,
        help="Optional max sequence token budget (text + smart_resize vision tokens) for qwen3_sft",
    )
    p_exp.add_argument("--vision-patch-factor", type=int, default=28)
    p_exp.add_argument("--tokenizer-json", type=Path, default=None)
    p_exp.add_argument("--reasoning-effort", choices=["xhigh", "medium", "low", "none"], default="medium")
    p_exp.add_argument("--thinking-mode", choices=["preserve", "strip"], default="preserve")
    p_exp.add_argument("--require-reasoning", action="store_true")
    p_exp.add_argument("--disallow-partial", action="store_true")
    p_exp.set_defaults(func=_cmd_export)

    p_unp = sub.add_parser("unpack", help="Unpack one episode to a standard ATIF-v1.8 directory")
    p_unp.add_argument("store_root", type=Path)
    p_unp.add_argument("episode_key", type=str)
    p_unp.add_argument("-o", "--output", type=Path, required=True)
    p_unp.add_argument("--overwrite", action="store_true")
    p_unp.set_defaults(func=_cmd_unpack)

    p_ver = sub.add_parser("verify", help="Verify store integrity (and optionally reconcile with source run)")
    p_ver.add_argument("store_root", type=Path)
    p_ver.add_argument("--source-run", type=Path, default=None)
    p_ver.set_defaults(func=_cmd_verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (BlockingIOError, StoreLockTimeoutError) as exc:
        payload = {
            "ok": False,
            "error_type": "store_lock_conflict",
            "error": f"{type(exc).__name__}: {exc}",
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        print(f"Error: store_lock_conflict: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_STORE_LOCK_CONFLICT
    except Exception as exc:
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
