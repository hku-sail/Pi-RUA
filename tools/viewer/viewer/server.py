"""Unified read-only Experiments Hub, live Dashboard, and embedded Trace Viewer CLI & compatibility facade."""

from __future__ import annotations

import argparse
from pathlib import Path

from .app import DASHBOARD_STATIC, create_app
from .auth import load_or_create_auth_config, validate_host_auth_policy
from .catalog import (
    _describe_run,
    _discover_watched_run_dirs,
    _is_batch_dir,
    _project_verified,
    _quick_batch_status,
    _resolve_workspace_allowed_roots,
    _resolve_workspace_watch_roots,
    _state_signature,
    _verified_plan,
)


def _format_display_host(host: str) -> str:
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    if ":" in display_host and not display_host.startswith("["):
        return f"[{display_host}]"
    return display_host


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch-dir",
        "--run-dir",
        "--trace-root",
        dest="batch_dir",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument(
        "--label",
        dest="labels",
        action="append",
        default=[],
        help="Optional label(s) for explicit trace roots",
    )
    parser.add_argument(
        "--watch-root",
        dest="watch_roots",
        type=Path,
        action="append",
        default=[],
        help="Directory to watch for live & new experiment runs (e.g. work_dirs); repeatable",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="Workspace root (automatically watches work_dirs and work_dirs/registered_paths.json)",
    )
    parser.add_argument(
        "--allow-root",
        dest="allowed_roots",
        type=Path,
        action="append",
        default=[],
        help="Additional root directory explicitly whitelisted for registered_paths.json; repeatable",
    )
    parser.add_argument("--readonly", action="store_true", help="Disable metadata edits (tags/notes/pins)")
    parser.add_argument("--no-trace", action="store_true", help="Disable embedded Trace Viewer backend")
    parser.add_argument("--trace-only", action="store_true", help="Serve Trace Viewer UI directly at /")
    parser.add_argument(
        "--auth",
        action="store_true",
        help="Require entry-key + HttpOnly cookie authentication (mandatory for non-loopback hosts)",
    )
    parser.add_argument(
        "--auth-dir",
        type=Path,
        default=None,
        help="Directory storing entry & cookie_token secret files (used with --auth)",
    )
    parser.add_argument(
        "--legacy-url-auth",
        action="store_true",
        help="Allow deprecated GET /open/<key> and /open-trace/<key> entry URLs (disabled by default)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not args.batch_dir and not args.watch_roots and args.workspace is None:
        parser.error("Provide at least one --run-dir, --watch-root, or --workspace")

    try:
        validate_host_auth_policy(args.host, auth_enabled=args.auth)
        auth_cfg = load_or_create_auth_config(args.auth_dir) if args.auth else None
    except ValueError as exc:
        parser.error(str(exc))

    if auth_cfg is not None:
        url_host = _format_display_host(args.host)
        if not args.trace_only:
            print(f"Dashboard:    http://{url_host}:{args.port}/login?next=/dashboard#key={auth_cfg.entry_key}", flush=True)
        if not args.no_trace or args.trace_only:
            print(f"Trace Viewer: http://{url_host}:{args.port}/login?next=/trace#key={auth_cfg.entry_key}", flush=True)
        if args.legacy_url_auth:
            print("Warning: --legacy-url-auth enabled; URL-path entry keys are deprecated.", flush=True)

    import uvicorn

    uvicorn.run(
        create_app(
            args.batch_dir or None,
            watch_roots=args.watch_roots or None,
            workspace=args.workspace,
            allowed_roots=args.allowed_roots or None,
            readonly=args.readonly,
            enable_trace=(not args.no_trace) or args.trace_only,
            trace_only=args.trace_only,
            trace_labels=args.labels or None,
            auth=auth_cfg,
            legacy_url_auth=args.legacy_url_auth,
        ),
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()


__all__ = [
    "DASHBOARD_STATIC",
    "_describe_run",
    "_discover_watched_run_dirs",
    "_is_batch_dir",
    "_project_verified",
    "_quick_batch_status",
    "_resolve_workspace_allowed_roots",
    "_resolve_workspace_watch_roots",
    "_state_signature",
    "_verified_plan",
    "create_app",
    "main",
]
