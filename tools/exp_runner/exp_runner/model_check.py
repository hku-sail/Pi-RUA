"""Parallel health, TTFB/total speed, 2-turn vision+tool preflight, and quota monitor across `configs/models/*.yaml`."""

from __future__ import annotations

import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import httpx
from rich.console import Console
from rich.table import Table
from rich.text import Text

from pi_rua.runtime.provider.preflight import (
    extract_terminal_response,
    normalize_usage,
)
from pi_rua.runtime.provider.preflight import (
    run_preflight as _pi_rua_run_preflight,
)
from pi_rua.runtime.provider.registry import build_provider_adapter

from .config import load_env_file_vars, read_yaml, resolve_runtime_config_path

run_preflight = _pi_rua_run_preflight


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if name in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _run_preflight_in_subprocess(
    kwargs: dict[str, Any],
    *,
    extra_env: Mapping[str, str],
) -> dict[str, Any]:
    """Run pi_rua's run_preflight in a child interpreter with merged env, leaving parent os.environ untouched."""
    env = dict(os.environ)
    for k, v in extra_env.items():
        env.setdefault(str(k), str(v))
    payload = {
        **kwargs,
        "output": str(Path(kwargs["output"]).resolve()),
    }
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from pi_rua.runtime.provider.preflight import run_preflight\n"
        "kw = json.loads(sys.stdin.read())\n"
        "kw['output'] = Path(kw['output'])\n"
        "res = run_preflight(**kw)\n"
        "print(json.dumps(res, ensure_ascii=False))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        input=json.dumps(payload),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Isolated preflight subprocess failed (rc={proc.returncode}): {detail[:400]}")
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("Isolated preflight subprocess produced no JSON output")
    return json.loads(lines[-1])


def run_model_preflight(
    *,
    output: Path,
    profile: str,
    base_url: str,
    model: str,
    api_key: str,
    proxy: str | None = None,
    timeout_s: float = 300.0,
    max_retries: int = 4,
    retry_backoff_s: float = 6.0,
    reasoning_effort: str | None = None,
    first_tool_choice: str = "auto",
    second_tool_choice: str = "auto",
    extra_env: Mapping[str, str] | None = None,
    preflight_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute preflight without ever mutating global ``os.environ``."""
    target_fn = preflight_fn or run_preflight
    kwargs: dict[str, Any] = {
        "output": output,
        "profile": profile,
        "base_url": base_url,
        "model": model,
        "api_key": api_key,
        "proxy": proxy,
        "timeout_s": timeout_s,
        "max_retries": max_retries,
        "retry_backoff_s": retry_backoff_s,
        "reasoning_effort": reasoning_effort,
        "first_tool_choice": first_tool_choice,
        "second_tool_choice": second_tool_choice,
    }
    clean_extra = {str(k): str(v) for k, v in (extra_env or {}).items()}
    if clean_extra and _accepts_kwarg(target_fn, "extra_env"):
        kwargs["extra_env"] = clean_extra
        return target_fn(**kwargs)
    if clean_extra and target_fn is _pi_rua_run_preflight:
        missing = {k: v for k, v in clean_extra.items() if k not in os.environ}
        if missing:
            return _run_preflight_in_subprocess(kwargs, extra_env=missing)
    return target_fn(**kwargs)

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _extract_error_hint(status_code: int, raw_bytes: bytes) -> str:
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    try:
        data = json.loads(text)
    except ValueError:
        return f"HTTP {status_code}: {text[:120]}"
    err = data.get("error") if isinstance(data, dict) else None
    if isinstance(err, dict):
        upstream = err.get("upstream_body")
        if isinstance(upstream, dict) and isinstance(upstream.get("error"), dict):
            err = upstream["error"]
        code = err.get("code") or err.get("type") or ""
        msg = err.get("message") or str(err)
        if status_code == 429 or "TPM" in str(code) or "RateLimit" in str(code):
            return f"HTTP 429 RateLimit ({code or msg[:60]})"
        return f"HTTP {status_code} {code}: {msg}"[:140]
    return f"HTTP {status_code}: {text[:120]}"


def _resolve_isolated_credentials(model_cfg: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    """Resolve (url, key, skip_reason) without mutating global os.environ."""
    file_vars = load_env_file_vars(model_cfg.get("env_file"))
    raw_provider_env = model_cfg.get("provider_env")
    provider_vars = (
        {str(k): str(v) for k, v in raw_provider_env.items()}
        if isinstance(raw_provider_env, dict)
        else {}
    )
    merged = {**provider_vars, **file_vars, **os.environ}
    url_env = model_cfg.get("provider_url_env")
    url = (merged.get(url_env) if url_env else None) or model_cfg.get("provider_url")
    if not url:
        return None, None, f"Unconfigured URL (set {url_env})"
    key_env = model_cfg["api_key_env"]
    key = merged.get(key_env) or str(model_cfg.get("api_key_default") or "")
    if not key:
        hint = f" ({model_cfg.get('env_file')})" if model_cfg.get("env_file") else ""
        return url, None, f"Missing {key_env}{hint}"
    return url, key, None


def _run_ping_in_subprocess(
    *,
    name: str,
    model_cfg: dict[str, Any],
    runtime_cfg: dict[str, Any],
    timeout_s: float,
    url: str,
    key: str,
    base_info: dict[str, Any],
    extra_env: Mapping[str, str],
) -> dict[str, Any]:
    """Execute `_probe_ping_in_process` in an isolated child process with merged `provider_env`."""
    env = dict(os.environ)
    for k, v in extra_env.items():
        env.setdefault(str(k), str(v))
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [p for p in existing_pp.split(os.pathsep) if p]
    for mod_name in ("exp_runner", "pi_rua"):
        mod = sys.modules.get(mod_name)
        mod_file = getattr(mod, "__file__", None)
        if mod_file:
            parent = str(Path(mod_file).resolve().parent.parent)
            if parent not in pp_parts:
                pp_parts.insert(0, parent)
    if pp_parts:
        env["PYTHONPATH"] = os.pathsep.join(pp_parts)

    payload = {
        "name": name,
        "model_cfg": model_cfg,
        "runtime_cfg": runtime_cfg,
        "timeout_s": timeout_s,
        "url": url,
        "key": key,
    }
    script = (
        "import json, sys\n"
        "from exp_runner.model_check import _probe_ping_in_process\n"
        "req = json.loads(sys.stdin.read())\n"
        "res = _probe_ping_in_process(\n"
        "    req['name'], req['model_cfg'], req['runtime_cfg'], req['timeout_s'],\n"
        "    url=req['url'], key=req['key'],\n"
        ")\n"
        "print(json.dumps(res, ensure_ascii=False))\n"
    )
    start = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            input=json.dumps(payload, ensure_ascii=False),
            env=env,
            capture_output=True,
            text=True,
            timeout=max(float(timeout_s) + 15.0, 30.0),
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
            if key:
                detail = detail.replace(key, "[REDACTED]")
            return {
                **base_info,
                "status": "failed",
                "http_status": None,
                "ttfb_s": None,
                "elapsed_s": round(time.monotonic() - start, 3),
                "tokens": None,
                "cached_tokens": None,
                "detail": f"Isolated ping subprocess failed (rc={proc.returncode}): {detail}"[:140],
            }
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return {
                **base_info,
                "status": "failed",
                "http_status": None,
                "ttfb_s": None,
                "elapsed_s": round(time.monotonic() - start, 3),
                "tokens": None,
                "cached_tokens": None,
                "detail": "Isolated ping subprocess produced no JSON output",
            }
        return json.loads(lines[-1])
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        if key:
            msg = msg.replace(key, "[REDACTED]")
        return {
            **base_info,
            "status": "failed",
            "http_status": None,
            "ttfb_s": None,
            "elapsed_s": round(time.monotonic() - start, 3),
            "tokens": None,
            "cached_tokens": None,
            "detail": msg[:140],
        }


def _probe_ping_in_process(
    name: str,
    model_cfg: dict[str, Any],
    runtime_cfg: dict[str, Any],
    timeout_s: float,
    *,
    url: str,
    key: str,
) -> dict[str, Any]:
    base_info = {
        "config": name,
        "model": str(model_cfg.get("model", "")),
        "profile": str(model_cfg.get("provider_profile", "")),
        "mode": "ping",
    }
    profile = model_cfg["provider_profile"]
    is_messages = profile.endswith(".messages")
    client_protocol = "messages" if is_messages else "responses"
    adapter = build_provider_adapter(profile, client_protocol=client_protocol)
    open_session: Any = getattr(adapter, "open_session", None)
    session: Any = open_session(None, url) if callable(open_session) else None

    if is_messages:
        payload: dict[str, Any] = {
            "model": model_cfg["model"],
            "stream": True,
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "Reply with the single word OK."}],
        }
    else:
        payload = {
            "model": model_cfg["model"],
            "stream": True,
            "max_output_tokens": 128,
            "store": False,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "Reply with the single word OK."}]}],
        }
        if model_cfg.get("reasoning_effort") is not None:
            payload["reasoning"] = {"effort": model_cfg["reasoning_effort"]}

    start = time.monotonic()
    try:
        encoded = adapter.encode_request(payload)
        headers: dict[str, str] = {"Authorization": f"Bearer {key}"}
        if is_messages:
            headers["anthropic-version"] = "2023-06-01"
        exchange: dict[str, Any] = {"provider_attempts": []}
        if session is not None:
            session.prepare_request(encoded.body, headers, exchange)
        req_path = "/v1/messages" if is_messages else "/v1/responses"
        target = (
            adapter.target_url(url, req_path)
            if hasattr(adapter, "target_url")
            else url.rstrip("/") + ("/messages" if is_messages else "/responses")
        )
        proxy = runtime_cfg.get("default_proxy") if model_cfg.get("use_proxy") else None
        client_kwargs: dict[str, Any] = {"timeout": timeout_s, "trust_env": False}
        if proxy:
            client_kwargs["proxy"] = proxy

        ttfb_s: float | None = None
        chunks: list[bytes] = []
        req_start = time.monotonic()
        with httpx.Client(**client_kwargs) as client:
            with client.stream("POST", target, json=encoded.body, headers=headers) as resp:
                http_status = resp.status_code
                for chunk in resp.iter_bytes():
                    if ttfb_s is None:
                        ttfb_s = round(time.monotonic() - req_start, 3)
                    chunks.append(chunk)
        elapsed_s = round(time.monotonic() - req_start, 3)
        raw = b"".join(chunks)

        if http_status != 200:
            st = "rate_limited" if http_status == 429 else "failed"
            return {
                **base_info,
                "status": st,
                "http_status": http_status,
                "ttfb_s": ttfb_s,
                "elapsed_s": elapsed_s,
                "tokens": None,
                "cached_tokens": None,
                "detail": _extract_error_hint(http_status, raw),
            }

        decoded = adapter.decode_response(raw, encoded.decode_state).body
        if is_messages:
            from pi_rua.runtime.provider.protocols.messages import message_response

            reply_obj = message_response(decoded)
            usage = normalize_usage(reply_obj.get("usage"))
            out_text = "".join(
                str(part.get("text") or "")
                for part in (reply_obj.get("content") or [])
                if isinstance(part, dict) and part.get("type") == "text"
            ).strip()
            ok = reply_obj.get("type") == "message" and bool(reply_obj.get("stop_reason"))
            preview = out_text.replace("\n", " ")[:40] or f"stop_reason={reply_obj.get('stop_reason')}"
        else:
            reply_obj = extract_terminal_response(decoded)
            usage = normalize_usage(reply_obj.get("usage"))
            out_text = "".join(
                str(part.get("text") or "")
                for item in (reply_obj.get("output") or [])
                if isinstance(item, dict)
                for part in (item.get("content") or [])
                if isinstance(part, dict)
            ).strip()
            ok = reply_obj.get("status") in {"completed", "incomplete"}
            preview = out_text.replace("\n", " ")[:40] or f"status={reply_obj.get('status')}"
        return {
            **base_info,
            "status": "ok" if ok else "failed",
            "http_status": 200,
            "ttfb_s": ttfb_s,
            "elapsed_s": elapsed_s,
            "tokens": usage.get("total_tokens"),
            "cached_tokens": usage.get("cached_tokens"),
            "detail": f"Reply: {preview!r}",
        }
    except Exception as exc:
        elapsed_s = round(time.monotonic() - start, 3)
        msg = f"{type(exc).__name__}: {exc}"
        if key:
            msg = msg.replace(key, "[REDACTED]")
        return {
            **base_info,
            "status": "failed",
            "http_status": None,
            "ttfb_s": None,
            "elapsed_s": elapsed_s,
            "tokens": None,
            "cached_tokens": None,
            "detail": msg[:140],
        }
    finally:
        if session is not None:
            session.close()


def _probe_ping_one(
    name: str,
    model_cfg: dict[str, Any],
    runtime_cfg: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    url, key, skip_reason = _resolve_isolated_credentials(model_cfg)
    base_info = {
        "config": name,
        "model": str(model_cfg.get("model", "")),
        "profile": str(model_cfg.get("provider_profile", "")),
        "mode": "ping",
    }
    if skip_reason or not url or not key:
        return {
            **base_info,
            "status": "skipped",
            "http_status": None,
            "ttfb_s": None,
            "elapsed_s": None,
            "tokens": None,
            "cached_tokens": None,
            "detail": skip_reason or "Skipped",
        }
    raw_provider_env = model_cfg.get("provider_env")
    extra_env = {str(k): str(v) for k, v in raw_provider_env.items()} if isinstance(raw_provider_env, dict) else {}
    missing = {k: v for k, v in extra_env.items() if k not in os.environ}
    if missing:
        return _run_ping_in_subprocess(
            name=name,
            model_cfg=model_cfg,
            runtime_cfg=runtime_cfg,
            timeout_s=timeout_s,
            url=url,
            key=key,
            base_info=base_info,
            extra_env=missing,
        )
    return _probe_ping_in_process(name, model_cfg, runtime_cfg, timeout_s, url=url, key=key)


def _probe_full_one(
    name: str,
    model_cfg: dict[str, Any],
    runtime_cfg: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    """Thread-safe 2-turn vision + mock-tool preflight check without mutating process proxy env vars."""
    url, key, skip_reason = _resolve_isolated_credentials(model_cfg)
    base_info = {
        "config": name,
        "model": str(model_cfg.get("model", "")),
        "profile": str(model_cfg.get("provider_profile", "")),
        "mode": "full",
    }
    if skip_reason or not url or not key:
        return {
            **base_info,
            "status": "skipped",
            "http_status": None,
            "ttfb_s": None,
            "elapsed_s": None,
            "r1_s": None,
            "r2_s": None,
            "tokens": None,
            "cached_tokens": None,
            "detail": skip_reason or "Skipped",
        }

    proxy = runtime_cfg.get("default_proxy") if model_cfg.get("use_proxy") else None
    pf_opts = model_cfg.get("preflight") or {}
    raw_provider_env = model_cfg.get("provider_env")
    extra_env = {str(k): str(v) for k, v in raw_provider_env.items()} if isinstance(raw_provider_env, dict) else None
    with tempfile.TemporaryDirectory(prefix=f"check-{name}-") as tmp:
        out_dir = Path(tmp) / "gate"
        t0 = time.monotonic()
        summary = run_model_preflight(
            output=out_dir,
            profile=model_cfg["provider_profile"],
            base_url=url,
            model=model_cfg["model"],
            api_key=key,
            proxy=proxy,
            timeout_s=timeout_s,
            reasoning_effort=model_cfg.get("reasoning_effort"),
            first_tool_choice=pf_opts.get("first_tool_choice", "auto"),
            second_tool_choice=pf_opts.get("second_tool_choice", "auto"),
            extra_env=extra_env,
        )
        total_s = round(time.monotonic() - t0, 3)
        reqs = summary.get("requests", [])
        r1 = reqs[0] if len(reqs) > 0 else {}
        r2 = reqs[1] if len(reqs) > 1 else {}
        passed = bool(summary.get("passed"))

        http_status = r2.get("http_status") or r1.get("http_status")
        if passed:
            status = "ok"
            detail = f"2-turn vision+tool OK (R1={r1.get('elapsed_s')}s, R2={r2.get('elapsed_s')}s)"
        else:
            status = "rate_limited" if http_status == 429 else "failed"
            detail = str(summary.get("error") or "Preflight failed")
            for rname in ("dual_image_tool", "tool_feedback"):
                sse_f = out_dir / f"{rname}.response.sse"
                if sse_f.is_file() and http_status and http_status != 200:
                    detail = _extract_error_hint(http_status, sse_f.read_bytes())
                    break

        tot_tok = sum((r.get("normalized_usage") or {}).get("total_tokens") or 0 for r in reqs) or None
        cached_tok = sum((r.get("normalized_usage") or {}).get("cached_tokens") or 0 for r in reqs)
        return {
            **base_info,
            "status": status,
            "http_status": http_status,
            "ttfb_s": r1.get("first_bytes_s"),
            "elapsed_s": total_s,
            "r1_s": r1.get("elapsed_s"),
            "r2_s": r2.get("elapsed_s"),
            "tokens": tot_tok,
            "cached_tokens": cached_tok if tot_tok is not None else None,
            "detail": detail,
        }


def fetch_code_router_quota() -> dict[str, Any] | None:
    """Query the configured router `/api/v1/quota/self` endpoint for daily usage states."""
    try:
        import importlib

        auth_mod = importlib.import_module("inhouse.provider_backends.code_router.auth")
        mgr = auth_mod.CodeRouterAuthManager()
        auth = mgr.get()
        req = Request(
            f"{auth.base_url}/api/v1/quota/self",
            headers={"Authorization": f"Bearer {auth.api_key}"},
            method="GET",
        )
        with urlopen(req, timeout=10) as resp:
            data = json.load(resp)
        return {"user": auth.user, "quota": data}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _make_console() -> Console:
    if sys.stdout.isatty():
        cols = shutil.get_terminal_size((140, 24)).columns
        return Console(width=max(cols, 110), soft_wrap=False)
    return Console(width=148, force_terminal=False, soft_wrap=False)


def _status_badge(status: str) -> Text:
    if status == "ok":
        return Text("PASS", style="bold green")
    if status == "rate_limited":
        return Text("429", style="bold yellow")
    if status == "skipped":
        return Text("SKIP", style="dim")
    return Text("FAIL", style="bold red")


def _fmt_sec(val: float | None) -> str:
    return f"{val:.2f}s" if isinstance(val, (int, float)) else "—"


def render_report(
    console: Console,
    results: list[dict[str, Any]],
    *,
    mode: str,
    quota_info: dict[str, Any] | None,
    wall_s: float,
) -> None:
    now_str = datetime.now(SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M:%S CST")
    ok_cnt = sum(r["status"] == "ok" for r in results)
    rl_cnt = sum(r["status"] == "rate_limited" for r in results)
    fail_cnt = sum(r["status"] == "failed" for r in results)
    skip_cnt = sum(r["status"] == "skipped" for r in results)

    title = (
        f"Model Monitor ({mode.upper()}) · {now_str} · "
        f"wall={wall_s:.2f}s  [PASS={ok_cnt}  429={rl_cnt}  FAIL={fail_cnt}  SKIP={skip_cnt}]"
    )
    table = Table(title=title, expand=False, header_style="bold cyan", pad_edge=False)
    table.add_column("Model Config", style="bold white", min_width=18, no_wrap=True)
    table.add_column("State", min_width=5, no_wrap=True)
    table.add_column("TTFB", justify="right", min_width=6, no_wrap=True)
    if mode == "full":
        table.add_column("R1 / R2", justify="right", min_width=13, no_wrap=True)
    table.add_column("Total", justify="right", style="bold", min_width=6, no_wrap=True)
    table.add_column("Tok(Hit)", justify="right", min_width=8, no_wrap=True)
    table.add_column("Profile", style="dim", min_width=22, no_wrap=True)
    table.add_column("Detail", min_width=20, overflow="fold")

    rank = {"ok": 0, "rate_limited": 1, "failed": 2, "skipped": 3}
    ordered = sorted(
        results,
        key=lambda r: (rank.get(r["status"], 9), r["elapsed_s"] if r["elapsed_s"] is not None else 9999.0, r["config"]),
    )

    for r in ordered:
        tok_str = "—"
        if r.get("tokens") is not None:
            c = r.get("cached_tokens")
            tok_str = f"{r['tokens']} ({c})" if c else str(r["tokens"])
        row = [
            r["config"],
            _status_badge(r["status"]),
            _fmt_sec(r.get("ttfb_s")),
        ]
        if mode == "full":
            r1_s, r2_s = r.get("r1_s"), r.get("r2_s")
            row.append(f"{_fmt_sec(r1_s)} / {_fmt_sec(r2_s)}" if (r1_s is not None or r2_s is not None) else "—")
        row.extend(
            [
                _fmt_sec(r.get("elapsed_s")),
                tok_str,
                r["profile"],
                r.get("detail", ""),
            ]
        )
        table.add_row(*row)

    console.print(table)

    if quota_info:
        if "error" in quota_info:
            console.print(f"[dim]Code Router Quota: unavailable ({quota_info['error']})[/dim]")
        else:
            q = quota_info.get("quota") or {}
            user = quota_info.get("user") or q.get("user") or "cowork"
            total_q = q.get("total") or q.get("dailyTotal") or {}
            state = total_q.get("state") or q.get("state") or "unknown"
            pct = total_q.get("usedPercent", q.get("usedPercent"))
            pct_s = f"{pct:.1f}%" if isinstance(pct, (int, float)) else str(pct or "0%")
            models_q = q.get("models") or []
            parts = [f"user={user}", f"overall={state} ({pct_s})"]
            if isinstance(models_q, list):
                for mq in models_q[:6]:
                    if isinstance(mq, dict) and mq.get("model"):
                        mp = mq.get("usedPercent")
                        ms = mq.get("state", "")
                        mp_s = f"{mp:.1f}%" if isinstance(mp, (int, float)) else ms
                        parts.append(f"{mq['model']}={mp_s}({ms})")
            elif isinstance(models_q, dict):
                for mname, mq in list(models_q.items())[:6]:
                    if isinstance(mq, dict):
                        mp = mq.get("usedPercent")
                        ms = mq.get("state", "")
                        mp_s = f"{mp:.1f}%" if isinstance(mp, (int, float)) else ms
                        parts.append(f"{mname}={mp_s}({ms})")
            console.print("[cyan]Code Router Daily Quota:[/cyan] " + " · ".join(parts))


def run_check_models_once(
    ws: Path,
    *,
    models: list[str] | None = None,
    mode: str = "ping",
    timeout: float = 45.0,
    concurrency: int = 10,
    quota: bool = True,
    as_json: bool = False,
    console: Console | None = None,
) -> tuple[list[dict[str, Any]], int]:
    active_console = console or _make_console()
    runtime_cfg = read_yaml(resolve_runtime_config_path(ws))
    model_files = sorted((ws / "configs" / "models").glob("*.yaml"))

    selected: list[tuple[str, dict[str, Any]]] = []
    for mf in model_files:
        name = mf.stem
        if models:
            if not any(q == name or q in name for q in models):
                continue
        selected.append((name, read_yaml(mf)))

    if not selected:
        active_console.print("[red]No matching model YAML configs found in configs/models/[/red]")
        return [], 2

    t0 = time.monotonic()
    probe_fn = _probe_full_one if mode == "full" else _probe_ping_one
    workers = max(1, min(concurrency, len(selected)))

    results: list[dict[str, Any]] = []
    quota_info: dict[str, Any] | None = None

    with ThreadPoolExecutor(max_workers=workers + (1 if quota else 0)) as pool:
        fut_map = {
            pool.submit(probe_fn, name, cfg, runtime_cfg, timeout): name
            for name, cfg in selected
        }
        quota_fut = pool.submit(fetch_code_router_quota) if quota else None

        for fut in as_completed(fut_map):
            results.append(fut.result())
        if quota_fut is not None:
            quota_info = quota_fut.result()

    wall_s = round(time.monotonic() - t0, 3)

    if as_json:
        payload = {
            "timestamp": datetime.now(SHANGHAI_TZ).isoformat(),
            "mode": mode,
            "wall_s": wall_s,
            "results": sorted(results, key=lambda x: x["config"]),
            "code_router_quota": quota_info,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        render_report(active_console, results, mode=mode, quota_info=quota_info, wall_s=wall_s)

    has_hard_failure = any(r["status"] == "failed" for r in results)
    return results, (1 if has_hard_failure else 0)


def run_check_models(
    ws: Path,
    *,
    models: list[str] | None = None,
    mode: str = "ping",
    timeout: float = 45.0,
    concurrency: int = 10,
    quota: bool = True,
    watch: float = 0.0,
    as_json: bool = False,
) -> int:
    console = _make_console()
    if watch <= 0:
        _, code = run_check_models_once(
            ws,
            models=models,
            mode=mode,
            timeout=timeout,
            concurrency=concurrency,
            quota=quota,
            as_json=as_json,
            console=console,
        )
        return code

    try:
        while True:
            if not as_json:
                console.clear()
            run_check_models_once(
                ws,
                models=models,
                mode=mode,
                timeout=timeout,
                concurrency=concurrency,
                quota=quota,
                as_json=as_json,
                console=console,
            )
            if not as_json:
                console.print(f"\n[dim]Refreshing in {watch:.0f}s ... (Ctrl-C to stop)[/dim]")
            time.sleep(watch)
    except KeyboardInterrupt:
        return 0
