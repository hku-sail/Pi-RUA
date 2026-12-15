"""Entry-key + HttpOnly cookie authentication and strict security headers for the unified Pi-RUA Viewer."""

from __future__ import annotations

import hmac
import json
import logging
import os
import re
import secrets
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlencode

from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

COOKIE_NAME = "__Host-rua-dash"
SECURE_COOKIE_NAME = COOKIE_NAME
PLAIN_COOKIE_NAME = "rua-dash"
ACCEPTED_COOKIE_NAMES = (SECURE_COOKIE_NAME, PLAIN_COOKIE_NAME)
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
TRUSTED_PROXY_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
MIN_TOKEN_LEN = 16
DEFAULT_AUTH_DIR = Path.home() / ".local" / "share" / "pi-rua" / "viewer-auth"
MAX_AUTH_BODY_BYTES = 16 * 1024

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob:; "
    "style-src 'self' 'unsafe-inline'; "
    "script-src 'self'; "
    "object-src 'none'; "
    "frame-ancestors 'none'"
)

SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"content-security-policy", CONTENT_SECURITY_POLICY.encode("ascii")),
)

_PUBLIC_LOGIN_ASSET_PATHS = frozenset({"/static/shared/login.js", "/static/shared/tokens.css"})
_EPISODE_RE = re.compile(r"^[A-Za-z0-9_-]{1,180}$")
_MESSAGE_RE = re.compile(r"^conversation-message-[0-9]{1,8}$")

_LOGIN_PAGE_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Pi-RUA Viewer · Sign In</title>
  <link rel="stylesheet" href="/static/shared/tokens.css">
  <style>
    body { margin: 0; min-height: 100vh; display: grid; place-items: center; background: var(--paper, #f6f4ee); color: var(--ink, #25231f); font-family: var(--font-sans, system-ui, sans-serif); }
    .login-card { width: min(420px, 92vw); padding: 28px; background: var(--surface, #fffefb); border: 1px solid var(--line, #e2ddd2); border-radius: 12px; box-shadow: var(--shadow, 0 8px 24px rgba(37, 35, 31, 0.08)); }
    .login-title { margin: 0 0 8px; font-size: 20px; font-weight: 600; }
    .login-sub { margin: 0 0 18px; font-size: 13px; color: var(--ink-muted, #6b655c); line-height: 1.5; }
    .login-field { width: 100%; box-sizing: border-box; padding: 10px 12px; border: 1px solid var(--line-strong, #cfc8ba); border-radius: 8px; font: inherit; background: var(--surface, #fffefb); color: inherit; }
    .login-btn { margin-top: 12px; width: 100%; padding: 10px 14px; border: 0; border-radius: 8px; background: var(--brand, #a34f36); color: #fff; font: inherit; font-weight: 600; cursor: pointer; }
    .login-status { margin-top: 12px; min-height: 18px; font-size: 13px; color: var(--err, #a6342a); }
  </style>
</head>
<body>
  <main class="login-card">
    <h1 class="login-title">Pi-RUA Viewer</h1>
    <p class="login-sub">Enter your viewer access key, or open the terminal link containing <code>#key=…</code>.</p>
    <form id="loginForm" method="post" action="/api/auth/session" autocomplete="off">
      <input id="entryKeyInput" name="entry_key" type="password" class="login-field" placeholder="Access key" required autofocus>
      <button type="submit" class="login-btn">Sign in</button>
    </form>
    <p id="loginStatus" class="login-status" role="status" aria-live="polite"></p>
  </main>
  <script type="module" src="/static/shared/login.js"></script>
</body>
</html>
""".encode()


@dataclass(frozen=True)
class AuthConfig:
    entry_key: str
    cookie_token: str
    state_dir: Path | None = None

    def __post_init__(self) -> None:
        if len(self.entry_key) < MIN_TOKEN_LEN or any(c.isspace() for c in self.entry_key):
            raise ValueError(f"entry_key must be at least {MIN_TOKEN_LEN} non-whitespace characters")
        if len(self.cookie_token) < MIN_TOKEN_LEN or any(c.isspace() for c in self.cookie_token):
            raise ValueError(f"cookie_token must be at least {MIN_TOKEN_LEN} non-whitespace characters")


def validate_host_auth_policy(host: str, *, auth_enabled: bool) -> None:
    """Fail closed when binding a non-loopback address without authentication."""
    if not auth_enabled and host not in LOOPBACK_HOSTS:
        raise ValueError(
            f'Refusing to start viewer without --auth on non-loopback host "{host}". '
            "Bind to 127.0.0.1, ::1, or localhost, or enable --auth."
        )


def _validate_secret_text(target: Path, raw: str) -> str:
    if len(raw) < MIN_TOKEN_LEN or any(c.isspace() for c in raw):
        raise ValueError(
            f"Refusing to start viewer: {target.name} must be at least {MIN_TOKEN_LEN} non-whitespace characters."
        )
    return raw


def _write_temp_secret(target: Path, token: str) -> Path:
    encoded = token.encode("utf-8")
    tmp = target.parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        try:
            os.fchmod(fd, 0o600)
        except OSError:
            pass
        view = memoryview(encoded)
        written = 0
        while written < len(encoded):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError(f"Short write creating secret file {tmp}")
            written += n
        os.fsync(fd)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        tmp.unlink(missing_ok=True)
        raise
    os.close(fd)
    return tmp


def _ensure_secret_file(target: Path, nbytes: int) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(5):
        try:
            raw = target.read_text(encoding="utf-8").strip()
            return _validate_secret_text(target, raw)
        except FileNotFoundError:
            pass

        token = secrets.token_urlsafe(nbytes)
        tmp = _write_temp_secret(target, token)
        try:
            os.link(tmp, target)
            return token
        except FileExistsError:
            try:
                raw = target.read_text(encoding="utf-8").strip()
                return _validate_secret_text(target, raw)
            except FileNotFoundError:
                continue
        finally:
            tmp.unlink(missing_ok=True)
    raise OSError(f"Failed to create or read secret file {target} after concurrent retries")


def load_or_create_auth_config(state_dir: Path | None = None) -> AuthConfig:
    """Load existing auth secrets or create them atomically with 0600 permissions."""
    resolved = (state_dir or DEFAULT_AUTH_DIR).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(resolved, 0o700)
    except OSError:
        pass
    entry_key = _ensure_secret_file(resolved / "entry", 24)
    cookie_token = _ensure_secret_file(resolved / "cookie_token", 32)
    return AuthConfig(entry_key=entry_key, cookie_token=cookie_token, state_dir=resolved)


def _safe_equal(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def _parse_cookies(header_value: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if not header_value:
        return out
    for part in header_value.split(";"):
        idx = part.find("=")
        if idx < 0:
            continue
        k = part[:idx].strip()
        v = part[idx + 1 :].strip()
        if k:
            out[k] = v
    return out


def _extract_hostname_from_host_header(raw_host: str) -> str:
    host = raw_host.strip().lower()
    if not host:
        return ""
    if host.startswith("["):
        end = host.find("]")
        return host[1:end] if end > 0 else host.strip("[]")
    if ":" in host:
        return host.split(":", 1)[0]
    return host


def _is_loopback_hostname(hostname: str) -> bool:
    return hostname in LOOPBACK_HOSTS or hostname.endswith(".localhost")


def _header_values(scope: Mapping[str, Any], name: bytes) -> list[bytes]:
    return [v for k, v in (scope.get("headers") or ()) if k.lower() == name]


def _is_secure_request(scope: Mapping[str, Any], trusted_proxies: frozenset[str] = TRUSTED_PROXY_HOSTS) -> bool:
    """Return True for HTTPS, trusted HTTPS proxy, or direct loopback Host access (browser secure context)."""
    if str(scope.get("scheme") or "").lower() == "https":
        return True

    client = scope.get("client")
    client_host = client[0] if isinstance(client, (tuple, list)) and client else None
    trust_forwarded = "*" in trusted_proxies or (
        isinstance(client_host, str) and bool(client_host) and client_host in trusted_proxies
    )
    proto_headers = _header_values(scope, b"x-forwarded-proto")
    if trust_forwarded and proto_headers:
        last_proto = proto_headers[-1].decode("latin-1").rsplit(",", 1)[-1].strip().lower()
        return last_proto == "https"

    host_headers = _header_values(scope, b"host")
    if host_headers:
        hostname = _extract_hostname_from_host_header(host_headers[0].decode("latin-1"))
        if _is_loopback_hostname(hostname):
            return True
    return False


def _build_set_cookie_header(token: str, *, secure: bool) -> bytes:
    if secure:
        return f"{SECURE_COOKIE_NAME}={token}; Path=/; HttpOnly; Secure; SameSite=Lax".encode("ascii")
    return f"{PLAIN_COOKIE_NAME}={token}; Path=/; HttpOnly; SameSite=Lax".encode("ascii")


def _sanitize_redirect_target(raw_next: Any, *, default: str = "/") -> str:
    if not isinstance(raw_next, str):
        return default
    target = raw_next.strip()
    if not target or not target.startswith("/") or target.startswith("//"):
        return default
    if any(ch in target for ch in ("\r", "\n", "\x00")):
        return default
    return target


async def _send_response(
    send: Send,
    status: int,
    headers: list[tuple[bytes, bytes]],
    body: bytes = b"",
) -> None:
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body, "more_body": False})


async def _read_bounded_body(receive: Receive, max_bytes: int) -> bytes | None:
    chunks: list[bytes] = []
    total = 0
    while True:
        message = await receive()
        if message.get("type") != "http.request":
            break
        chunk = message.get("body") or b""
        if chunk:
            total += len(chunk)
            if total > max_bytes:
                return None
            chunks.append(bytes(chunk))
        if not message.get("more_body", False):
            break
    return b"".join(chunks)


def _parse_session_payload(body: bytes, content_type: str) -> tuple[str, str]:
    ctype = content_type.split(";", 1)[0].strip().lower()
    if ctype == "application/x-www-form-urlencoded":
        parsed = parse_qs(body.decode("utf-8", errors="replace"), keep_blank_values=False)
        entry_key = (parsed.get("entry_key") or [""])[0]
        next_target = (parsed.get("next") or ["/"])[0]
        return entry_key, _sanitize_redirect_target(next_target)
    try:
        obj = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return "", "/"
    if not isinstance(obj, dict):
        return "", "/"
    raw_key = obj.get("entry_key")
    entry_key = raw_key if isinstance(raw_key, str) else ""
    return entry_key, _sanitize_redirect_target(obj.get("next"))


class SecurityHeadersMiddleware:
    """Pure ASGI middleware injecting strict defense-in-depth headers on every HTTP response."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                raw_headers: list[tuple[bytes, bytes]] = list(message.get("headers") or ())
                existing = {k.lower() for k, _ in raw_headers}
                for hdr_k, hdr_v in SECURITY_HEADERS:
                    if hdr_k not in existing:
                        raw_headers.append((hdr_k, hdr_v))
                message = {**message, "headers": raw_headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


class ViewerAuthMiddleware:
    """Pure ASGI auth gate (zero buffering on SSE or video Range streams)."""

    def __init__(
        self,
        app: ASGIApp,
        auth: AuthConfig,
        *,
        trusted_proxies: Iterable[str] | None = None,
        legacy_url_auth: bool = False,
    ) -> None:
        self.app = app
        self.auth = auth
        self.trusted_proxies = (
            TRUSTED_PROXY_HOSTS if trusted_proxies is None else frozenset(trusted_proxies)
        )
        self.legacy_url_auth = bool(legacy_url_auth)

    async def _handle_session_login(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        *,
        cookie_header: bytes,
    ) -> None:
        body = await _read_bounded_body(receive, MAX_AUTH_BODY_BYTES)
        if body is None:
            await _send_response(
                send,
                413,
                [(b"content-type", b"application/json"), (b"cache-control", b"no-store")],
                b'{"ok":false,"error":"Payload too large"}',
            )
            return
        ct_vals = _header_values(scope, b"content-type")
        content_type = ct_vals[0].decode("latin-1") if ct_vals else "application/json"
        entry_key, redirect_target = _parse_session_payload(body, content_type)
        if not entry_key or not _safe_equal(entry_key, self.auth.entry_key):
            await _send_response(
                send,
                403,
                [(b"content-type", b"application/json"), (b"cache-control", b"no-store")],
                b'{"ok":false,"error":"Invalid entry key"}',
            )
            return
        if content_type.split(";", 1)[0].strip().lower() == "application/x-www-form-urlencoded":
            await _send_response(
                send,
                303,
                [
                    (b"location", redirect_target.encode("ascii", errors="ignore") or b"/"),
                    (b"cache-control", b"no-store"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"set-cookie", cookie_header),
                ],
            )
            return
        payload = json.dumps({"ok": True, "redirect": redirect_target}).encode("utf-8")
        await _send_response(
            send,
            200,
            [
                (b"content-type", b"application/json"),
                (b"cache-control", b"no-store"),
                (b"referrer-policy", b"no-referrer"),
                (b"set-cookie", cookie_header),
            ],
            payload,
        )

    async def _handle_legacy_open(
        self,
        path: str,
        raw_qs: str,
        send: Send,
        *,
        cookie_header: bytes,
    ) -> bool:
        if not self.legacy_url_auth:
            return False
        if _safe_equal(path, f"/open/{self.auth.entry_key}"):
            await _send_response(
                send,
                303,
                [
                    (b"location", b"/dashboard"),
                    (b"cache-control", b"no-store"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"set-cookie", cookie_header),
                ],
            )
            return True
        if _safe_equal(path, f"/open-trace/{self.auth.entry_key}"):
            location = _build_legacy_trace_redirect(raw_qs)
            await _send_response(
                send,
                303,
                [
                    (b"location", location.encode("ascii")),
                    (b"cache-control", b"no-store"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"set-cookie", cookie_header),
                ],
            )
            return True
        return False

    def _is_cookie_authorized(self, scope: Scope, *, is_secure: bool) -> bool:
        cookie_val = "; ".join(v.decode("latin-1") for v in _header_values(scope, b"cookie"))
        cookies = _parse_cookies(cookie_val)
        matched_secure = _safe_equal(cookies.get(SECURE_COOKIE_NAME, ""), self.auth.cookie_token)
        matched_plain = _safe_equal(cookies.get(PLAIN_COOKIE_NAME, ""), self.auth.cookie_token)
        return matched_secure if is_secure else (matched_secure or matched_plain)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method") or "GET").upper()
        path = str(scope.get("path") or "/")
        raw_qs = (scope.get("query_string") or b"").decode("latin-1")
        is_secure = _is_secure_request(scope, self.trusted_proxies)
        cookie_header = _build_set_cookie_header(self.auth.cookie_token, secure=is_secure)

        if path == "/login" and method in ("GET", "HEAD"):
            await _send_response(
                send,
                200,
                [
                    (b"content-type", b"text/html; charset=utf-8"),
                    (b"cache-control", b"no-store"),
                    (b"referrer-policy", b"no-referrer"),
                ],
                b"" if method == "HEAD" else _LOGIN_PAGE_HTML,
            )
            return

        if path == "/api/auth/session" and method == "POST":
            await self._handle_session_login(scope, receive, send, cookie_header=cookie_header)
            return

        if path in _PUBLIC_LOGIN_ASSET_PATHS and method in ("GET", "HEAD"):
            await self.app(scope, receive, send)
            return

        if await self._handle_legacy_open(path, raw_qs, send, cookie_header=cookie_header):
            return

        if not self._is_cookie_authorized(scope, is_secure=is_secure):
            await _send_response(
                send,
                403,
                [(b"content-type", b"text/plain; charset=utf-8"), (b"cache-control", b"no-store")],
                b"Authentication required. Sign in at /login.",
            )
            return

        await self.app(scope, receive, send)


def _build_legacy_trace_redirect(raw_qs: str) -> str:
    params = parse_qs(raw_qs, keep_blank_values=False)
    episode = (params.get("episode") or [""])[0]
    message = (params.get("message") or [""])[0]
    if episode and _EPISODE_RE.fullmatch(episode):
        query: dict[str, str] = {"tab": "conversation"}
        if message and _MESSAGE_RE.fullmatch(message):
            query["message"] = message
        return f"/trace?{urlencode(query)}#/episode/{quote(episode, safe='')}"
    return "/trace#/overview"


__all__ = [
    "ACCEPTED_COOKIE_NAMES",
    "CONTENT_SECURITY_POLICY",
    "COOKIE_NAME",
    "DEFAULT_AUTH_DIR",
    "LOOPBACK_HOSTS",
    "MIN_TOKEN_LEN",
    "PLAIN_COOKIE_NAME",
    "SECURE_COOKIE_NAME",
    "SECURITY_HEADERS",
    "TRUSTED_PROXY_HOSTS",
    "AuthConfig",
    "SecurityHeadersMiddleware",
    "ViewerAuthMiddleware",
    "_build_set_cookie_header",
    "_ensure_secret_file",
    "_is_secure_request",
    "load_or_create_auth_config",
    "validate_host_auth_policy",
]
