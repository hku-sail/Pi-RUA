"""Shared JSON/JSONL reading, clean env filtering, batch identity, process liveness, token formatting, and secret redaction."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import socket
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

_CLEAN_ENV_DROP_PREFIXES: tuple[str, ...] = ("PI_RUA_", "UNI_ROBOT_AGENT_")
_UNSUPPORTED_ADDR_ERRNOS = frozenset({errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT, errno.EADDRNOTAVAIL})

__all__ = [
    "JsonLines",
    "allocate_free_ports",
    "batch_id",
    "build_no_proxy",
    "clean_env",
    "ensure_free_port",
    "filter_clean_env_vars",
    "format_tokens",
    "pid_alive",
    "process_identity",
    "read_json",
    "read_json_optional",
    "read_json_strict",
    "redact",
]


def _flatten_no_proxy_value(val: Any) -> list[str]:
    if not val:
        return []
    if isinstance(val, str):
        return [val]
    if isinstance(val, Iterable):
        return [str(v) for v in val if v]
    return [str(val)]


def build_no_proxy(
    extra: str | Iterable[str] | Mapping[str, Any] | None = None,
    *,
    base_env: Mapping[str, str] | None = None,
    runtime_cfg: Mapping[str, Any] | None = None,
) -> str:
    """Build a deduplicated NO_PROXY value starting with loopback hosts and merging env/runtime entries."""
    source = os.environ if base_env is None else base_env
    parts: list[str] = ["localhost", "127.0.0.1", "::1"]
    seen = set(parts)
    extra_values: list[str] = []
    if isinstance(extra, Mapping):
        extra_values.extend(_flatten_no_proxy_value(extra.get("no_proxy")))
        extra_values.extend(_flatten_no_proxy_value(extra.get("extra_no_proxy")))
    elif extra is not None:
        extra_values.extend(_flatten_no_proxy_value(extra))
    if isinstance(runtime_cfg, Mapping):
        extra_values.extend(_flatten_no_proxy_value(runtime_cfg.get("no_proxy")))
        extra_values.extend(_flatten_no_proxy_value(runtime_cfg.get("extra_no_proxy")))
    for raw in (source.get("NO_PROXY"), source.get("no_proxy"), *extra_values):
        if not raw:
            continue
        for item in str(raw).split(","):
            tok = item.strip()
            if tok and tok not in seen:
                seen.add(tok)
                parts.append(tok)
    return ",".join(parts)


def filter_clean_env_vars(mapping: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of ``mapping`` excluding PI_RUA_*/UNI_ROBOT_AGENT_* and proxy variables."""
    return {
        k: v
        for k, v in mapping.items()
        if not k.startswith(_CLEAN_ENV_DROP_PREFIXES) and "proxy" not in k.lower()
    }


def clean_env(
    source: Mapping[str, str] | None = None,
    *,
    python_isolation: bool = True,
) -> dict[str, str]:
    """Build a sanitized environment dict stripped of runner/proxy variables and optionally isolated for Python."""
    env = filter_clean_env_vars(os.environ if source is None else source)
    if python_isolation:
        env.update(PYTHONPATH="", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    return env


def read_json_strict(path: str | Path) -> dict[str, Any]:
    """Read and parse a required JSON mapping file, raising on missing or corrupt files."""
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def read_json_optional(path: str | Path) -> dict[str, Any]:
    """Read a JSON mapping file if present and valid; return {} on missing or unreadable files."""
    try:
        value = json.loads(Path(path).read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


# Backwards-compatible alias used by dashboard and read-only viewers
read_json = read_json_optional


class JsonLines:
    """Incremental, restartable reader for append-only JSONL files."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.offset = 0
        self.inode: int | None = None
        self.records: list[dict[str, Any]] = []
        self.errors = 0

    def refresh(self) -> bool:
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return False
        if stat.st_ino != self.inode or stat.st_size < self.offset:
            self.offset = 0
            self.records = []
            self.errors = 0
            self.inode = stat.st_ino
        changed = False
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            while line := stream.readline():
                # The writer may still be appending the last JSON record.
                if not line.endswith(b"\n"):
                    break
                self.offset = stream.tell()
                changed = True
                try:
                    value = json.loads(line)
                    if isinstance(value, dict):
                        self.records.append(value)
                    else:
                        self.errors += 1
                except (ValueError, UnicodeError):
                    self.errors += 1
        return changed


def batch_id(path: str | Path) -> str:
    return hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()[:16]


def _resolve_bind_targets(host: str, port: int = 0) -> list[tuple[int, int, int, tuple[Any, ...]]]:
    """Resolve ``host`` via ``socket.getaddrinfo`` into deduplicated ``(family, socktype, proto, sockaddr)`` tuples."""
    if host == "":
        raw_infos = list(socket.getaddrinfo(None, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE))
    else:
        raw_infos = list(socket.getaddrinfo(host, port, type=socket.SOCK_STREAM))

    # On dual-stack systems a bind to "::" may conflict with IPv4 listeners on 0.0.0.0/127.0.0.1;
    # probe IPv4 wildcard alongside "::" so IPv4-occupied ports are never reported free for "::".
    if host == "::" or (host == "" and any(int(info[0]) == socket.AF_INET6 for info in raw_infos)):
        if not any(int(info[0]) == socket.AF_INET for info in raw_infos):
            try:
                raw_infos.extend(
                    socket.getaddrinfo("0.0.0.0", port, family=socket.AF_INET, type=socket.SOCK_STREAM)
                )
            except OSError:
                pass

    if not raw_infos:
        raise OSError(f"Unable to resolve bind host: {host!r}")
    targets: list[tuple[int, int, int, tuple[Any, ...]]] = []
    seen: set[tuple[int, str]] = set()
    for family, socktype, proto, _canonname, sockaddr in raw_infos:
        key = (int(family), str(sockaddr[0]))
        if key in seen:
            continue
        seen.add(key)
        targets.append((int(family), int(socktype), int(proto), sockaddr))
    return targets


def _sockaddr_with_port(family: int, sockaddr: tuple[Any, ...], port: int) -> tuple[Any, ...]:
    if family == socket.AF_INET6 and len(sockaddr) >= 4:
        return (sockaddr[0], port, sockaddr[2], sockaddr[3])
    if len(sockaddr) >= 2:
        return (sockaddr[0], port)
    raise ValueError(f"Unsupported socket address tuple: {sockaddr!r}")


def _bind_tcp_socket(family: int, socktype: int, proto: int, sockaddr: tuple[Any, ...], port: int) -> socket.socket:
    sock = socket.socket(family, socktype, proto)
    try:
        if family == socket.AF_INET6 and hasattr(socket, "IPV6_V6ONLY"):
            try:
                sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            except OSError:
                pass
        sock.bind(_sockaddr_with_port(family, sockaddr, port))
        return sock
    except BaseException:
        sock.close()
        raise


def _bind_all_targets_on_port(
    targets: list[tuple[int, int, int, tuple[Any, ...]]],
    port: int,
    *,
    allow_skip_unsupported: bool,
) -> list[socket.socket] | None:
    """Bind ``port`` across all ``targets``; return held sockets or ``None`` if busy."""
    bound: list[socket.socket] = []
    try:
        for fam, stype, proto, saddr in targets:
            try:
                bound.append(_bind_tcp_socket(fam, stype, proto, saddr, port))
            except OSError as exc:
                if allow_skip_unsupported and exc.errno in _UNSUPPORTED_ADDR_ERRNOS:
                    continue
                for sock in bound:
                    sock.close()
                return None
    except BaseException:
        for sock in bound:
            sock.close()
        raise
    return bound if bound else None


def _allocate_ephemeral_ports(
    targets: list[tuple[int, int, int, tuple[Any, ...]]],
    count: int,
    *,
    host: str,
    excluded: set[int],
    max_attempts: int | None,
) -> list[int]:
    allow_skip = host in ("localhost", "")
    active_targets = list(targets)
    attempts_limit = max(count * 64, 256) if max_attempts is None else max(1, int(max_attempts))
    held_sockets: list[socket.socket] = []
    ports: list[int] = []
    attempts = 0
    try:
        while len(ports) < count:
            if not active_targets:
                raise OSError(f"No bindable address family available for host: {host!r}")
            if attempts >= attempts_limit:
                raise RuntimeError(
                    f"Unable to allocate {count} free ephemeral port(s) on {host!r} after {attempts_limit} attempts"
                )
            attempts += 1
            pfam, ptype, pproto, paddr = active_targets[0]
            try:
                primary = _bind_tcp_socket(pfam, ptype, pproto, paddr, 0)
            except OSError as exc:
                if allow_skip and len(active_targets) > 1 and exc.errno in _UNSUPPORTED_ADDR_ERRNOS:
                    active_targets.pop(0)
                    continue
                raise
            port = int(primary.getsockname()[1])
            if port in excluded or port in ports:
                primary.close()
                continue
            extra = (
                _bind_all_targets_on_port(active_targets[1:], port, allow_skip_unsupported=allow_skip)
                if len(active_targets) > 1
                else []
            )
            if extra is None and len(active_targets) > 1:
                primary.close()
                continue
            held_sockets.append(primary)
            if extra:
                held_sockets.extend(extra)
            ports.append(port)
        return ports
    finally:
        for sock in held_sockets:
            sock.close()


def allocate_free_ports(
    base_port: int,
    count: int,
    *,
    host: str = "127.0.0.1",
    exclude: set[int] | None = None,
    max_attempts: int | None = None,
) -> list[int]:
    """Probe and reserve ``count`` free TCP ports on IPv4 or IPv6 ``host`` starting from ``base_port``."""
    if count <= 0:
        return []
    excluded = set(exclude or ())
    targets = _resolve_bind_targets(host)

    if base_port <= 0:
        return _allocate_ephemeral_ports(
            targets,
            count,
            host=host,
            excluded=excluded,
            max_attempts=max_attempts,
        )

    allow_skip = host in ("localhost", "")
    ports: list[int] = []
    held_sockets: list[socket.socket] = []
    candidate = base_port
    try:
        while len(ports) < count:
            if candidate > 65500:
                return ports + _allocate_ephemeral_ports(
                    targets,
                    count - len(ports),
                    host=host,
                    excluded=excluded | set(ports),
                    max_attempts=max_attempts,
                )
            if candidate not in excluded:
                cand_socks = _bind_all_targets_on_port(targets, candidate, allow_skip_unsupported=allow_skip)
                if cand_socks is not None:
                    held_sockets.extend(cand_socks)
                    ports.append(candidate)
            candidate += 1
        return ports
    finally:
        for s in held_sockets:
            s.close()


def ensure_free_port(preferred_port: int, *, host: str = "127.0.0.1") -> int:
    """Return `preferred_port` if bindable now; otherwise dynamically scan upward (or OS ephemeral) as fallback."""
    return allocate_free_ports(preferred_port if preferred_port > 0 else 19500, 1, host=host)[0]


def process_identity(pid: int) -> str | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        # Treat unreaped zombie processes as dead so cleanup & recovery never stall on zombies
        if fields[0] == "Z":
            return None
        return fields[19]
    except (FileNotFoundError, IndexError, OSError):
        return None


def pid_alive(pid: int | None, expected_identity: str | None = None) -> bool:
    if not pid:
        return False
    if expected_identity:
        return process_identity(int(pid)) == expected_identity
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    # Check for Linux zombie state even without expected_identity
    try:
        fields = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return False
    except (FileNotFoundError, IndexError, OSError):
        pass
    return True


def format_tokens(val: int | None, *, none_str: str = "0") -> str:
    if val is None:
        return none_str
    if val >= 1_000_000:
        return f"{val / 1_000_000:.2f}M"
    if val >= 1_000:
        return f"{val / 1_000:.1f}K"
    return str(val)


def redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: (
                "[redacted]"
                if re.search(r"api.?key|authorization|bearer.?token|password|secret", k, re.I)
                else redact(v)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, str):
        return re.sub(r'(?i)(?:Bearer\s+[^\s"\x27]+|\bsk-[A-Za-z0-9_-]{8,})', "[redacted]", value)
    return value
