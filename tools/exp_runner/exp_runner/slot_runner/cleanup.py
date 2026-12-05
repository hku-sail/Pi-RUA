"""Owned process-group termination, Docker container cleanup, service discovery, and disk usage helpers."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import signal
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ..utils import pid_alive, process_identity, read_json_optional
from .contracts import CleanupResult

logger = logging.getLogger(__name__)


class CleanupSafetyGuardError(RuntimeError):
    """Raised when cleanup is explicitly asked to signal a protected PGID/PID with raise_on_protected=True."""


@dataclass(frozen=True)
class OwnedServiceRecord:
    """One owned local process or Docker container discovered from ``deployment.json``."""

    kind: Literal["process", "docker_container"]
    pid: int | None = None
    pgid: int | None = None
    identity: str | None = None
    container_name: str | None = None
    role: str = "service"
    deployment_file: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "pid": self.pid,
            "pgid": self.pgid,
            "identity": self.identity,
            "container_name": self.container_name,
            "role": self.role,
            "deployment_file": self.deployment_file,
        }


def protected_pgids() -> frozenset[int]:
    """Return process group IDs that must NEVER receive ``os.killpg`` (coordinator/parent/session/init)."""
    pgids = {0, 1, os.getpgrp(), os.getpid()}
    try:
        sid = os.getsid(0)
        if sid > 0:
            pgids.add(sid)
    except OSError:
        pass
    ppid = os.getppid()
    if ppid > 1:
        pgids.add(ppid)
        try:
            pgids.add(os.getpgid(ppid))
        except OSError:
            pass
    return frozenset(pgids)


_protected_pgids = protected_pgids


def _is_protected_pgid(pgid: int | None) -> bool:
    if pgid is None:
        return False
    target = int(pgid)
    return target <= 1 or target in protected_pgids()


def _is_protected_pid(pid: int | None) -> bool:
    if pid is None:
        return False
    target = int(pid)
    if target <= 1 or target == os.getpid():
        return True
    ppid = os.getppid()
    return ppid > 1 and target == ppid


def _pgid_has_non_zombie_member(pgid: int) -> bool:
    """Return True if ``/proc`` contains any non-zombie process belonging to ``pgid``."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return True
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return True
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            if len(fields) >= 3 and int(fields[2]) == pgid and fields[0] != "Z":
                return True
        except (FileNotFoundError, IndexError, ValueError, OSError):
            continue
    return False


def _pgid_exists(pgid: int | None) -> bool:
    if not pgid or pgid <= 0:
        return False
    target = int(pgid)
    try:
        os.killpg(target, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    # Fast path: only inspect /proc when the PGID leader itself is an unreaped Linux zombie.
    try:
        leader_fields = Path(f"/proc/{target}/stat").read_text().rsplit(")", 1)[1].split()
        if leader_fields and leader_fields[0] == "Z":
            return _pgid_has_non_zombie_member(target)
    except (FileNotFoundError, IndexError, OSError):
        pass
    return True


def send_pgid_signal_safe(
    pgid: int | None,
    sig: int,
    *,
    raise_on_protected: bool = False,
) -> Literal["sent", "already_gone", "refused_protected"]:
    """Send ``sig`` to process group ``pgid`` if and only if ``pgid`` is not protected."""
    if pgid is None:
        return "already_gone"
    target = int(pgid)
    if _is_protected_pgid(target):
        msg = f"Refusing to send signal {sig} to protected process group pgid={target}"
        logger.warning(msg)
        if raise_on_protected:
            raise CleanupSafetyGuardError(msg)
        return "refused_protected"
    try:
        os.killpg(target, sig)
        return "sent"
    except ProcessLookupError:
        return "already_gone"
    except (PermissionError, OSError):
        return "already_gone"


def _send_pgid_signal(pgid: int | None, sig: int) -> bool:
    """Boolean wrapper over ``send_pgid_signal_safe`` returning True iff the signal was sent."""
    return send_pgid_signal_safe(pgid, sig) == "sent"


def _send_pid_signal(pid: int | None, sig: int) -> bool:
    """Send ``sig`` to a single verified non-protected PID (fallback when PGID equals coordinator PGID)."""
    if pid is None:
        return False
    target = int(pid)
    if _is_protected_pid(target):
        logger.warning("Refusing to send signal %s to protected pid=%s", sig, target)
        return False
    try:
        os.kill(target, sig)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def _remove_docker_container(container_name: str, *, timeout_s: float = 15.0) -> tuple[bool, bool]:
    """Ensure an owned Docker container is gone. Returns (confirmed_gone, forced_removed)."""
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return False, False
    try:
        probe = subprocess.run(
            [docker_bin, "inspect", "-f", "{{.State.Running}}", container_name],
            capture_output=True,
            text=True,
            timeout=min(5.0, max(1.0, timeout_s)),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False, False
    if probe.returncode != 0:
        stderr_l = (probe.stderr or "").lower()
        if "no such" in stderr_l or "not found" in stderr_l:
            return True, False
        return False, False
    try:
        rm_res = subprocess.run(
            [docker_bin, "rm", "-f", container_name],
            capture_output=True,
            text=True,
            timeout=max(5.0, timeout_s),
            check=False,
        )
        if rm_res.returncode == 0:
            return True, True
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        reprobe = subprocess.run(
            [docker_bin, "inspect", "-f", "{{.State.Running}}", container_name],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if reprobe.returncode != 0 and (
            "no such" in (reprobe.stderr or "").lower() or "not found" in (reprobe.stderr or "").lower()
        ):
            return True, True
    except (OSError, subprocess.TimeoutExpired):
        pass
    return False, True


async def _terminate_main_process(
    proc: subprocess.Popen | None,
    pgid: int | None,
    *,
    grace_timeout_s: float,
    escalate: bool,
) -> tuple[bool, list[int], list[str]]:
    forced = False
    remaining: list[int] = []
    notes: list[str] = []

    if proc is None and pgid is not None and _is_protected_pgid(pgid):
        notes.append(f"Refused to signal protected process group pgid={int(pgid)}")
        return forced, remaining, notes

    use_pgid = bool(pgid) and not _is_protected_pgid(pgid)

    def _main_live() -> bool:
        return bool((proc is not None and proc.poll() is None) or (use_pgid and _pgid_exists(pgid)))

    def _signal_main(sig: int) -> None:
        if use_pgid:
            _send_pgid_signal(pgid, sig)
        elif proc is not None:
            _send_pid_signal(proc.pid, sig)

    if _main_live():
        if escalate:
            forced = True
            _signal_main(signal.SIGKILL)
        else:
            if proc is None or proc.poll() is None:
                _signal_main(signal.SIGINT)
                sigint_deadline = time.monotonic() + min(grace_timeout_s * 0.5, 10.0)
                while time.monotonic() < sigint_deadline:
                    if not _main_live():
                        break
                    await asyncio.sleep(0.05)

            if _main_live():
                _signal_main(signal.SIGTERM)
                term_deadline = time.monotonic() + max(0.5, grace_timeout_s * 0.5)
                while time.monotonic() < term_deadline:
                    if not _main_live():
                        break
                    await asyncio.sleep(0.05)

            if _main_live():
                forced = True
                _signal_main(signal.SIGKILL)

    if proc is not None or use_pgid:
        reap_deadline = time.monotonic() + 5.0
        while time.monotonic() < reap_deadline:
            if not _main_live():
                break
            forced = True
            _signal_main(signal.SIGKILL)
            await asyncio.sleep(0.05)
        if _main_live():
            if proc is not None:
                remaining.append(proc.pid)
            elif pgid is not None:
                remaining.append(int(pgid))
    return forced, remaining, notes


async def _terminate_service_process(
    service_pid: int | None,
    service_pgid: int | None,
    service_identity: str | None,
    *,
    grace_timeout_s: float,
    escalate: bool,
) -> tuple[bool, list[int]]:
    forced = False
    remaining: list[int] = []
    if not service_pid or not service_identity:
        return forced, remaining

    target_pgid = service_pgid or service_pid
    use_pgid = bool(target_pgid) and not _is_protected_pgid(target_pgid)

    def _svc_live() -> bool:
        return bool(
            pid_alive(service_pid, expected_identity=service_identity)
            or (use_pgid and _pgid_exists(target_pgid))
        )

    def _signal_svc(sig: int) -> None:
        if use_pgid:
            _send_pgid_signal(target_pgid, sig)
        elif pid_alive(service_pid, expected_identity=service_identity):
            # When service_pgid matches a protected PGID (e.g. coordinator's os.getpgrp()),
            # fall back to signaling ONLY the verified specific service_pid.
            _send_pid_signal(service_pid, sig)

    if not _svc_live():
        return forced, remaining

    if escalate:
        forced = True
        _signal_svc(signal.SIGKILL)
    else:
        _signal_svc(signal.SIGTERM)
        svc_deadline = time.monotonic() + min(grace_timeout_s, 10.0)
        while time.monotonic() < svc_deadline:
            if not _svc_live():
                break
            await asyncio.sleep(0.05)
        if _svc_live():
            forced = True
            _signal_svc(signal.SIGKILL)

    verify_deadline = time.monotonic() + 5.0
    while time.monotonic() < verify_deadline:
        if not _svc_live():
            break
        _signal_svc(signal.SIGKILL)
        await asyncio.sleep(0.05)
    if _svc_live():
        remaining.append(service_pid)
    return forced, remaining


def _collect_cleanup_targets(
    *,
    service_pid: int | None,
    service_pgid: int | None,
    service_identity: str | None,
    service_container_name: str | None,
    owned_services: Sequence[Mapping[str, Any] | OwnedServiceRecord] | None,
) -> tuple[list[tuple[int, int | None, str]], list[str]]:
    """Deduplicate scalar and multi-service process/container targets while preserving order."""
    proc_targets: list[tuple[int, int | None, str]] = []
    seen_procs: set[tuple[int, str]] = set()
    containers: list[str] = []
    seen_containers: set[str] = set()

    def _add_proc(pid: int | None, pgid: int | None, ident: str | None) -> None:
        if not pid or not ident:
            return
        key = (int(pid), str(ident))
        if key not in seen_procs:
            seen_procs.add(key)
            proc_targets.append((int(pid), int(pgid) if pgid is not None else None, str(ident)))

    def _add_container(cname: str | None) -> None:
        cleaned = str(cname or "").strip()
        if cleaned and cleaned not in seen_containers:
            seen_containers.add(cleaned)
            containers.append(cleaned)

    _add_proc(service_pid, service_pgid, service_identity)
    _add_container(service_container_name)

    for entry in owned_services or ():
        if isinstance(entry, OwnedServiceRecord):
            kind = entry.kind
            e_pid, e_pgid, e_ident, e_cname = entry.pid, entry.pgid, entry.identity, entry.container_name
        else:
            kind = str(entry.get("kind") or "")
            e_pid = entry.get("pid")
            e_pgid = entry.get("pgid")
            e_ident = entry.get("identity") or entry.get("service_identity")
            e_cname = entry.get("container_name") or entry.get("service_container_name")
        if kind == "process" or (not kind and e_pid is not None):
            _add_proc(
                int(e_pid) if e_pid is not None else None,
                int(e_pgid) if e_pgid is not None else None,
                str(e_ident) if e_ident is not None else None,
            )
        if kind == "docker_container" or (not kind and e_cname):
            _add_container(str(e_cname) if e_cname is not None else None)

    return proc_targets, containers


async def _terminate_owned_process_group(
    *,
    proc: subprocess.Popen | None,
    pgid: int | None,
    service_pid: int | None = None,
    service_pgid: int | None = None,
    service_identity: str | None = None,
    service_container_name: str | None = None,
    owned_services: Sequence[Mapping[str, Any] | OwnedServiceRecord] | None = None,
    grace_timeout_s: float = 15.0,
    escalate: bool = False,
    remove_docker_fn: Callable[..., tuple[bool, bool]] | None = None,
) -> CleanupResult:
    """Stop an owned process group plus all verified owned local services and Docker containers (§5.2)."""
    main_forced, main_rem, main_notes = await _terminate_main_process(
        proc, pgid, grace_timeout_s=grace_timeout_s, escalate=escalate
    )
    forced = main_forced
    remaining = list(main_rem)
    remaining_containers: list[str] = []

    proc_targets, container_targets = _collect_cleanup_targets(
        service_pid=service_pid,
        service_pgid=service_pgid,
        service_identity=service_identity,
        service_container_name=service_container_name,
        owned_services=owned_services,
    )

    notes: list[str] = list(main_notes)

    # Terminate owned child services in reverse discovery order so sidecars/dependent services stop cleanly.
    for svc_pid, svc_pgid, svc_ident in reversed(proc_targets):
        try:
            svc_forced, svc_rem = await _terminate_service_process(
                svc_pid, svc_pgid, svc_ident, grace_timeout_s=grace_timeout_s, escalate=escalate
            )
            if svc_forced:
                forced = True
            remaining.extend(svc_rem)
        except Exception as exc:
            logger.warning("Cleanup failed for owned service pid=%s: %s", svc_pid, exc)
            remaining.append(svc_pid)
            notes.append(f"Cleanup error for pid={svc_pid}: {type(exc).__name__}: {exc}")

    if container_targets:
        remove_fn = remove_docker_fn or _remove_docker_container
        loop = asyncio.get_running_loop()
        for cname in reversed(container_targets):
            try:
                c_gone, c_forced = await loop.run_in_executor(
                    None, lambda target=cname: remove_fn(target, timeout_s=max(5.0, grace_timeout_s))
                )
                if c_forced:
                    forced = True
                if not c_gone:
                    remaining_containers.append(cname)
            except Exception as exc:
                logger.warning("Cleanup failed for owned Docker container %s: %s", cname, exc)
                remaining_containers.append(cname)
                notes.append(f"Cleanup error for container={cname}: {type(exc).__name__}: {exc}")

    confirmed = len(remaining) == 0 and len(remaining_containers) == 0 and len(notes) == 0
    details: list[str] = list(notes)
    if remaining:
        details.append(f"Remaining live owned pids: {remaining}")
    if remaining_containers:
        details.append(f"Remaining live owned Docker containers: {remaining_containers}")
    return CleanupResult(
        confirmed=confirmed,
        forced=forced,
        remaining_pids=tuple(remaining),
        detail=None if confirmed else "; ".join(details),
    )


def _iter_owned_deployment_entries(dep: dict[str, Any]) -> list[dict[str, Any]]:
    """Yield active owned entries from a deployment.json (top-level plus optional nested ``services`` list)."""
    entries: list[dict[str, Any]] = []
    top_owned = dep.get("owned") is True
    if top_owned and not dep.get("closed"):
        entries.append(dep)
    raw_services = dep.get("services")
    if isinstance(raw_services, list):
        for sub in raw_services:
            if not isinstance(sub, dict):
                continue
            sub_owned = sub.get("owned", top_owned) is True
            if sub_owned and not sub.get("closed"):
                entries.append(sub)
    return entries


def discover_owned_services_from_deployments(scratch_dir: Path) -> list[OwnedServiceRecord]:
    """Scan all ``runs/*/deployment.json`` files and return all active owned local PIDs and Docker containers."""
    records: list[OwnedServiceRecord] = []
    seen_procs: set[tuple[int, str]] = set()
    seen_containers: set[str] = set()

    for dep_path in sorted(scratch_dir.glob("runs/*/deployment.json")):
        dep = read_json_optional(dep_path)
        if not dep:
            continue
        try:
            dep_rel = str(dep_path.relative_to(scratch_dir))
        except ValueError:
            dep_rel = str(dep_path)

        for entry in _iter_owned_deployment_entries(dep):
            role = str(entry.get("role") or entry.get("runtime") or "service")
            if entry.get("pid"):
                svc_pid = int(entry["pid"])
                svc_id = process_identity(svc_pid)
                recorded_id = entry.get("process_identity") or entry.get("identity")
                expected_id = str(recorded_id).strip() if recorded_id is not None else ""
                identity_ok = not expected_id or svc_id == expected_id
                if svc_id and identity_ok and (svc_pid, svc_id) not in seen_procs:
                    try:
                        svc_pgid = os.getpgid(svc_pid)
                    except OSError:
                        svc_pgid = svc_pid
                    seen_procs.add((svc_pid, svc_id))
                    records.append(
                        OwnedServiceRecord(
                            kind="process",
                            pid=svc_pid,
                            pgid=svc_pgid,
                            identity=svc_id,
                            role=role,
                            deployment_file=dep_rel,
                        )
                    )

            if entry.get("container_name") and entry.get("backend") in (None, "docker"):
                cname = str(entry["container_name"]).strip()
                if cname and cname not in seen_containers:
                    seen_containers.add(cname)
                    records.append(
                        OwnedServiceRecord(
                            kind="docker_container",
                            container_name=cname,
                            role=role,
                            deployment_file=dep_rel,
                        )
                    )
    return records


def _discover_owned_service_from_deployment(scratch_dir: Path, slot_state: dict[str, Any]) -> bool:
    """Inspect all ``runs/*/deployment.json`` files and latch ALL active owned local PIDs and Docker containers.

    Updates ``slot_state["owned_services"]`` with every newly discovered service/container without
    short-circuiting on the first PID or container, and also populates legacy scalar fields
    (``service_pid``/``service_pgid``/``service_identity``/``service_container_name``) for compatibility.
    Returns True iff at least one new owned service or container was discovered on this call.
    """
    owned_list_raw = slot_state.get("owned_services")
    if isinstance(owned_list_raw, list):
        owned_list: list[dict[str, Any]] = owned_list_raw
    else:
        owned_list = []
        slot_state["owned_services"] = owned_list

    seen_procs: set[tuple[int, str]] = set()
    seen_containers: set[str] = set()
    if slot_state.get("service_pid") is not None and slot_state.get("service_identity"):
        seen_procs.add((int(slot_state["service_pid"]), str(slot_state["service_identity"])))
    if slot_state.get("service_container_name"):
        seen_containers.add(str(slot_state["service_container_name"]).strip())
    for item in owned_list:
        if not isinstance(item, dict):
            continue
        if item.get("kind") == "process" and item.get("pid") is not None and item.get("identity"):
            seen_procs.add((int(item["pid"]), str(item["identity"])))
        if item.get("kind") == "docker_container" and item.get("container_name"):
            seen_containers.add(str(item["container_name"]).strip())

    discovered_any = False
    for rec in discover_owned_services_from_deployments(scratch_dir):
        if rec.kind == "process" and rec.pid is not None and rec.identity is not None:
            key = (rec.pid, rec.identity)
            if key not in seen_procs:
                seen_procs.add(key)
                owned_list.append(rec.to_dict())
                if slot_state.get("service_pid") is None:
                    slot_state["service_pid"] = rec.pid
                    slot_state["service_pgid"] = rec.pgid
                    slot_state["service_identity"] = rec.identity
                discovered_any = True
        elif rec.kind == "docker_container" and rec.container_name is not None:
            if rec.container_name not in seen_containers:
                seen_containers.add(rec.container_name)
                owned_list.append(rec.to_dict())
                if slot_state.get("service_container_name") is None:
                    slot_state["service_container_name"] = rec.container_name
                discovered_any = True

    return discovered_any


def _default_disk_free_bytes(path: Path) -> int:
    path.mkdir(parents=True, exist_ok=True)
    return int(shutil.disk_usage(path).free)


def _directory_size_bytes(path: Path) -> int:
    if not path.is_dir():
        return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += (Path(root) / fn).stat().st_size
            except OSError:
                pass
    return total
