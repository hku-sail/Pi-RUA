"""Unit tests for Wave A2 hardening: PGID protection, multi-service cleanup, IPv6 port allocation, ByteFS advisory locks, and crash-safe directory swaps."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import hashlib
import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from exp_runner.archive import FinishedAttempt, LocalRawArchiver
from exp_runner.fs_lock import (
    AdvisoryLockContentionError,
    AdvisoryLockTimeoutError,
    ByteFsAdvisoryLock,
    LockOptions,
    UnsupportedFilesystemLockError,
    bytefs_lock,
)
from exp_runner.overlay.base_venv import _flock_path, _is_flock_held
from exp_runner.overlay.builder import _atomic_replace_directory
from exp_runner.port_pool import PortLeasePool, default_probe_port_free
from exp_runner.slot_runner.cleanup import (
    _discover_owned_service_from_deployment,
    _is_protected_pgid,
    _send_pgid_signal,
    _terminate_owned_process_group,
)
from exp_runner.utils import allocate_free_ports, process_identity
from exp_runner.worker import run_prepared_worker


def _ipv6_loopback_available() -> bool:
    if not getattr(socket, "has_ipv6", False):
        return False
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
            sock.bind(("::1", 0))
        return True
    except OSError:
        return False


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class CleanupSafetyAndMultiServiceTests(unittest.TestCase):
    """Tests for coordinator PGID protection and multi-service/container discovery & cleanup."""

    def test_send_pgid_signal_refuses_protected_pgids(self) -> None:
        protected = [
            None,
            0,
            1,
            -7,
            os.getpgrp(),
            os.getpid(),
            os.getppid(),
        ]
        try:
            parent_pgid = os.getpgid(os.getppid())
            if parent_pgid > 0:
                protected.append(parent_pgid)
        except OSError:
            pass

        with patch("os.killpg", side_effect=AssertionError("os.killpg must not be called on protected PGID")) as mock_killpg:
            for pgid in protected:
                self.assertFalse(_send_pgid_signal(pgid, signal.SIGTERM), f"Expected refusal for pgid={pgid!r}")
                if pgid is not None:
                    self.assertTrue(_is_protected_pgid(pgid), f"Expected _is_protected_pgid({pgid!r}) to be True")
            mock_killpg.assert_not_called()

    def test_send_pgid_signal_allows_distinct_child_pgid(self) -> None:
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            start_new_session=True,
        )
        try:
            child_pgid = os.getpgid(proc.pid)
            self.assertFalse(_is_protected_pgid(child_pgid))
            self.assertTrue(_send_pgid_signal(child_pgid, signal.SIGTERM))
            proc.wait(timeout=5)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    def test_terminate_service_process_falls_back_to_pid_when_sharing_coordinator_pgid(self) -> None:
        # Spawn WITHOUT start_new_session so child shares os.getpgrp() with the coordinator.
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            self.assertEqual(os.getpgid(child.pid), os.getpgrp())
            ident = process_identity(child.pid)
            self.assertIsNotNone(ident)

            with patch("os.killpg", side_effect=AssertionError("os.killpg must NEVER be called on coordinator PGID")) as mock_killpg:
                res = asyncio.run(
                    _terminate_owned_process_group(
                        proc=None,
                        pgid=None,
                        service_pid=child.pid,
                        service_pgid=os.getpgrp(),
                        service_identity=ident,
                        grace_timeout_s=2.0,
                    )
                )
            mock_killpg.assert_not_called()
            child.wait(timeout=5)
            self.assertTrue(res.confirmed, f"Unexpected cleanup failure: {res}")
            self.assertIsNotNone(child.poll())
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)

    def test_terminate_main_process_refuses_protected_pgid_when_proc_is_none(self) -> None:
        with patch("os.killpg", side_effect=AssertionError("os.killpg must not be called")) as mock_killpg:
            res = asyncio.run(_terminate_owned_process_group(proc=None, pgid=os.getpgrp()))
        mock_killpg.assert_not_called()
        self.assertFalse(res.confirmed)
        self.assertIsNotNone(res.detail)
        self.assertIn("protected process group", res.detail or "")

    def test_discover_and_cleanup_all_owned_services_and_containers(self) -> None:
        p1 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
        p2 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
        try:
            with tempfile.TemporaryDirectory() as td:
                scratch = Path(td)
                s1 = scratch / "runs" / "sess_01"
                s2 = scratch / "runs" / "sess_02"
                s3 = scratch / "runs" / "sess_03"
                s1.mkdir(parents=True)
                s2.mkdir(parents=True)

                (s1 / "deployment.json").write_text(
                    json.dumps(
                        {
                            "owned": True,
                            "closed": False,
                            "pid": p1.pid,
                            "backend": "docker",
                            "container_name": "ctr-alpha",
                            "role": "sim_primary",
                            "services": [
                                {"pid": p2.pid, "role": "sidecar"},
                                {"backend": "docker", "container_name": "ctr-beta", "role": "renderer"},
                                {"backend": "docker", "container_name": "ctr-closed", "closed": True},
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                (s2 / "deployment.json").write_text(
                    json.dumps(
                        {
                            "owned": True,
                            "closed": False,
                            "backend": "docker",
                            "container_name": "ctr-gamma",
                            "role": "aux_sim",
                        }
                    ),
                    encoding="utf-8",
                )

                slot_state: dict[str, Any] = {}
                self.assertTrue(_discover_owned_service_from_deployment(scratch, slot_state))
                # Repeat discovery with no new files is a no-op
                self.assertFalse(_discover_owned_service_from_deployment(scratch, slot_state))

                owned = slot_state["owned_services"]
                proc_pids = {rec["pid"] for rec in owned if rec["kind"] == "process"}
                containers = {rec["container_name"] for rec in owned if rec["kind"] == "docker_container"}
                self.assertEqual(proc_pids, {p1.pid, p2.pid})
                self.assertEqual(containers, {"ctr-alpha", "ctr-beta", "ctr-gamma"})
                self.assertNotIn("ctr-closed", containers)

                # Incremental discovery picks up late-starting services without dropping earlier ones
                s3.mkdir(parents=True)
                (s3 / "deployment.json").write_text(
                    json.dumps({"owned": True, "backend": "docker", "container_name": "ctr-delta"}),
                    encoding="utf-8",
                )
                self.assertTrue(_discover_owned_service_from_deployment(scratch, slot_state))
                containers_after = {rec["container_name"] for rec in slot_state["owned_services"] if rec["kind"] == "docker_container"}
                self.assertEqual(containers_after, {"ctr-alpha", "ctr-beta", "ctr-gamma", "ctr-delta"})

                removed_containers: list[str] = []

                def _fake_remove_docker(name: str, *, timeout_s: float = 15.0) -> tuple[bool, bool]:
                    removed_containers.append(name)
                    return True, True

                res = asyncio.run(
                    _terminate_owned_process_group(
                        proc=None,
                        pgid=None,
                        service_pid=slot_state.get("service_pid"),
                        service_pgid=slot_state.get("service_pgid"),
                        service_identity=slot_state.get("service_identity"),
                        service_container_name=slot_state.get("service_container_name"),
                        owned_services=slot_state["owned_services"],
                        grace_timeout_s=2.0,
                        remove_docker_fn=_fake_remove_docker,
                    )
                )

                p1.wait(timeout=5)
                p2.wait(timeout=5)
                self.assertTrue(res.confirmed, f"Cleanup failed: {res}")
                self.assertEqual(set(removed_containers), {"ctr-alpha", "ctr-beta", "ctr-gamma", "ctr-delta"})
                # Each container cleaned up exactly once (deduplicated between scalar and owned_services)
                self.assertEqual(len(removed_containers), 4)
        finally:
            for p in (p1, p2):
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=5)


class Ipv6PortAllocationTests(unittest.TestCase):
    """Tests for IPv4 and IPv6 support in allocate_free_ports and PortLeasePool."""

    def test_allocate_free_ports_ipv4_ephemeral(self) -> None:
        ports = allocate_free_ports(0, 3, host="127.0.0.1")
        self.assertEqual(len(ports), 3)
        self.assertEqual(len(set(ports)), 3)
        self.assertTrue(all(1024 <= p <= 65535 for p in ports))

    @unittest.skipUnless(_ipv6_loopback_available(), "IPv6 loopback (::1) unavailable on host")
    def test_allocate_free_ports_ipv6_ephemeral_and_scanning(self) -> None:
        ephemeral = allocate_free_ports(0, 3, host="::1")
        self.assertEqual(len(ephemeral), 3)
        self.assertEqual(len(set(ephemeral)), 3)
        for port in ephemeral:
            with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
                s.bind(("::1", port))

        # Bind an IPv6 listener on ::1 and ensure allocate_free_ports skips the occupied port
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as listener:
            if hasattr(socket, "IPV6_V6ONLY"):
                listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            listener.bind(("::1", 0))
            listener.listen(1)
            occupied = int(listener.getsockname()[1])

            allocated = allocate_free_ports(occupied, 2, host="::1", exclude={occupied + 1})
            self.assertEqual(len(allocated), 2)
            self.assertNotIn(occupied, allocated)
            self.assertNotIn(occupied + 1, allocated)
            self.assertEqual(len(set(allocated)), 2)

    @unittest.skipUnless(_ipv6_loopback_available(), "IPv6 loopback (::1) unavailable on host")
    def test_port_pool_probe_and_ephemeral_ipv6(self) -> None:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as listener:
            if hasattr(socket, "IPV6_V6ONLY"):
                listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            listener.bind(("::1", 0))
            listener.listen(1)
            occupied = int(listener.getsockname()[1])
            self.assertFalse(default_probe_port_free(occupied, "::1"))

        self.assertTrue(default_probe_port_free(occupied, "::1"))

        pool = PortLeasePool(base_port=max(1024, min(65000, occupied)), scan_span=64, host="::1")
        lease = pool.acquire_ephemeral(slot_id="slot_0", attempt_id="attempt_0001")
        self.assertEqual(lease.host, "::1")
        self.assertGreater(lease.port, 0)
        pool.release(lease.port, tainted=False)


class ByteFsAdvisoryLockTests(unittest.TestCase):
    """Tests for ByteFS-safe non-blocking flock polling, fail-closed is_held, and no-/tmp-fallback invariant."""

    def test_exclusive_lock_uses_lock_nb_and_rejects_contender(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "sub" / "resource.lock"
            seen_ops: list[int] = []
            real_flock = fcntl.flock

            def _spy_flock(fd: int, op: int) -> None:
                seen_ops.append(op)
                real_flock(fd, op)

            self.assertFalse(ByteFsAdvisoryLock.is_held(lock_path))

            with patch("fcntl.flock", side_effect=_spy_flock), bytefs_lock(lock_path, mode="exclusive", timeout_s=1.0):
                self.assertTrue(any((op & fcntl.LOCK_EX) and (op & fcntl.LOCK_NB) for op in seen_ops))
                self.assertFalse(any(op in (fcntl.LOCK_EX, fcntl.LOCK_SH) for op in seen_ops))
                self.assertTrue(ByteFsAdvisoryLock.is_held(lock_path, probe_mode="shared"))
                self.assertTrue(_is_flock_held(lock_path))

                contender = ByteFsAdvisoryLock(lock_path, options=LockOptions(mode="exclusive", timeout_s=0.0))
                self.assertFalse(contender.try_acquire())
                with self.assertRaises(AdvisoryLockContentionError) as ctx:
                    contender.acquire()
                self.assertIsInstance(ctx.exception, BlockingIOError)

                timed = ByteFsAdvisoryLock(
                    lock_path,
                    options=LockOptions(mode="exclusive", timeout_s=0.04, poll_initial_s=0.005, poll_max_s=0.01),
                )
                with self.assertRaises(AdvisoryLockTimeoutError) as tctx:
                    timed.acquire()
                self.assertIsInstance(tctx.exception, TimeoutError)

            self.assertFalse(ByteFsAdvisoryLock.is_held(lock_path, probe_mode="shared"))
            self.assertFalse(_is_flock_held(lock_path))

    def test_shared_locks_coexist_and_block_exclusive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "shared.lock"
            with bytefs_lock(lock_path, mode="shared", timeout_s=1.0), bytefs_lock(lock_path, mode="shared", timeout_s=1.0):
                self.assertFalse(ByteFsAdvisoryLock.is_held(lock_path, probe_mode="shared"))
                self.assertTrue(ByteFsAdvisoryLock.is_held(lock_path, probe_mode="exclusive"))
                excl = ByteFsAdvisoryLock(lock_path, mode="exclusive", timeout_s=0.0)
                self.assertFalse(excl.try_acquire())
            self.assertFalse(ByteFsAdvisoryLock.is_held(lock_path, probe_mode="exclusive"))

    def test_polling_acquires_after_holder_releases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "contended.lock"
            holder_ready = threading.Event()
            holder_done = threading.Event()

            def _hold() -> None:
                with bytefs_lock(lock_path, mode="exclusive", timeout_s=1.0):
                    holder_ready.set()
                    time.sleep(0.06)
                holder_done.set()

            t = threading.Thread(target=_hold, daemon=True)
            t.start()
            self.assertTrue(holder_ready.wait(timeout=2.0))
            with bytefs_lock(lock_path, mode="exclusive", timeout_s=2.0):
                self.assertTrue(holder_done.is_set())
            t.join(timeout=2.0)

    def test_enosys_raises_unsupported_without_tmp_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "bytefs.lock"
            tmp_fallback_dir = Path(tempfile.gettempdir()) / "robot-gpt-overlay-locks"
            before = set(tmp_fallback_dir.iterdir()) if tmp_fallback_dir.is_dir() else set()

            with patch("fcntl.flock", side_effect=OSError(errno.ENOSYS, "Function not implemented")):
                with self.assertRaises(UnsupportedFilesystemLockError):
                    ByteFsAdvisoryLock(lock_path, timeout_s=0.1).acquire()

                with self.assertRaises(UnsupportedFilesystemLockError):
                    with _flock_path(lock_path, exclusive=True):
                        pass

            after = set(tmp_fallback_dir.iterdir()) if tmp_fallback_dir.is_dir() else set()
            self.assertEqual(before, after, "Locking must never silently create fallback locks in /tmp")

    def test_is_held_fails_closed_on_enosys_and_io_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "probe.lock"
            lock_path.write_text("", encoding="utf-8")

            with patch("fcntl.flock", side_effect=OSError(errno.ENOSYS, "ENOSYS")):
                self.assertTrue(ByteFsAdvisoryLock.is_held(lock_path))
                self.assertTrue(_is_flock_held(lock_path))
                with self.assertRaises(UnsupportedFilesystemLockError):
                    ByteFsAdvisoryLock.is_held(lock_path, raise_on_unsupported=True)

            with patch("os.open", side_effect=OSError(errno.EIO, "transient I/O error")):
                self.assertTrue(ByteFsAdvisoryLock.is_held(lock_path))

    def test_worker_lock_contends_via_bytefs_advisory_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "worker_00"
            wdir.mkdir(parents=True)
            manifest = {
                "runtime": {"gpu": 0, "port": 19000, "scratch_dir": str(wdir / "scratch"), "planner_python": sys.executable},
                "benchmark": {"name": "dummy", "backend": "native"},
                "protocol": {"name": "dummy"},
                "model": {"model": "dummy"},
                "baseline": {},
                "units": [],
                "jobs": [],
            }
            (wdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            with (
                patch("exp_runner.worker.resolve_model_credentials", return_value=("http://127.0.0.1:9999/v1", "test-key")),
                bytefs_lock(wdir / ".lock", mode="exclusive", timeout_s=1.0),
                self.assertRaises(AdvisoryLockContentionError) as ctx,
            ):
                run_prepared_worker(wdir, root=Path(td))
            self.assertIsInstance(ctx.exception, BlockingIOError)


class SafeArchiveAndOverlaySwapTests(unittest.TestCase):
    """Tests for crash-safe replacement ordering in archive.py and overlay/builder.py."""

    def _prepare_corrupt_archive_case(self, root: Path) -> tuple[FinishedAttempt, Path, bytes]:
        attempt_dir = root / "attempt_0001"
        final_dir = attempt_dir / "artifacts"
        (final_dir / "runs" / "sess_01").mkdir(parents=True)
        (final_dir / "runs" / "sess_01" / "result.json").write_text('{"corrupt": true}', encoding="utf-8")
        (final_dir / "sentinel.txt").write_text("old-data", encoding="utf-8")

        scratch_dir = root / "scratch"
        (scratch_dir / "runs" / "sess_01").mkdir(parents=True)
        valid_bytes = json.dumps({"accepted": True, "task_success": True}).encode("utf-8")
        (scratch_dir / "runs" / "sess_01" / "result.json").write_bytes(valid_bytes)

        attempt = FinishedAttempt(
            run_id="run_test",
            job_id="job_01",
            attempt_id="attempt_0001",
            slot_id="slot_0",
            attempt_dir=attempt_dir,
            scratch_dir=scratch_dir,
            expected_result_sha256=_sha256_bytes(valid_bytes),
        )
        return attempt, final_dir, valid_bytes

    def test_archive_corrupt_replacement_moves_staged_into_place_before_deleting_backup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            attempt, final_dir, valid_bytes = self._prepare_corrupt_archive_case(Path(td))
            events: list[tuple[str, str, str]] = []
            real_replace = os.replace
            real_rmtree = shutil.rmtree

            def _track_replace(src: Any, dst: Any) -> None:
                events.append(("replace", Path(src).name, Path(dst).name))
                real_replace(src, dst)

            def _track_rmtree(path: Any, *args: Any, **kwargs: Any) -> None:
                events.append(("rmtree", Path(path).name, ""))
                real_rmtree(path, *args, **kwargs)

            archiver = LocalRawArchiver(max_workers=1)
            try:
                with patch("os.replace", side_effect=_track_replace), patch("shutil.rmtree", side_effect=_track_rmtree):
                    receipt = archiver._archive_raw_sync(attempt)
            finally:
                archiver.close()

            self.assertEqual(receipt.state, "committed")
            self.assertEqual(receipt.result_sha256, _sha256_bytes(valid_bytes))
            self.assertEqual((final_dir / "runs" / "sess_01" / "result.json").read_bytes(), valid_bytes)
            self.assertFalse((final_dir / "sentinel.txt").exists())

            idx_quarantine = next(
                i for i, e in enumerate(events) if e[0] == "replace" and e[1] == "artifacts" and e[2].startswith("artifacts.corrupt.")
            )
            idx_publish = next(
                i for i, e in enumerate(events) if e[0] == "replace" and e[1].startswith("artifacts.partial.") and e[2] == "artifacts"
            )
            idx_delete_backup = next(
                i for i, e in enumerate(events) if e[0] == "rmtree" and e[1].startswith("artifacts.corrupt.")
            )
            self.assertLess(idx_quarantine, idx_publish)
            self.assertLess(idx_publish, idx_delete_backup)

            leftovers = [p.name for p in attempt.attempt_dir.iterdir() if p.name != "artifacts"]
            self.assertEqual(leftovers, [])

    def test_archive_corrupt_replacement_preserves_existing_dir_if_copy_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            attempt, final_dir, _ = self._prepare_corrupt_archive_case(Path(td))
            archiver = LocalRawArchiver(max_workers=1)
            try:
                with patch("exp_runner.archive._safe_copy_tree", side_effect=OSError("simulated disk full")):
                    receipt = archiver._archive_raw_sync(attempt)
            finally:
                archiver.close()

            self.assertEqual(receipt.state, "failed")
            self.assertTrue((final_dir / "sentinel.txt").is_file())
            self.assertEqual((final_dir / "sentinel.txt").read_text(encoding="utf-8"), "old-data")

    def test_archive_corrupt_replacement_rolls_back_on_swap_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            attempt, final_dir, _ = self._prepare_corrupt_archive_case(Path(td))
            real_replace = os.replace

            def _fail_publish(src: Any, dst: Any) -> None:
                if Path(src).name.startswith("artifacts.partial.") and Path(dst).name == "artifacts":
                    raise OSError("simulated swap failure")
                real_replace(src, dst)

            archiver = LocalRawArchiver(max_workers=1)
            try:
                with patch("os.replace", side_effect=_fail_publish):
                    receipt = archiver._archive_raw_sync(attempt)
            finally:
                archiver.close()

            self.assertEqual(receipt.state, "failed")
            self.assertTrue((final_dir / "sentinel.txt").is_file())
            self.assertEqual((final_dir / "sentinel.txt").read_text(encoding="utf-8"), "old-data")
            leftovers = [p.name for p in attempt.attempt_dir.iterdir() if p.name != "artifacts"]
            self.assertEqual(leftovers, [])

    def test_atomic_replace_directory_handles_non_empty_readonly_leftover(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            target = base / "planner"
            sub = target / "lib" / "pkg"
            sub.mkdir(parents=True)
            old_file = sub / "old.py"
            old_file.write_text("old = 1\n", encoding="utf-8")
            os.chmod(old_file, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            os.chmod(sub, stat.S_IRUSR | stat.S_IXUSR)

            src = base / ".planner.stage.tmp"
            src.mkdir()
            (src / "new.py").write_text("new = 2\n", encoding="utf-8")

            _atomic_replace_directory(src, target)

            self.assertFalse(src.exists())
            self.assertTrue((target / "new.py").is_file())
            self.assertFalse((target / "lib").exists())
            self.assertEqual([p.name for p in base.iterdir()], ["planner"])

    def test_atomic_replace_directory_rolls_back_on_swap_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            target = base / "planner"
            target.mkdir()
            (target / "keep.txt").write_text("original", encoding="utf-8")

            src = base / ".planner.stage.tmp"
            src.mkdir()
            (src / "new.txt").write_text("staged", encoding="utf-8")

            real_replace = os.replace

            def _fail_second(s: Any, d: Any) -> None:
                if Path(s) == src and Path(d) == target:
                    raise OSError("swap interrupted")
                real_replace(s, d)

            with patch("os.replace", side_effect=_fail_second), self.assertRaises(OSError):
                _atomic_replace_directory(src, target)

            self.assertTrue((target / "keep.txt").is_file())
            self.assertEqual((target / "keep.txt").read_text(encoding="utf-8"), "original")
            self.assertFalse(any(p.name.startswith(".planner.old.") for p in base.iterdir()))


class WaveE3ReviewR3RegressionTests(unittest.TestCase):
    """Regression tests covering Review R3 fixes across exp_runner."""

    def test_build_no_proxy_merges_and_omits_corporate_domains(self) -> None:
        from exp_runner.utils import build_no_proxy

        merged = build_no_proxy(
            ("127.0.0.1", "extra.local"),
            base_env={"NO_PROXY": "internal.example, localhost", "no_proxy": "10.0.0.1"},
        )
        tokens = merged.split(",")
        self.assertEqual(tokens, ["localhost", "127.0.0.1", "::1", "internal.example", "10.0.0.1", "extra.local"])
        self.assertNotIn("byted.org", merged)
        self.assertNotIn("bytedance.net", merged)

    def test_passive_and_dual_stack_port_probing_and_bounded_ephemeral_retries(self) -> None:
        from exp_runner.port_pool import PortPoolExhaustedError
        from exp_runner.utils import _resolve_bind_targets

        # Empty host uses AI_PASSIVE (wildcard bind)
        passive_targets = _resolve_bind_targets("", 0)
        self.assertGreaterEqual(len(passive_targets), 1)
        ports_passive = allocate_free_ports(0, 2, host="")
        self.assertEqual(len(ports_passive), 2)
        self.assertEqual(len(set(ports_passive)), 2)

        # Dual-stack "::" probes BOTH IPv4 and IPv6 targets when IPv6 is available
        if _ipv6_loopback_available():
            ds_targets = _resolve_bind_targets("::", 0)
            families = {fam for fam, *_ in ds_targets}
            self.assertIn(socket.AF_INET6, families)
            self.assertIn(socket.AF_INET, families)

            # Occupy an IPv4-only port on 127.0.0.1 -> default_probe_port_free(port, "::") must return False
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as v4_srv:
                v4_srv.bind(("127.0.0.1", 0))
                v4_srv.listen(1)
                v4_port = int(v4_srv.getsockname()[1])
                self.assertFalse(default_probe_port_free(v4_port, "::"))

            # Ephemeral PortLeasePool with host="" / "::" / "localhost" succeeds
            for h in ("", "localhost", "::"):
                pool = PortLeasePool(base_port=19500, scan_span=16, host=h)
                lease = pool.acquire_ephemeral(slot_id="slot_0", attempt_id="attempt_0001")
                self.assertGreater(lease.port, 0)
                pool.release(lease.port)

        # Bounded retries in allocate_free_ports(base_port=0) when exclude rejects everything
        with self.assertRaises(RuntimeError):
            allocate_free_ports(0, 1, host="127.0.0.1", exclude=set(range(1, 65536)), max_attempts=5)

        # Unresolvable host in PortLeasePool raises PortPoolExhaustedError cleanly
        bad_pool = PortLeasePool(base_port=19500, scan_span=4, host="nonexistent.invalid.host.example")
        with patch("socket.getaddrinfo", side_effect=socket.gaierror("name not known")):
            with self.assertRaises(PortPoolExhaustedError):
                bad_pool.acquire_ephemeral(slot_id="slot_0", attempt_id="attempt_0001")

    def test_cleanup_protects_sid_handles_pgid_only_and_isolates_target_errors(self) -> None:
        from exp_runner.slot_runner.cleanup import (
            _protected_pgids,
            _terminate_main_process,
        )

        # Session ID is protected against process-group signals
        try:
            current_sid = os.getsid(0)
        except OSError:
            current_sid = None
        if current_sid is not None and current_sid > 0:
            self.assertIn(current_sid, _protected_pgids())

        # _terminate_main_process signals pgid even when proc is None
        signaled: list[tuple[int, int]] = []
        with (
            patch("exp_runner.slot_runner.cleanup._is_protected_pgid", return_value=False),
            patch("exp_runner.slot_runner.cleanup._pgid_exists", side_effect=lambda _pg: len(signaled) == 0),
            patch(
                "exp_runner.slot_runner.cleanup._send_pgid_signal",
                side_effect=lambda pg, sig: signaled.append((int(pg), int(sig))) or True,
            ),
        ):
            _forced, rem, _notes = asyncio.run(
                _terminate_main_process(None, 424242, grace_timeout_s=0.02, escalate=False)
            )
        self.assertEqual(rem, [])
        self.assertTrue(any(pg == 424242 and sig == int(signal.SIGINT) for pg, sig in signaled))

        # Per-target error isolation: failing on one proc/container must NOT abort remaining teardown
        seen_procs: list[int] = []
        seen_containers: list[str] = []

        async def _flaky_proc(pid: int, pgid: int | None, identity: Any, **kwargs: Any) -> tuple[bool, list[int]]:
            seen_procs.append(pid)
            if pid == 202:
                raise RuntimeError("simulated kill failure")
            return False, []

        def _flaky_ctr(name: str, **kwargs: Any) -> tuple[bool, bool]:
            seen_containers.append(name)
            if name == "ctr-2":
                raise RuntimeError("simulated docker failure")
            return True, True

        with patch("exp_runner.slot_runner.cleanup._terminate_service_process", side_effect=_flaky_proc):
            res = asyncio.run(
                _terminate_owned_process_group(
                    proc=None,
                    pgid=None,
                    owned_services=[
                        {"pid": 101, "pgid": 101, "identity": "id-101", "container_name": "ctr-1"},
                        {"pid": 202, "pgid": 202, "identity": "id-202", "container_name": "ctr-2"},
                    ],
                    grace_timeout_s=0.05,
                    remove_docker_fn=_flaky_ctr,
                )
            )
        self.assertEqual(set(seen_procs), {101, 202})
        self.assertEqual(set(seen_containers), {"ctr-1", "ctr-2"})
        self.assertFalse(res.confirmed)
        self.assertIn(202, res.remaining_pids)
        self.assertIn("ctr-2", res.detail or "")

    def test_recovery_records_dead_status_pids_preventing_deployment_pid_reuse_false_positive(self) -> None:
        from exp_runner.run_store.ownership import HostIdentity
        from exp_runner.run_store.recovery import _check_attempt_orphans

        with tempfile.TemporaryDirectory() as td:
            scratch_dir = Path(td) / "scratch"
            dep_dir = scratch_dir / "runs" / "sess_1"
            dep_dir.mkdir(parents=True)
            # Reuse current process PID in BOTH status.json (with stale wrong identity!) and deployment.json (without identity)
            reused_pid = os.getpid()
            (dep_dir / "deployment.json").write_text(
                json.dumps({"owned": True, "closed": False, "pid": reused_pid}),
                encoding="utf-8",
            )
            status_payload = {
                "service_pid": reused_pid,
                "service_identity": "999999999999_stale_wrong_start_ticks",
                "owned_services": [],
                "scratch": str(scratch_dir),
            }
            host = HostIdentity.current()
            orphans = _check_attempt_orphans("job_1", "attempt_0001", status_payload, host)
            self.assertEqual(
                orphans,
                [],
                "PID already proven dead/mismatched via status.json identity must NOT be re-probed without identity from deployment.json",
            )

    def test_is_held_exclusive_opens_rdwr_and_falls_back_on_eacces(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "probe_rw.lock"
            lock_path.write_text("", encoding="utf-8")

            seen_flags: list[int] = []
            real_open = os.open

            def _spy_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
                seen_flags.append(flags)
                return real_open(path, flags, *args, **kwargs)

            with patch("os.open", side_effect=_spy_open):
                self.assertFalse(ByteFsAdvisoryLock.is_held(lock_path, probe_mode="exclusive"))
            self.assertEqual(seen_flags[0] & os.O_RDWR, os.O_RDWR)

            # Fallback to O_RDONLY on EACCES
            fallback_flags: list[int] = []

            def _eacces_then_rdonly(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
                fallback_flags.append(flags)
                if flags & os.O_RDWR:
                    raise OSError(errno.EACCES, "Permission denied")
                return real_open(path, flags, *args, **kwargs)

            with patch("os.open", side_effect=_eacces_then_rdonly):
                self.assertFalse(ByteFsAdvisoryLock.is_held(lock_path, probe_mode="exclusive"))
            self.assertEqual(len(fallback_flags), 2)
            self.assertEqual(fallback_flags[1] & 3, os.O_RDONLY)

    def test_rollback_catches_base_exception_logs_error_and_handles_file_quarantine(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # 1. File/symlink at target gets unlinked cleanly instead of crashing rmtree
            target_file = base / "planner"
            target_file.write_text("stale-file", encoding="utf-8")
            src = base / ".planner.stage.tmp"
            src.mkdir()
            (src / "ok.txt").write_text("fresh", encoding="utf-8")
            _atomic_replace_directory(src, target_file)
            self.assertTrue((target_file / "ok.txt").is_file())

            # 2. KeyboardInterrupt during swap rolls back cleanly AND logs rollback failure if rollback fails
            src2 = base / ".planner.stage2.tmp"
            src2.mkdir()
            (src2 / "new.txt").write_text("v2", encoding="utf-8")
            real_replace = os.replace

            def _interrupt_publish(s: Any, d: Any) -> None:
                if Path(s) == src2 and Path(d) == target_file:
                    raise KeyboardInterrupt("simulated SIGINT")
                real_replace(s, d)

            with patch("os.replace", side_effect=_interrupt_publish), self.assertRaises(KeyboardInterrupt):
                _atomic_replace_directory(src2, target_file)
            self.assertTrue((target_file / "ok.txt").is_file())

            # 3. Rollback OSError is logged via logger.error (not silently swallowed)
            src3 = base / ".planner.stage3.tmp"
            src3.mkdir()
            (src3 / "v3.txt").write_text("v3", encoding="utf-8")

            def _fail_publish_and_rollback(s: Any, d: Any) -> None:
                if Path(s) == src3 and Path(d) == target_file:
                    raise OSError("publish failed")
                if Path(s).name.startswith(".planner.old.") and Path(d) == target_file:
                    raise OSError("rollback also failed")
                real_replace(s, d)

            with (
                patch("os.replace", side_effect=_fail_publish_and_rollback),
                self.assertLogs("exp_runner.overlay.builder", level="ERROR") as cm,
                self.assertRaises(OSError),
            ):
                _atomic_replace_directory(src3, target_file)
            self.assertTrue(any("during rollback" in line for line in cm.output))

    def test_batch_open_run_reader_registers_embodied_telemetry_and_exports_pi_rua_env(self) -> None:
        from exp_runner.batch import _open_run_reader

        from pi_rua.embodied.presentation import ManipulationTelemetryExtractor
        from pi_rua.runtime.artifacts.contracts import (
            NullTelemetryExtractor,
            get_default_telemetry_extractor,
            register_telemetry_extractor,
        )

        prev = get_default_telemetry_extractor()
        try:
            register_telemetry_extractor(NullTelemetryExtractor(), default=True)
            with tempfile.TemporaryDirectory() as td:
                reader = _open_run_reader(Path(td))
                self.assertIsNotNone(reader)
                self.assertIsInstance(get_default_telemetry_extractor(), ManipulationTelemetryExtractor)
        finally:
            register_telemetry_extractor(prev, default=True)

        # Verify PI_RUA_* env vars are referenced alongside ROBOT_EXP_* in worker/executor and build_no_proxy in runner
        exp_runner_pkg = Path(__file__).resolve().parents[2] / "tools" / "exp_runner" / "exp_runner"
        for rel, expected_vars in (
            ("worker.py", ("PI_RUA_RUN_ID", "PI_RUA_JOB_ID", "PI_RUA_ATTEMPT_ID", "build_no_proxy")),
            ("slot_runner/executor.py", ("PI_RUA_RUN_ID", "PI_RUA_JOB_ID", "PI_RUA_ATTEMPT_ID", "PI_RUA_SLOT_ID")),
            ("slot_runner/runner.py", ("build_no_proxy",)),
        ):
            src_text = (exp_runner_pkg / rel).read_text(encoding="utf-8")
            for var in expected_vars:
                self.assertIn(var, src_text, f"{rel} must reference {var}")


if __name__ == "__main__":
    unittest.main()
