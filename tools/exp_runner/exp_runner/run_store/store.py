"""Durable AttemptStore for dynamic_worklist runs (manifest freeze, ledger mutations, derived views)."""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..archive import ArchiveReceipt
from ..config import digest, file_hash, sanitize_model_config, validate_unit_key
from ..fs_lock import AdvisoryLockContentionError, AdvisoryLockError, ByteFsAdvisoryLock, LockOptions
from ..outcome import OUTCOME_POLICY_VERSION, OutcomeDecision
from ..utils import process_identity, read_json_optional, read_json_strict
from ..worklist import (
    ArchiveState,
    AttemptState,
    ClaimProposal,
    CommittedEvent,
    JobRecord,
    OutcomeTransitionPlan,
    RecoveredState,
    SlotRecord,
    WorklistConfig,
    WorklistScheduler,
    parse_attempt_number,
)
from .errors import (
    DYNAMIC_LAYOUT_VERSION,
    EXIT_CODES_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION,
    RUN_CONTROL_SCHEMA_VERSION,
    HostMismatchError,
    ManifestIntegrityError,
    PersistenceFailureError,
    RunOwnershipError,
    RunStoreError,
    _utc_now_iso,
    write_json_durable,
)
from .ownership import (
    HostIdentity,
    RunOwner,
    generate_run_id,
    query_harness_outcome_contract_version,
    query_integration_allow_automatic_retry,
    resolve_lock_dir,
    safe_lock_filename,
)
from .projector import LivenessProbe, worklist_config_from_manifest
from .recovery import RecoveryReport, recover_run_store


def _build_manifest_jobs(
    units: list[dict[str, Any]],
    repeats: int,
    *,
    allow_automatic_retry: bool | None,
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    idx = 0
    for r in range(repeats):
        for u in units:
            uk = validate_unit_key(str(u["unit_key"]))
            jobs.append(
                {
                    "id": f"{uk}_repeat{r:02d}",
                    "manifest_index": idx,
                    "task": uk,
                    "unit_key": uk,
                    "raw_task_id": u["id"],
                    "suite": u.get("suite", "default"),
                    "seed": int(u.get("seed", 0)),
                    "repeat": r,
                    "max_steps": u.get("max_steps"),
                    "allow_automatic_retry": allow_automatic_retry,
                }
            )
            idx += 1
    return jobs


def _build_slot_specs(concurrency: int, gpus: list[int]) -> list[dict[str, Any]]:
    return [
        {
            "slot_id": f"slot_{idx:02d}",
            "slot_index": idx,
            "gpu": int(gpus[idx % len(gpus)]),
        }
        for idx in range(concurrency)
    ]


class AttemptStore:
    """Durable disk store for a `dynamic_worklist` run directory (§3, §5, §7.2)."""

    def __init__(
        self,
        run_dir: Path | str,
        *,
        lock_dir: Path | str | None = None,
        require_outcome_contract_v2: bool = True,
    ) -> None:
        self.run_dir = Path(run_dir).resolve()
        self._explicit_lock_dir = Path(lock_dir).expanduser().resolve() if lock_dir is not None else None
        self.require_outcome_contract_v2 = require_outcome_contract_v2
        self._revision = 0

    @property
    def manifest_path(self) -> Path:
        return self.run_dir / "manifest.json"

    @property
    def experiment_path(self) -> Path:
        return self.run_dir / "experiment.json"

    @property
    def run_control_path(self) -> Path:
        return self.run_dir / "run_control.json"

    @property
    def orchestrator_path(self) -> Path:
        return self.run_dir / "orchestrator.json"

    @property
    def worklist_state_path(self) -> Path:
        return self.run_dir / "worklist_state.json"

    @property
    def live_index_path(self) -> Path:
        return self.run_dir / "live_index.json"

    @property
    def exit_codes_path(self) -> Path:
        return self.run_dir / "exit_codes.json"

    def attempt_dir(self, job_id: str, attempt_id: str) -> Path:
        return self.run_dir / "episodes" / job_id / attempt_id

    @classmethod
    def prepare_dynamic_run(
        cls,
        *,
        run_dir: Path,
        exp_name: str,
        description: str,
        tags: list[str],
        runtime_cfg: dict[str, Any],
        benchmark_cfg: dict[str, Any],
        taskset_cfg: dict[str, Any],
        protocol_cfg: dict[str, Any],
        model_cfg: dict[str, Any],
        units: list[dict[str, Any]],
        repeats: int,
        gpus: list[int],
        base_port: int,
        requested_concurrency: int,
        worklist_config: WorklistConfig,
        evidence: dict[str, Any],
        harness_bundle_path: Path | None = None,
        harness_sha256: str | None = None,
        host_identity: HostIdentity | None = None,
        allow_automatic_retry_override: bool | None = None,
        allow_unadapted_harness: bool = False,
        lock_dir: Path | str | None = None,
        trajectory_store: dict[str, Any] | None = None,
        resolved_config_sha256: str | None = None,
        override_manifest_sha256: str | None = None,
    ) -> tuple[AttemptStore, dict[str, Any], dict[str, Any]]:
        """Freeze immutable manifest, run_control, experiment metadata, and tasks for a new dynamic run."""
        run_dir = Path(run_dir).resolve()
        if (run_dir / "manifest.json").exists():
            raise ManifestIntegrityError(
                f"Refusing to overwrite existing dynamic run directory containing manifest.json: {run_dir}"
            )
        if not run_dir.is_dir():
            run_dir.mkdir(parents=True, exist_ok=False)

        contract_ver = query_harness_outcome_contract_version()
        if not allow_unadapted_harness and contract_ver < 2:
            raise ManifestIntegrityError(
                f"Installed Harness outcome contract version is {contract_ver} (< 2); "
                "refusing to prepare dynamic_worklist run against an unadapted Harness (§4.1)."
            )

        integration = str(benchmark_cfg.get("integration") or "")
        if allow_automatic_retry_override is not None:
            allow_retry: bool | None = allow_automatic_retry_override
        else:
            allow_retry = query_integration_allow_automatic_retry(integration) if integration else None

        host = host_identity or HostIdentity.current()
        run_id = generate_run_id(exp_name)

        frozen_units: list[dict[str, Any]] = []
        for u in units:
            copy_u = dict(u)
            uk = validate_unit_key(str(copy_u["unit_key"]))
            copy_u["unit_key"] = uk
            if copy_u.get("task_dir"):
                target = run_dir / "frozen_tasks" / uk
                target.mkdir(parents=True, exist_ok=True)
                shutil_src = Path(copy_u["task_dir"]) / "task.md"
                (target / "task.md").write_bytes(shutil_src.read_bytes())
                copy_u["task_dir"] = str(target)
            frozen_units.append(copy_u)

        jobs = _build_manifest_jobs(frozen_units, repeats, allow_automatic_retry=allow_retry)
        slots = _build_slot_specs(worklist_config.concurrency, gpus)
        safe_model = sanitize_model_config(model_cfg)
        scratch_root_raw = Path(str(runtime_cfg.get("scratch_root", "/tmp/robot-gpt-runs"))).expanduser().resolve()
        scratch_base = f"{scratch_root_raw}/{run_dir.name}"
        resolved_lock_dir = resolve_lock_dir(runtime_cfg, lock_dir=lock_dir)
        if resolved_lock_dir.is_relative_to(scratch_root_raw):
            raise ManifestIntegrityError(
                f"lock_dir ({resolved_lock_dir}) must not live inside cleanable scratch_root ({scratch_root_raw})"
            )
        frozen_runtime = {
            **runtime_cfg,
            "scratch_root": scratch_base,
            "lock_dir": str(resolved_lock_dir),
            "base_port": int(base_port),
            "gpus": [int(g) for g in gpus],
        }

        baseline_view = {
            **protocol_cfg,
            "name": f"{benchmark_cfg['name']}-{protocol_cfg['name']}",
            "repeats": repeats,
            "stop_on_invalid": worklist_config.stop_on_invalid,
        }
        dashboard_tasks = [{**u, "id": u["unit_key"]} for u in frozen_units]

        manifest: dict[str, Any] = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "layout_version": DYNAMIC_LAYOUT_VERSION,
            "scheduler": "dynamic_worklist",
            "run_id": run_id,
            "display_name": run_dir.name,
            "created_at_utc": _utc_now_iso(),
            "policy_version": OUTCOME_POLICY_VERSION,
            "outcome_contract_version": contract_ver,
            "host_identity": host.to_dict(),
            "benchmark": benchmark_cfg,
            "taskset": {"name": taskset_cfg.get("name"), "mode": taskset_cfg.get("mode")},
            "baseline": baseline_view,
            "protocol": protocol_cfg,
            "model": safe_model,
            "runtime": frozen_runtime,
            "runtime_evidence": evidence,
            "worklist_config": {
                "scheduler": worklist_config.scheduler,
                "concurrency": worklist_config.concurrency,
                "requested_concurrency": requested_concurrency,
                "schedule_order": worklist_config.schedule_order,
                "max_retries_per_job": worklist_config.max_retries_per_job,
                "retry_backoff_s": list(worklist_config.retry_backoff_s),
                "max_consecutive_invalid": worklist_config.max_consecutive_invalid,
                "stop_on_invalid": worklist_config.stop_on_invalid,
                "max_slot_failures": worklist_config.max_slot_failures,
                "required_archive_outputs": list(worklist_config.required_archive_outputs),
                "default_estimated_steps": worklist_config.default_estimated_steps,
                "jitter_ratio": worklist_config.jitter_ratio,
            },
            "slots": slots,
            "tasks": dashboard_tasks,
            "units": frozen_units,
            "jobs": jobs,
        }
        if harness_bundle_path is not None:
            manifest["harness_bundle_path"] = str(Path(harness_bundle_path).resolve())
            manifest["harness_sha256"] = harness_sha256
        if trajectory_store is not None:
            manifest["trajectory_store"] = dict(trajectory_store)
        if resolved_config_sha256 is not None:
            manifest["resolved_config_sha256"] = resolved_config_sha256
        if override_manifest_sha256 is not None:
            manifest["override_manifest_sha256"] = override_manifest_sha256
        manifest["fingerprint"] = digest({k: v for k, v in manifest.items() if k != "fingerprint"})

        run_control: dict[str, Any] = {
            "schema_version": RUN_CONTROL_SCHEMA_VERSION,
            "run_id": run_id,
            "run_generation": 0,
            "control_state": "prepared",
            "dispatch_blocked": False,
            "block_reason": None,
            "draining": False,
            "interrupted": False,
            "cleanup_state": "clean",
            "operations": [],
            "updated_at_utc": _utc_now_iso(),
        }

        experiment_record: dict[str, Any] = {
            "schema_version": 2,
            "layout_version": DYNAMIC_LAYOUT_VERSION,
            "scheduler": "dynamic_worklist",
            "run_id": run_id,
            "name": exp_name,
            "description": description,
            "benchmark": benchmark_cfg["name"],
            "taskset": taskset_cfg.get("name"),
            "protocol": protocol_cfg["name"],
            "concurrency": worklist_config.concurrency,
            "requested_concurrency": requested_concurrency,
            "repeats": repeats,
            "planned_episodes": len(jobs),
            "gpus": [int(g) for g in gpus],
            "base_port": int(base_port),
            "slots": slots,
            "model": safe_model,
            "baseline": baseline_view,
            "tags": tags,
        }
        if frozen_runtime.get("overlay_id"):
            experiment_record["overlay_id"] = frozen_runtime["overlay_id"]
            experiment_record["overlay_dir"] = frozen_runtime.get("overlay_dir")
            experiment_record["planner_python"] = frozen_runtime.get("planner_python")
            if benchmark_cfg.get("native_python"):
                experiment_record["native_python"] = benchmark_cfg["native_python"]
            if benchmark_cfg.get("worker_python"):
                experiment_record["worker_python"] = benchmark_cfg["worker_python"]
        if harness_bundle_path is not None:
            experiment_record["resolved_harness_path"] = str(Path(harness_bundle_path).resolve())
            experiment_record["harness_sha256"] = harness_sha256
        if trajectory_store is not None:
            experiment_record["trajectory_store"] = dict(trajectory_store)
        if resolved_config_sha256 is not None:
            experiment_record["resolved_config_sha256"] = resolved_config_sha256
        if override_manifest_sha256 is not None:
            experiment_record["override_manifest_sha256"] = override_manifest_sha256

        (run_dir / "slots").mkdir(parents=True, exist_ok=True)
        (run_dir / "episodes").mkdir(parents=True, exist_ok=True)

        write_json_durable(run_dir / "manifest.json", manifest)
        write_json_durable(run_dir / "run_control.json", run_control)
        write_json_durable(run_dir / "experiment.json", experiment_record)

        store = cls(run_dir, lock_dir=lock_dir, require_outcome_contract_v2=not allow_unadapted_harness)
        init_jobs = [
            JobRecord(
                job_id=j["id"],
                manifest_index=j["manifest_index"],
                unit_key=j["unit_key"],
                raw_task_id=j["raw_task_id"],
                suite=j["suite"],
                seed=j["seed"],
                repeat=j["repeat"],
                max_steps=j.get("max_steps"),
                allow_automatic_retry=j.get("allow_automatic_retry"),
            )
            for j in jobs
        ]
        init_slots = [SlotRecord(slot_id=s["slot_id"], slot_index=s["slot_index"], gpu=s["gpu"]) for s in slots]
        init_sched = WorklistScheduler(
            RecoveredState(run_id=run_id, run_generation=0, jobs=init_jobs, slots=init_slots),
            worklist_config,
            clock=time.monotonic,
        )
        store._write_derived_views(init_sched, run_generation=0, revision=0)
        return store, manifest, experiment_record

    def _verify_frozen_tasks(self, manifest: dict[str, Any]) -> None:
        for u in manifest.get("units", []):
            if not (u.get("task_dir") and u.get("task_sha256")):
                continue
            tpath = Path(u["task_dir"]) / "task.md"
            if not tpath.is_file():
                relocated = self.run_dir / "frozen_tasks" / u["unit_key"] / "task.md"
                if relocated.is_file():
                    tpath = relocated
            if not tpath.is_file():
                raise ManifestIntegrityError(f"Frozen task.md missing for unit {u['unit_key']!r}")
            if file_hash(tpath) != u["task_sha256"]:
                raise ManifestIntegrityError(f"Frozen task.md SHA256 drift detected for {u['unit_key']!r}")

    def _verify_frozen_harness(self, manifest: dict[str, Any]) -> None:
        if not (manifest.get("harness_bundle_path") or (manifest.get("protocol") or {}).get("schema_version") == 2):
            return
        from pi_rua.runtime.artifacts.assets import RESOLVED_HARNESS_FILENAME

        from ..harness import verify_experiment_harness

        raw_bp = manifest.get("harness_bundle_path")
        bp = Path(raw_bp) if raw_bp else (self.run_dir / RESOLVED_HARNESS_FILENAME)
        if not bp.is_file():
            relocated = self.run_dir / RESOLVED_HARNESS_FILENAME
            if relocated.is_file():
                bp = relocated
        if not bp.is_file():
            raise ManifestIntegrityError(f"Frozen harness bundle missing: {bp}")
        verified = verify_experiment_harness(bp)
        if manifest.get("harness_sha256") and verified.harness_sha256 != manifest["harness_sha256"]:
            raise ManifestIntegrityError(
                f"Frozen harness bundle SHA256 drift: manifest={manifest['harness_sha256']!r}, "
                f"bundle={verified.harness_sha256!r}"
            )
        eff_harness_path = self.run_dir / "effective_harness.json"
        if eff_harness_path.is_file() and manifest.get("harness_sha256"):
            try:
                eff_doc = read_json_strict(eff_harness_path)
            except (OSError, ValueError) as exc:
                raise ManifestIntegrityError(f"Corrupt frozen effective_harness.json: {exc}") from exc
            if eff_doc.get("harness_sha256") != manifest["harness_sha256"]:
                raise ManifestIntegrityError(
                    f"Frozen effective_harness.json SHA256 drift: manifest={manifest['harness_sha256']!r}, "
                    f"effective_harness={eff_doc.get('harness_sha256')!r}"
                )

    def _verify_frozen_config_artifacts(self, manifest: dict[str, Any]) -> None:
        for field_name, filename in (
            ("resolved_config_sha256", "resolved_config.yaml"),
            ("override_manifest_sha256", "override_manifest.json"),
        ):
            expected_sha = manifest.get(field_name)
            if not expected_sha:
                continue
            target = self.run_dir / filename
            if not target.is_file():
                raise ManifestIntegrityError(f"Frozen {filename} missing: {target}")
            actual_sha = file_hash(target)
            if actual_sha != expected_sha:
                raise ManifestIntegrityError(
                    f"Frozen {filename} SHA256 drift: expected {expected_sha!r}, got {actual_sha!r}"
                )

    def _verify_frozen_overlay(self, manifest: dict[str, Any]) -> None:
        rt_cfg = manifest.get("runtime") or {}
        if not (rt_cfg.get("overlay_dir") or rt_cfg.get("overlay_id")):
            return
        from ..overlay import OverlayError, verify_frozen_overlay

        if not rt_cfg.get("overlay_dir") or not rt_cfg.get("planner_python"):
            raise ManifestIntegrityError("Frozen Thin Overlay manifest is missing overlay_dir or planner_python")
        role_pythons: dict[str, str | Path] = {"planner": rt_cfg["planner_python"]}
        bm_cfg = manifest.get("benchmark") or {}
        if bm_cfg.get("backend") != "docker" and bm_cfg.get("verify_native_harness", True):
            if bm_cfg.get("native_python"):
                role_pythons["native"] = bm_cfg["native_python"]
            if bm_cfg.get("worker_python"):
                role_pythons["worker"] = bm_cfg["worker_python"]
        try:
            verify_frozen_overlay(
                rt_cfg["overlay_dir"],
                expected_overlay_id=rt_cfg.get("overlay_id"),
                role_pythons=role_pythons,
            )
        except OverlayError as exc:
            raise ManifestIntegrityError(f"Frozen Thin Overlay verification failed: {exc}") from exc

    def _verify_frozen_assets(self, manifest: dict[str, Any]) -> None:
        self._verify_frozen_tasks(manifest)
        self._verify_frozen_harness(manifest)
        self._verify_frozen_config_artifacts(manifest)
        self._verify_frozen_overlay(manifest)

    def _load_manifest_and_verify(self, *, verify_frozen_assets: bool = True) -> dict[str, Any]:
        if not self.manifest_path.is_file():
            raise ManifestIntegrityError(f"Missing manifest.json in {self.run_dir}")
        manifest = read_json_strict(self.manifest_path)
        if manifest.get("scheduler") != "dynamic_worklist" or manifest.get("layout_version") != DYNAMIC_LAYOUT_VERSION:
            raise ManifestIntegrityError(
                f"Not a dynamic_worklist v{DYNAMIC_LAYOUT_VERSION} run directory: "
                f"scheduler={manifest.get('scheduler')!r}, layout_version={manifest.get('layout_version')!r}"
            )
        if not manifest.get("run_id"):
            raise ManifestIntegrityError("manifest.json is missing stable run_id")
        expected_fp = manifest.get("fingerprint")
        actual_fp = digest({k: v for k, v in manifest.items() if k != "fingerprint"})
        if expected_fp != actual_fp:
            raise ManifestIntegrityError(
                f"manifest.json fingerprint mismatch: expected={expected_fp!r}, actual={actual_fp!r}"
            )
        if manifest.get("policy_version") != OUTCOME_POLICY_VERSION:
            raise ManifestIntegrityError(
                f"Unsupported outcome policy_version in manifest: {manifest.get('policy_version')!r} "
                f"(current engine supports {OUTCOME_POLICY_VERSION!r})"
            )
        if verify_frozen_assets:
            self._verify_frozen_assets(manifest)
        return manifest

    def _worklist_config_from_manifest(self, manifest: dict[str, Any]) -> WorklistConfig:
        return worklist_config_from_manifest(manifest)

    def acquire_owner(
        self,
        *,
        host_identity: HostIdentity | None = None,
        verify_frozen_assets: bool = True,
    ) -> RunOwner:
        """Validate host identity, acquire exclusive local flock keyed by `run_id`, and increment generation (§5.1)."""
        manifest = self._load_manifest_and_verify(verify_frozen_assets=verify_frozen_assets)
        run_id = str(manifest["run_id"])
        host = host_identity or HostIdentity.current()

        ok, mismatch_err = host.check_matches(manifest.get("host_identity") or {})
        if not ok:
            raise HostMismatchError(mismatch_err or "Host identity mismatch")

        lock_dir = resolve_lock_dir(manifest.get("runtime") or {}, lock_dir=self._explicit_lock_dir)
        lock_path = lock_dir / safe_lock_filename(run_id)
        advisory_lock = ByteFsAdvisoryLock(
            lock_path,
            options=LockOptions(mode="exclusive", timeout_s=0.0, file_mode=0o600),
        )
        try:
            fd = advisory_lock.acquire()
        except AdvisoryLockContentionError as exc:
            raise RunOwnershipError(
                f"Another coordinator currently holds exclusive lock for run_id={run_id!r} ({lock_path})"
            ) from exc
        except AdvisoryLockError as exc:
            raise RunOwnershipError(
                f"Failed to acquire exclusive lock for run_id={run_id!r} ({lock_path}): {exc}"
            ) from exc

        try:
            if not self.run_control_path.is_file():
                raise ManifestIntegrityError(
                    f"Missing authoritative run_control.json in {self.run_dir}; refusing to reset run_generation"
                )
            rc = read_json_strict(self.run_control_path)
            if rc.get("run_id") and rc["run_id"] != run_id:
                raise ManifestIntegrityError(
                    f"run_control.json run_id={rc['run_id']!r} does not match manifest run_id={run_id!r}"
                )
            new_gen = int(rc.get("run_generation", 0)) + 1
            rc["run_generation"] = new_gen
            rc["last_owner"] = {
                "run_generation": new_gen,
                "pid": os.getpid(),
                "process_identity": process_identity(os.getpid()),
                "host_identity": host.to_dict(),
                "acquired_at_utc": _utc_now_iso(),
            }
            rc["updated_at_utc"] = _utc_now_iso()
            write_json_durable(self.run_control_path, rc)

            now_wall = time.time()
            pid = os.getpid()
            proc_id = process_identity(pid)
            try:
                os.ftruncate(fd, 0)
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(
                    fd,
                    json.dumps(
                        {
                            "run_id": run_id,
                            "run_generation": new_gen,
                            "pid": pid,
                            "process_identity": proc_id,
                            "machine_id": host.machine_id,
                            "boot_id": host.boot_id,
                            "acquired_at": now_wall,
                        }
                    ).encode("utf-8"),
                )
            except OSError:
                pass

            owner = RunOwner(
                run_id=run_id,
                run_dir=self.run_dir,
                run_generation=new_gen,
                lock_path=lock_path,
                lock=advisory_lock,
                host_identity=host,
                pid=pid,
                proc_identity=proc_id,
                acquired_at=now_wall,
            )
            self.write_orchestrator_heartbeat(owner)
            return owner
        except BaseException:
            advisory_lock.release()
            raise

    def write_orchestrator_heartbeat(self, owner: RunOwner) -> None:
        """Write observational orchestrator.json heartbeat (NOT used for locking)."""
        owner.assert_held()
        write_json_durable(
            self.orchestrator_path,
            {
                "schema_version": 2,
                "run_id": owner.run_id,
                "run_generation": owner.run_generation,
                "pid": owner.pid,
                "process_identity": owner.proc_identity,
                "host_identity": owner.host_identity.to_dict(),
                "started_at": owner.acquired_at,
                "heartbeat": time.time(),
            },
        )

    def recover(
        self,
        owner: RunOwner,
        *,
        now_mono: float | None = None,
        now_wall_utc: float | None = None,
        verify_frozen_assets: bool = True,
        allow_live_processes: bool = False,
        host_identity: HostIdentity | None = None,
        liveness_probe: LivenessProbe | None = None,
        random_source: random.Random | Callable[[], float] | None = None,
    ) -> RecoveryReport:
        """Reconstruct authoritative scheduler state and pending compensations from disk facts (§5.3)."""
        return recover_run_store(
            self,
            owner,
            now_mono=now_mono,
            now_wall_utc=now_wall_utc,
            verify_frozen_assets=verify_frozen_assets,
            allow_live_processes=allow_live_processes,
            host_identity=host_identity,
            liveness_probe=liveness_probe,
            random_source=random_source,
        )

    def reserve(
        self,
        owner: RunOwner,
        proposal: ClaimProposal,
        *,
        command_args: list[str] | None = None,
        scratch_dir: Path,
        gpu: int,
        port: int | None = None,
        required_archive_outputs: tuple[str, ...] = ("raw",),
    ) -> CommittedEvent:
        """Persist attempt reservation BEFORE spawning any subprocess (§3.3 step 1)."""
        owner.assert_held()
        adir = self.attempt_dir(proposal.job_id, proposal.attempt_id)
        try:
            adir.parent.mkdir(parents=True, exist_ok=True)
            adir.mkdir(parents=False, exist_ok=False)
        except FileExistsError as exc:
            raise PersistenceFailureError(
                f"Refusing to reuse existing attempt directory {adir}; potential conflict or corruption"
            ) from exc
        except OSError as exc:
            raise PersistenceFailureError(f"Failed creating attempt directory {adir}: {exc}") from exc

        if command_args is not None:
            write_json_durable(adir / "command.json", list(command_args))

        now_wall = time.time()
        status = {
            "schema_version": 2,
            "run_id": owner.run_id,
            "job_id": proposal.job_id,
            "attempt_id": proposal.attempt_id,
            "attempt_number": proposal.attempt_number,
            "slot_id": proposal.slot_id,
            "run_generation": owner.run_generation,
            "boot_id": owner.host_identity.boot_id,
            "gpu": int(gpu),
            "port": port,
            "scratch": str(scratch_dir),
            "state": "reserved",
            "reserved_at": now_wall,
            "heartbeat": now_wall,
            "spawn_attempted": False,
            "pid_registered": False,
            "confirmed_not_started": True,
            "reserved_attempts_after": proposal.reserved_attempts_after,
            "attempt_limit": proposal.attempt_limit,
            "archive_states": {out: "pending" for out in required_archive_outputs},
            "archived": False,
            "scratch_cleaned": False,
        }
        write_json_durable(adir / "status.json", status)
        return CommittedEvent(
            kind="attempt_reserved",
            slot_id=proposal.slot_id,
            job_id=proposal.job_id,
            attempt_id=proposal.attempt_id,
            attempt_number=proposal.attempt_number,
            run_generation=owner.run_generation,
        )

    def mark_spawning(
        self,
        owner: RunOwner,
        job_id: str,
        attempt_id: str,
        *,
        port: int | None = None,
        command_args: list[str] | None = None,
    ) -> CommittedEvent:
        """Persist `starting` + `spawn_attempted=True` immediately BEFORE spawning subprocess."""
        owner.assert_held()
        adir = self.attempt_dir(job_id, attempt_id)
        if command_args is not None:
            write_json_durable(adir / "command.json", list(command_args))
        status = read_json_strict(adir / "status.json")
        now_wall = time.time()
        status.update(
            state="starting",
            spawn_attempted=True,
            pid_registered=False,
            confirmed_not_started=False,
            starting_at=now_wall,
            heartbeat=now_wall,
        )
        if port is not None:
            status["port"] = int(port)
        write_json_durable(adir / "status.json", status)
        return CommittedEvent(
            kind="attempt_started",
            slot_id=status.get("slot_id"),
            job_id=job_id,
            attempt_id=attempt_id,
        )

    def record_process(
        self,
        owner: RunOwner,
        job_id: str,
        attempt_id: str,
        *,
        pid: int,
        pgid: int | None,
        proc_identity: str | None,
        port: int | None = None,
        service_pid: int | None = None,
        service_pgid: int | None = None,
        service_identity: str | None = None,
    ) -> CommittedEvent:
        """Persist spawned process/service identity immediately after Popen (§3.3 step 2)."""
        owner.assert_held()
        adir = self.attempt_dir(job_id, attempt_id)
        status = read_json_strict(adir / "status.json")
        now_wall = time.time()
        status.update(
            state="running",
            pid=int(pid),
            pgid=int(pgid) if pgid is not None else int(pid),
            process_identity=proc_identity,
            pid_registered=True,
            spawn_succeeded=True,
            confirmed_not_started=False,
            started_at=now_wall,
            heartbeat=now_wall,
        )
        if port is not None:
            status["port"] = int(port)
        if service_pid is not None:
            status["service_pid"] = int(service_pid)
        if service_pgid is not None:
            status["service_pgid"] = int(service_pgid)
        if service_identity is not None:
            status["service_identity"] = service_identity
        write_json_durable(adir / "status.json", status)
        return CommittedEvent(
            kind="attempt_running",
            slot_id=status.get("slot_id"),
            job_id=job_id,
            attempt_id=attempt_id,
        )

    def record_owned_services(
        self,
        owner: RunOwner,
        job_id: str,
        attempt_id: str,
        *,
        service_pid: int | None = None,
        service_pgid: int | None = None,
        service_identity: str | None = None,
        service_container_name: str | None = None,
        owned_services: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
    ) -> None:
        """Persist discovered owned child services / Docker containers into `status.json`."""
        owner.assert_held()
        status_path = self.attempt_dir(job_id, attempt_id) / "status.json"
        if not status_path.is_file():
            return
        st = read_json_strict(status_path)
        if service_pid is not None:
            st["service_pid"] = service_pid
            st["service_pgid"] = service_pgid
            st["service_identity"] = service_identity
        if service_container_name:
            st["service_container_name"] = service_container_name
        if owned_services:
            st["owned_services"] = list(owned_services)
        st["heartbeat"] = time.time()
        write_json_durable(status_path, st)

    def update_attempt_heartbeat(
        self,
        owner: RunOwner,
        job_id: str,
        attempt_id: str,
        *,
        deployment_s: float | None = None,
    ) -> None:
        owner.assert_held()
        adir = self.attempt_dir(job_id, attempt_id)
        status_path = adir / "status.json"
        if not status_path.is_file():
            return
        status = read_json_strict(status_path)
        status["heartbeat"] = time.time()
        if deployment_s is not None and status.get("deployment_s") is None:
            status["deployment_s"] = round(float(deployment_s), 3)
        write_json_durable(status_path, status)

    def commit_outcome(
        self,
        owner: RunOwner,
        plan: OutcomeTransitionPlan,
        *,
        slot_id: str,
        attempt_state: AttemptState,
        cleanup_confirmed: bool,
        has_execution_activity: bool,
        elapsed_s: float | None = None,
        deployment_s: float | None = None,
        exit_code: int | None = None,
        cancelled: bool = False,
        timed_out: bool = False,
    ) -> CommittedEvent:
        """Persist immutable `outcome.json`, update `status.json`, and persist run-level block if triggered (§3.3 step 3)."""
        owner.assert_held()
        adir = self.attempt_dir(plan.job_id, plan.attempt_id)
        outcome_path = adir / "outcome.json"
        effective_decision = plan.decision
        effective_commit_seq = plan.commit_seq
        effective_backoff = plan.sampled_backoff_s
        effective_retry_until = plan.retry_until_utc
        effective_attempt_state = attempt_state
        effective_cleanup = cleanup_confirmed
        effective_activity = has_execution_activity
        if outcome_path.is_file():
            existing = read_json_strict(outcome_path)
            if existing.get("decision") != plan.decision.to_dict():
                raise PersistenceFailureError(
                    f"Refusing to overwrite immutable outcome.json at {outcome_path} with conflicting decision"
                )
            effective_decision = OutcomeDecision.from_dict(existing["decision"])
            effective_commit_seq = int(existing.get("commit_seq", plan.commit_seq))
            effective_backoff = existing.get("sampled_backoff_s", plan.sampled_backoff_s)
            effective_retry_until = existing.get("retry_until_utc", plan.retry_until_utc)
            effective_attempt_state = existing.get("attempt_state", attempt_state)
            effective_cleanup = bool(existing.get("cleanup_confirmed", cleanup_confirmed))
            effective_activity = bool(existing.get("has_execution_activity", has_execution_activity))
        else:
            outcome_doc = {
                "schema_version": 2,
                "policy_version": plan.decision.policy_version,
                "run_id": owner.run_id,
                "job_id": plan.job_id,
                "attempt_id": plan.attempt_id,
                "attempt_number": parse_attempt_number(plan.attempt_id),
                "slot_id": slot_id,
                "run_generation": owner.run_generation,
                "commit_seq": plan.commit_seq,
                "target_job_state": plan.target_job_state,
                "attempt_state": attempt_state,
                "sampled_backoff_s": plan.sampled_backoff_s,
                "retry_until_utc": plan.retry_until_utc,
                "cleanup_confirmed": cleanup_confirmed,
                "has_execution_activity": has_execution_activity,
                "elapsed_s": round(float(elapsed_s), 3) if elapsed_s is not None else None,
                "deployment_s": round(float(deployment_s), 3) if deployment_s is not None else None,
                "exit_code": exit_code,
                "cancelled": cancelled,
                "timed_out": timed_out,
                "committed_at_utc": _utc_now_iso(),
                "decision": plan.decision.to_dict(),
            }
            write_json_durable(outcome_path, outcome_doc)

        status_path = adir / "status.json"
        if status_path.is_file():
            status = read_json_strict(status_path)
            status.update(
                state=effective_attempt_state,
                classification=effective_decision.classification,
                retry_permission=effective_decision.retry_permission,
                failure_code=effective_decision.failure_code,
                failure_scope=effective_decision.failure_scope,
                cleanup_confirmed=effective_cleanup,
                has_execution_activity=effective_activity,
                exit_code=exit_code,
                cancelled=cancelled,
                timed_out=timed_out,
                heartbeat=time.time(),
            )
            if elapsed_s is not None:
                status["elapsed_s"] = round(float(elapsed_s), 3)
            if deployment_s is not None:
                status["deployment_s"] = round(float(deployment_s), 3)
            if effective_decision.native_result is not None:
                status["native_result"] = effective_decision.native_result
            write_json_durable(status_path, status)

        if plan.block_run:
            self.update_run_control(
                owner,
                dispatch_blocked=True,
                block_reason=plan.block_run_reason,
                block_at_commit_seq=effective_commit_seq,
            )

        return CommittedEvent(
            kind="outcome_committed",
            slot_id=slot_id,
            job_id=plan.job_id,
            attempt_id=plan.attempt_id,
            decision=effective_decision,
            commit_seq=effective_commit_seq,
            cleanup_confirmed=effective_cleanup,
            has_execution_activity=effective_activity,
            sampled_backoff_s=effective_backoff,
            retry_until_utc=effective_retry_until,
            attempt_state=effective_attempt_state,
        )

    def commit_archive(
        self,
        owner: RunOwner,
        receipt: ArchiveReceipt,
        *,
        required_outputs: tuple[str, ...] = ("raw",),
        archive_s: float | None = None,
        scratch_cleaned: bool = False,
    ) -> CommittedEvent:
        """Persist `archive_commit.json` without downgrading previously committed outputs (§3.3 step 5)."""
        owner.assert_held()
        adir = self.attempt_dir(receipt.job_id, receipt.attempt_id)
        commit_path = adir / "archive_commit.json"

        merged_outputs: dict[str, dict[str, Any]] = {}
        if commit_path.is_file():
            existing = read_json_optional(commit_path)
            for k, v in (existing.get("outputs") or {}).items():
                if isinstance(v, dict):
                    merged_outputs[k] = dict(v)

        for out_type, out_rec in receipt.outputs.items():
            prev = merged_outputs.get(out_type)
            if prev and prev.get("state") == "committed":
                prev_dir = prev.get("artifact_dir")
                if out_type != "raw" or not prev_dir or Path(prev_dir).is_dir() or (adir / "artifacts").is_dir():
                    continue
            merged_outputs[out_type] = out_rec.to_dict()

        output_states: dict[str, ArchiveState] = {
            k: v["state"] for k, v in merged_outputs.items() if "state" in v
        }
        all_req_committed = all(output_states.get(o) == "committed" for o in required_outputs)

        commit_doc = {
            "schema_version": 2,
            "run_id": owner.run_id,
            "job_id": receipt.job_id,
            "attempt_id": receipt.attempt_id,
            "slot_id": receipt.slot_id,
            "run_generation": owner.run_generation,
            "required_outputs": list(required_outputs),
            "all_required_committed": all_req_committed,
            "committed_at_utc": _utc_now_iso(),
            "outputs": merged_outputs,
        }
        write_json_durable(commit_path, commit_doc)

        status_path = adir / "status.json"
        if status_path.is_file():
            status = read_json_strict(status_path)
            status.update(
                archive_states=output_states,
                archived=all_req_committed,
                scratch_cleaned=bool(status.get("scratch_cleaned", False) or scratch_cleaned),
                heartbeat=time.time(),
            )
            if archive_s is not None:
                status["archive_s"] = round(float(archive_s), 3)
            write_json_durable(status_path, status)

        return CommittedEvent(
            kind="archive_committed",
            slot_id=receipt.slot_id,
            job_id=receipt.job_id,
            attempt_id=receipt.attempt_id,
            output_states=output_states,
            scratch_cleaned=scratch_cleaned,
        )

    def mark_scratch_cleaned(self, owner: RunOwner, job_id: str, attempt_id: str) -> None:
        """Record `scratch_cleaned=True` in `status.json` ONLY after verified `archive_commit.json`."""
        owner.assert_held()
        adir = self.attempt_dir(job_id, attempt_id)
        commit_path = adir / "archive_commit.json"
        if not commit_path.is_file() or not read_json_strict(commit_path).get("all_required_committed"):
            raise RunStoreError(
                f"Refusing to mark scratch cleaned for {job_id}/{attempt_id} before required archives are committed"
            )
        status_path = adir / "status.json"
        if status_path.is_file():
            status = read_json_strict(status_path)
            status["scratch_cleaned"] = True
            status["heartbeat"] = time.time()
            write_json_durable(status_path, status)

    def update_run_control(
        self,
        owner: RunOwner,
        *,
        control_state: str | None = None,
        dispatch_blocked: bool | None = None,
        block_reason: str | None = None,
        block_at_commit_seq: int | None = None,
        draining: bool | None = None,
        interrupted: bool | None = None,
        cleanup_state: str | None = None,
    ) -> dict[str, Any]:
        owner.assert_held()
        rc = read_json_strict(self.run_control_path)
        if control_state is not None:
            rc["control_state"] = control_state
        if dispatch_blocked is not None:
            rc["dispatch_blocked"] = bool(dispatch_blocked)
            if dispatch_blocked:
                rc["block_at_generation"] = owner.run_generation
                if block_at_commit_seq is not None:
                    rc["block_at_commit_seq"] = int(block_at_commit_seq)
            else:
                rc["block_reason"] = None
                rc["block_at_generation"] = None
                rc["block_at_commit_seq"] = None
        if block_reason is not None and rc.get("dispatch_blocked"):
            rc["block_reason"] = block_reason
        if draining is not None:
            rc["draining"] = bool(draining)
        if interrupted is not None:
            rc["interrupted"] = bool(interrupted)
            rc["interrupted_at_generation"] = owner.run_generation if interrupted else None
        if cleanup_state is not None:
            rc["cleanup_state"] = cleanup_state
        rc["updated_at_utc"] = _utc_now_iso()
        write_json_durable(self.run_control_path, rc)
        return rc

    def append_control_operation(
        self,
        owner: RunOwner,
        *,
        kind: str,
        op_id: str,
        job_ids: tuple[str, ...],
        job_reserved_at_op: dict[str, int],
        at_commit_seq: int = 0,
        add_attempts: int = 0,
        reason: str = "",
        extra: dict[str, Any] | None = None,
    ) -> bool:
        """Persist an idempotent human authorization record into `run_control.json` (§5.3)."""
        owner.assert_held()
        rc = read_json_strict(self.run_control_path)
        ops: list[dict[str, Any]] = list(rc.get("operations") or [])
        if any(o.get("op_id") == op_id for o in ops):
            return False
        record: dict[str, Any] = {
            "op_id": op_id,
            "kind": kind,
            "run_generation": owner.run_generation,
            "at_commit_seq": int(at_commit_seq),
            "job_ids": list(job_ids),
            "job_reserved_at_op": {str(k): int(v) for k, v in job_reserved_at_op.items()},
            "add_attempts": int(add_attempts),
            "reason": reason,
            "created_at_utc": _utc_now_iso(),
        }
        if extra:
            record["extra"] = dict(extra)
        ops.append(record)
        rc["operations"] = ops
        rc["updated_at_utc"] = _utc_now_iso()
        write_json_durable(self.run_control_path, rc)
        return True

    def _write_derived_views_from_snapshot(
        self,
        snap: dict[str, Any],
        *,
        run_generation: int,
        revision: int,
    ) -> None:
        now_wall = time.time()
        snap_out = dict(snap)
        snap_out["run_generation"] = run_generation
        snap_out["revision"] = revision
        snap_out["updated_at"] = now_wall
        write_json_durable(self.worklist_state_path, snap_out)

        live_jobs = {
            jid: {
                "state": jv["state"],
                "selected_attempt_id": jv["selected_attempt_id"],
                "active_attempt_id": jv["active_attempt_id"],
                "reserved_attempts": jv["reserved_attempts"],
                "attempt_limit": jv["attempt_limit"],
                "block_reason": jv["block_reason"],
                "review_reason": jv["review_reason"],
                "attempts": jv["attempts"],
            }
            for jid, jv in snap_out["jobs"].items()
        }
        live_index = {
            "schema_version": 2,
            "layout_version": DYNAMIC_LAYOUT_VERSION,
            "scheduler": "dynamic_worklist",
            "run_id": snap_out["run_id"],
            "run_generation": run_generation,
            "revision": revision,
            "state": snap_out["run_state"],
            "completed_with_invalid": snap_out["completed_with_invalid"],
            "dispatch_blocked": snap_out["dispatch_blocked"],
            "block_reason": snap_out["block_reason"],
            "counts": snap_out["counts"],
            "heartbeat": now_wall,
            "pid": os.getpid(),
            "jobs": live_jobs,
        }
        write_json_durable(self.live_index_path, live_index)

    def _write_derived_views(self, scheduler: WorklistScheduler, *, run_generation: int, revision: int) -> None:
        self._write_derived_views_from_snapshot(
            scheduler.snapshot(),
            run_generation=run_generation,
            revision=revision,
        )

    def publish_snapshot(self, owner: RunOwner, snap: dict[str, Any]) -> int:
        """Publish synchronized `worklist_state.json`, `live_index.json`, and `orchestrator.json` from a snapshot."""
        owner.assert_held()
        self._revision += 1
        self._write_derived_views_from_snapshot(snap, run_generation=owner.run_generation, revision=self._revision)
        self.write_orchestrator_heartbeat(owner)
        return self._revision

    def publish_views(self, owner: RunOwner, scheduler: WorklistScheduler) -> int:
        """Publish synchronized `worklist_state.json`, `live_index.json`, and `orchestrator.json` (§3.1)."""
        return self.publish_snapshot(owner, scheduler.snapshot())

    def write_exit_record(
        self,
        owner: RunOwner,
        *,
        run_state: str,
        completed_with_invalid: bool,
        exit_code: int,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Append coordinator generation exit evidence to `exit_codes.json` without erasing history (§5.3 step 8)."""
        owner.assert_held()
        existing = read_json_optional(self.exit_codes_path) if self.exit_codes_path.is_file() else {}
        history = list(existing.get("history") or []) if isinstance(existing, dict) else []
        history.append(
            {
                "run_generation": owner.run_generation,
                "pid": owner.pid,
                "run_state": run_state,
                "completed_with_invalid": completed_with_invalid,
                "exit_code": int(exit_code),
                "reason": reason,
                "exited_at_utc": _utc_now_iso(),
            }
        )
        doc = {
            "schema_version": EXIT_CODES_SCHEMA_VERSION,
            "run_id": owner.run_id,
            "latest_generation": owner.run_generation,
            "latest_run_state": run_state,
            "latest_completed_with_invalid": completed_with_invalid,
            "latest_exit_code": int(exit_code),
            "history": history,
        }
        write_json_durable(self.exit_codes_path, doc)
        return doc
