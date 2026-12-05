"""Phase 0 tests: configuration validation, monotonic store compatibility, raw archiving, and saver isolation."""

from __future__ import annotations

import errno
import hashlib
import json
import os
from pathlib import Path
from unittest import mock

import pytest
from pydantic import ValidationError
from traj_store.config import (
    AtifConfig,
    RawConfig,
    StorageConfig,
    StoreConfigConflictError,
    StoreConfigError,
    load_storage_config,
    make_episode_file_key,
    make_episode_key,
    read_store_config,
    reconcile_store_config,
)
from traj_store.raw_writer import (
    RawArchiveError,
    RawConflictError,
    classify_view_type,
    verify_raw_dir,
    write_raw_session,
)
from traj_store.saver import (
    OutputStatus,
    discover_run_sessions,
    pack_run,
    pack_session,
    read_save_report,
)


def _create_fake_session(
    session_dir: Path, *, include_video: bool = True, content_tag: str = "v1"
) -> Path:
    session_dir.mkdir(parents=True, exist_ok=True)
    # Hidden agent state dir (.codex/ with sqlite file & hidden file)
    (session_dir / ".codex").mkdir(parents=True, exist_ok=True)
    (session_dir / ".codex" / "state.sqlite3").write_bytes(
        b"SQLite format 3\x00" + content_tag.encode()
    )
    (session_dir / ".codex" / ".hidden_marker").write_text("hidden\n", encoding="utf-8")
    # Empty subdir
    (session_dir / "scratch" / "empty_sub").mkdir(parents=True, exist_ok=True)
    # Wire exchange
    ex0 = session_dir / "codex_responses" / "exchange_0000"
    ex0.mkdir(parents=True, exist_ok=True)
    (ex0 / "meta.json").write_text(json.dumps({"index": 0, "status": 200}), encoding="utf-8")
    # Images
    (session_dir / "images").mkdir(parents=True, exist_ok=True)
    (session_dir / "images" / "frame0.png").write_bytes(b"\x89PNG\r\n\x1a\n" + content_tag.encode())
    # Environment + video + physics
    native_dir = session_dir / "environment" / "native"
    native_dir.mkdir(parents=True, exist_ok=True)
    (native_dir / "physics.jsonl").write_text(
        '{"i":1,"ee":[0,0,0],"t":0.05,"f":0.0}\n', encoding="utf-8"
    )
    if include_video:
        (native_dir / "recording.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + content_tag.encode())
    # Core metadata files
    (session_dir / "trajectory.jsonl").write_text('{"type":"SessionOpened"}\n', encoding="utf-8")
    (session_dir / "result.json").write_text(json.dumps({"success": True}), encoding="utf-8")
    (session_dir / "native_outcome.json").write_text(
        json.dumps({"task_success": True}), encoding="utf-8"
    )
    return session_dir


def test_storage_config_validation_and_priority(tmp_path: Path) -> None:
    assert StorageConfig.default_offline().outputs == ["atif"]
    assert StorageConfig.default_online().outputs == ["raw", "atif"]

    with pytest.raises(ValidationError):
        StorageConfig(outputs=[])
    with pytest.raises(ValidationError):
        StorageConfig(outputs=["raw", "raw"])
    with pytest.raises(ValidationError):
        StorageConfig(outputs=["unknown"])  # type: ignore[list-item]
    with pytest.raises(ValidationError):
        StorageConfig(unknown_field=True)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        RawConfig(link_mode="symlink")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AtifConfig(container="jsonl")  # type: ignore[arg-type]
    with pytest.raises(StoreConfigError):
        load_storage_config(scenario="invalid")  # type: ignore[arg-type]

    # YAML with null unknown key must NOT bypass extra="forbid"
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("trajectory_store:\n  unknown_key: null\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_storage_config(bad_yaml)

    # Top-level flat YAML without trajectory_store wrapper
    flat_yaml = tmp_path / "flat.yaml"
    flat_yaml.write_text("outputs: [raw, atif]\nvideo: false\n", encoding="utf-8")
    cfg_flat = load_storage_config(flat_yaml)
    assert cfg_flat.outputs == ["raw", "atif"]
    assert cfg_flat.video is False

    # Priority: CLI > YAML > scenario default
    yaml_file = tmp_path / "exp.yaml"
    yaml_file.write_text(
        "name: demo\n"
        "trajectory_store:\n"
        "  outputs: [raw]\n"
        "  raw:\n"
        "    link_mode: hardlink\n"
        "  video: false\n",
        encoding="utf-8",
    )
    cfg_from_yaml = load_storage_config(yaml_file, scenario="offline")
    assert cfg_from_yaml.outputs == ["raw"]
    assert cfg_from_yaml.raw.link_mode == "hardlink"
    assert cfg_from_yaml.video is False

    cfg_override = load_storage_config(
        yaml_file,
        cli_overrides={"outputs": ["raw", "atif"], "atif": {"container": "directory"}, "video": None},
        scenario="offline",
    )
    assert cfg_override.outputs == ["raw", "atif"]
    assert cfg_override.raw.link_mode == "hardlink"
    assert cfg_override.atif.container == "directory"
    assert cfg_override.video is False


def test_store_config_monotonic_expansion_and_container_conflict(tmp_path: Path) -> None:
    store_root = tmp_path / "store"

    # 1. Start with raw-only: atif_container stays None and atif config is None
    rec1 = reconcile_store_config(store_root, StorageConfig(outputs=["raw"]))
    assert rec1["outputs"] == ["raw"]
    assert rec1["atif_container"] is None
    assert rec1["atif"] is None

    # 2. Monotonically add atif with directory container -> allowed and locks container
    rec2 = reconcile_store_config(
        store_root,
        StorageConfig(outputs=["atif"], atif=AtifConfig(container="directory")),
    )
    assert rec2["outputs"] == ["raw", "atif"]
    assert rec2["atif_container"] == "directory"

    # 3. Re-running raw-only keeps monotonic union and locked container
    rec3 = reconcile_store_config(store_root, StorageConfig(outputs=["raw"]))
    assert rec3["outputs"] == ["raw", "atif"]
    assert rec3["atif_container"] == "directory"

    # 4. Attempting to mix parquet container into directory-locked store MUST fail
    with pytest.raises(StoreConfigConflictError):
        reconcile_store_config(
            store_root,
            StorageConfig(outputs=["atif"], atif=AtifConfig(container="parquet")),
        )

    persisted = read_store_config(store_root)
    assert persisted is not None
    assert persisted["atif_container"] == "directory"

    # 5. Physical container conflict detection (even without store_config.json)
    phys_a = tmp_path / "phys_a"
    (phys_a / "atif" / "ep1").mkdir(parents=True)
    with pytest.raises(StoreConfigConflictError):
        reconcile_store_config(
            phys_a,
            StorageConfig(outputs=["atif"], atif=AtifConfig(container="parquet")),
        )

    phys_b = tmp_path / "phys_b"
    (phys_b / "data" / "_staging").mkdir(parents=True)
    (phys_b / "data" / "_staging" / "ep1_r1.parquet").write_bytes(b"PAR1")
    with pytest.raises(StoreConfigConflictError):
        reconcile_store_config(
            phys_b,
            StorageConfig(outputs=["atif"], atif=AtifConfig(container="directory")),
        )

    # 6. Corrupted store_config.json raises StoreConfigError
    bad_store = tmp_path / "bad_store"
    bad_store.mkdir()
    (bad_store / "store_config.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(StoreConfigError):
        read_store_config(bad_store)


def test_raw_writer_copy_symlinks_and_manifest_verification(tmp_path: Path) -> None:
    sess = _create_fake_session(tmp_path / "src_session")
    # Internal file symlink (safe: inside session_dir)
    os.symlink(sess / "result.json", sess / "result_alias.json")
    # External file symlink (must NOT be followed / copied!)
    outside = tmp_path / "secret.txt"
    outside.write_text("do not leak\n", encoding="utf-8")
    os.symlink(outside, sess / "external_leak.txt")
    # Dangling symlink
    os.symlink(tmp_path / "does_not_exist.bin", sess / "broken_link")
    # Directory symlink
    os.symlink(sess / "images", sess / "images_dir_link")
    # Directory containing only a dangling symlink -> must still be preserved in empty_dirs
    only_link_dir = sess / "only_broken_dir"
    only_link_dir.mkdir()
    os.symlink(tmp_path / "missing", only_link_dir / "dead")

    store_root = tmp_path / "store"
    # Store nested inside session_dir must be rejected
    with pytest.raises(RawArchiveError):
        write_raw_session(sess, sess / "nested_store", run_id="r", episode_id="e")

    res = write_raw_session(
        sess,
        store_root,
        run_id="run/with/slash",
        episode_id="ep_001",
        attempt_id="attempt_001",
        link_mode="copy",
    )

    assert not res.skipped
    assert res.episode_key == make_episode_key("run/with/slash", "ep_001", "attempt_001")
    assert res.episode_file_key == make_episode_file_key("run/with/slash", "ep_001", "attempt_001")
    assert "/" not in res.episode_file_key and len(res.episode_file_key) == 24
    assert not (store_root / "data").exists()
    assert not (store_root / "atif").exists()

    archived_session = res.raw_dir / "session"
    assert (archived_session / ".codex" / "state.sqlite3").is_file()
    assert (archived_session / ".codex" / ".hidden_marker").is_file()
    assert (archived_session / "scratch" / "empty_sub").is_dir()
    assert (archived_session / "only_broken_dir").is_dir()
    assert (archived_session / "result_alias.json").is_file()
    assert not (archived_session / "result_alias.json").is_symlink()
    assert not (archived_session / "external_leak.txt").exists()

    ok, errors = verify_raw_dir(res.raw_dir)
    assert ok, errors
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["missing_expected"] == []
    assert "broken_link" in manifest["dangling_symlinks"]
    assert "external_leak.txt (external_symlink_skipped)" in manifest["dangling_symlinks"]
    assert "images_dir_link (directory_symlink_skipped)" in manifest["dangling_symlinks"]
    assert "only_broken_dir" in manifest["empty_dirs"]

    by_rel = {f["relpath"]: f for f in manifest["files"]}
    assert by_rel[".codex/state.sqlite3"]["view_type"] == "agent_state"
    assert by_rel["codex_responses/exchange_0000/meta.json"]["view_type"] == "wire_codex"
    assert by_rel["environment/native/recording.mp4"]["view_type"] == "video"
    assert by_rel["environment/native/physics.jsonl"]["view_type"] == "physics"
    assert by_rel["images/frame0.png"]["view_type"] == "image"
    expected_sha = hashlib.sha256((sess / "images" / "frame0.png").read_bytes()).hexdigest()
    assert by_rel["images/frame0.png"]["sha256"] == expected_sha

    # Idempotency
    res2 = write_raw_session(
        sess,
        store_root,
        run_id="run/with/slash",
        episode_id="ep_001",
        attempt_id="attempt_001",
        link_mode="copy",
    )
    assert res2.skipped is True

    # Conflict on changed content without overwrite
    (sess / "result.json").write_text(json.dumps({"success": False}), encoding="utf-8")
    with pytest.raises(RawConflictError):
        write_raw_session(
            sess,
            store_root,
            run_id="run/with/slash",
            episode_id="ep_001",
            attempt_id="attempt_001",
            link_mode="copy",
            overwrite=False,
        )

    # Overwrite succeeds
    res3 = write_raw_session(
        sess,
        store_root,
        run_id="run/with/slash",
        episode_id="ep_001",
        attempt_id="attempt_001",
        link_mode="copy",
        overwrite=True,
    )
    assert not res3.skipped
    assert res3.content_sha256 != res.content_sha256
    assert verify_raw_dir(res3.raw_dir) == (True, [])


def test_verify_raw_dir_negative_cases(tmp_path: Path) -> None:
    sess = _create_fake_session(tmp_path / "sess")
    store_root = tmp_path / "store"
    res = write_raw_session(sess, store_root, run_id="r", episode_id="e", attempt_id="a")
    assert verify_raw_dir(res.raw_dir) == (True, [])

    # 1. Bit-flip in archived file
    img = res.raw_dir / "session" / "images" / "frame0.png"
    orig_bytes = img.read_bytes()
    img.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
    ok, errs = verify_raw_dir(res.raw_dir)
    assert not ok and any("SHA256 mismatch" in e for e in errs)
    img.write_bytes(orig_bytes)

    # 2. Extra unmanifested file
    extra = res.raw_dir / "session" / "rogue.txt"
    extra.write_text("rogue", encoding="utf-8")
    ok, errs = verify_raw_dir(res.raw_dir)
    assert not ok and any("Unexpected unmanifested file" in e for e in errs)
    extra.unlink()

    # 3. Symlink injected into session/
    sym = res.raw_dir / "session" / "sneaky_link"
    os.symlink(tmp_path, sym)
    ok, errs = verify_raw_dir(res.raw_dir)
    assert not ok and any("symlink" in e.lower() for e in errs)
    sym.unlink()

    # 4. Missing empty_dir
    empty_dir = res.raw_dir / "session" / "scratch" / "empty_sub"
    empty_dir.rmdir()
    ok, errs = verify_raw_dir(res.raw_dir)
    assert not ok and any("Missing declared empty directory" in e for e in errs)
    empty_dir.mkdir()

    # 5. Path traversal relpath in tampered manifest
    orig_manifest = res.manifest_path.read_text(encoding="utf-8")
    tampered = json.loads(orig_manifest)
    tampered["files"].append(
        {"relpath": "../../etc/passwd", "size_bytes": 1, "sha256": "0" * 64, "view_type": "other"}
    )
    res.manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
    ok, errs = verify_raw_dir(res.raw_dir)
    assert not ok and any("unsafe or invalid relpath" in e for e in errs)

    # 6. Tampered content_sha256
    tampered2 = json.loads(orig_manifest)
    tampered2["content_sha256"] = "0" * 64
    res.manifest_path.write_text(json.dumps(tampered2), encoding="utf-8")
    ok, errs = verify_raw_dir(res.raw_dir)
    assert not ok and any("content_sha256 mismatch" in e for e in errs)

    # 7. Non-dict JSON manifest handled gracefully
    res.manifest_path.write_text("[]", encoding="utf-8")
    ok, errs = verify_raw_dir(res.raw_dir)
    assert not ok and any("JSON object" in e for e in errs)


def test_raw_writer_hardlink_exdev_and_overwrite_safety(tmp_path: Path) -> None:
    sess = tmp_path / "partial_sess"
    sess.mkdir()
    src_file = sess / "result.json"
    src_file.write_text('{"success":false}\n', encoding="utf-8")
    src_inode = src_file.stat().st_ino

    store_root = tmp_path / "store"
    # Simulated EXDEV error
    with mock.patch("traj_store.raw_writer.os.link", side_effect=OSError(errno.EXDEV, "cross-device")):
        with pytest.raises(RawArchiveError, match="EXDEV"):
            write_raw_session(
                sess,
                store_root,
                run_id="r1",
                episode_id="ep1",
                attempt_id="attempt_001",
                link_mode="hardlink",
            )

    res = write_raw_session(
        sess,
        store_root,
        run_id="r1",
        episode_id="ep1",
        attempt_id="attempt_001",
        link_mode="hardlink",
    )
    archived_file = res.raw_dir / "session" / "result.json"
    assert archived_file.stat().st_ino == src_inode
    assert "trajectory.jsonl" in res.missing_expected
    assert "images/" in res.missing_expected
    assert "wire_traces(codex_responses|claude_messages|pi_agent_responses)/" in res.missing_expected

    # Overwrite with a new source dir must NOT mutate original src_file
    sess2 = tmp_path / "partial_sess_v2"
    sess2.mkdir()
    (sess2 / "result.json").write_text('{"success":true}\n', encoding="utf-8")
    res2 = write_raw_session(
        sess2,
        store_root,
        run_id="r1",
        episode_id="ep1",
        attempt_id="attempt_001",
        link_mode="hardlink",
        overwrite=True,
    )
    assert src_file.read_text(encoding="utf-8") == '{"success":false}\n'
    assert (res2.raw_dir / "session" / "result.json").read_text(encoding="utf-8") == '{"success":true}\n'


def test_saver_pending_incremental_atif_failure_and_video_conflict(tmp_path: Path) -> None:
    sess = _create_fake_session(tmp_path / "sess_a")
    store_root = tmp_path / "store"

    seen_pending_snapshot: dict[str, str] = {}

    def failing_atif(_s, root, _m, _c, _o) -> OutputStatus:
        # By the time ATIF handler executes, raw must ALREADY be persisted as complete
        # and atif must ALREADY be persisted as pending in save_report.json!
        rep = read_save_report(root)
        assert rep is not None
        ep_outs = next(iter(rep["episodes"].values()))["outputs"]
        seen_pending_snapshot["raw"] = ep_outs["raw"]["status"]
        seen_pending_snapshot["atif"] = ep_outs["atif"]["status"]
        raise RuntimeError("simulated ATIF parse crash")

    cfg_both = StorageConfig(outputs=["raw", "atif"], video=True)
    res = pack_session(
        sess,
        store_root,
        run_meta={"run_id": "run1", "episode_id": "ep1", "attempt_id": "attempt_001"},
        config=cfg_both,
        _atif_handler=failing_atif,
    )

    assert seen_pending_snapshot == {"raw": "complete", "atif": "pending"}
    assert not res.ok
    assert res.outputs["raw"].status == "complete"
    assert res.outputs["atif"].status == "failed"
    assert "simulated ATIF parse crash" in (res.outputs["atif"].error or "")
    assert res.outputs["video"].status == "complete"
    assert verify_raw_dir(store_root / "raw" / res.episode_file_key) == (True, [])

    # Retry ONLY atif and succeed; raw & video statuses in save_report.json remain preserved
    def succeeding_atif(*_args, **_kwargs) -> OutputStatus:
        return OutputStatus(
            status="complete",
            path=f"data/_staging/{res.episode_file_key}_r1.parquet",
            size_bytes=4096,
            sha256="abc123",
        )

    retry_res = pack_session(
        sess,
        store_root,
        run_meta={"run_id": "run1", "episode_id": "ep1", "attempt_id": "attempt_001"},
        config=StorageConfig(outputs=["atif"], video=False),
        _atif_handler=succeeding_atif,
    )
    assert retry_res.ok
    report2 = read_save_report(store_root)
    assert report2 is not None
    ep_rep2 = report2["episodes"][res.episode_key]["outputs"]
    assert ep_rep2["raw"]["status"] == "complete"
    assert ep_rep2["atif"]["status"] == "complete"
    assert ep_rep2["atif"]["sha256"] == "abc123"
    assert ep_rep2["video"]["status"] == "complete"

    # Video idempotency & conflict check
    res_vid_same = pack_session(
        sess,
        store_root,
        run_meta={"run_id": "run1", "episode_id": "ep1", "attempt_id": "attempt_001"},
        config=StorageConfig(outputs=["raw"], video=True),
    )
    assert res_vid_same.outputs["video"].skipped is True

    (sess / "environment" / "native" / "recording.mp4").write_bytes(b"changed_mp4")
    res_vid_conflict = pack_session(
        sess,
        store_root,
        run_meta={"run_id": "run1", "episode_id": "ep1", "attempt_id": "attempt_001"},
        config=StorageConfig(outputs=["raw"], video=True),
        overwrite=False,
    )
    assert res_vid_conflict.outputs["video"].status == "failed"

    res_vid_overwrite = pack_session(
        sess,
        store_root,
        run_meta={"run_id": "run1", "episode_id": "ep1", "attempt_id": "attempt_001"},
        config=StorageConfig(outputs=["raw"], video=True),
        overwrite=True,
    )
    assert res_vid_overwrite.outputs["video"].status == "complete"
    assert res_vid_overwrite.outputs["video"].skipped is False


def test_pack_run_discovers_worker_state_single_and_multi_session_layouts(tmp_path: Path) -> None:
    # 1. state_00 layout (experiment.json["workers"] pointing to state_00) + multi-session attempt + null seed
    run_dir = tmp_path / "state_run"
    run_dir.mkdir()
    state_dir = run_dir / "state_00"
    state_dir.mkdir()
    (run_dir / "experiment.json").write_text(
        json.dumps(
            {
                "benchmark": "libero",
                "protocol": "direct_rgb_compact_v2",
                "model": {"model": "deepseek-flash", "provider_profile": "passthrough.responses"},
                "baseline": {"schema_version": 2},
                "harness_sha256": "deadbeef",
                "workers": [{"index": 0, "directory": str(state_dir)}],
            }
        ),
        encoding="utf-8",
    )
    (state_dir / "manifest.json").write_text(
        json.dumps(
            {
                "jobs": [
                    {"id": "task0_repeat00", "task": "task0", "suite": "suite_a", "seed": None, "repeat": None}
                ],
                "tasks": [{"id": "task0", "suite": "suite_a", "task_sha256": "aaa", "max_steps": 300}],
            }
        ),
        encoding="utf-8",
    )
    att_runs = state_dir / "episodes" / "task0_repeat00" / "attempt_001" / "artifacts" / "runs"
    _create_fake_session(att_runs / "robouse_1", include_video=True, content_tag="s1")
    _create_fake_session(att_runs / "robouse_2", include_video=False, content_tag="s2")

    discovered = discover_run_sessions(run_dir)
    assert len(discovered) == 2
    assert discovered[0].run_meta["attempt_id"] == "attempt_001__robouse_1"
    assert discovered[1].run_meta["attempt_id"] == "attempt_001__robouse_2"
    assert discovered[0].run_meta["seed"] == 0
    assert discovered[0].run_meta["repeat"] == 0

    store_root = tmp_path / "out_store"
    report = pack_run(run_dir, store_root, config=StorageConfig(outputs=["raw"], video=True))
    assert report.ok
    assert len(report.episodes) == 2
    assert report.episodes[0].episode_file_key != report.episodes[1].episode_file_key
    assert report.episodes[0].outputs["video"].status == "complete"
    assert report.episodes[1].outputs["video"].status == "partial"

    # Also add summary.json inside state_00 to verify _resolve_identity still resolves state_run
    (state_dir / "summary.json").write_text('{"success": 1}\n', encoding="utf-8")

    # Also test direct pack_session identity inference on state_00 path without run_meta
    direct_store = tmp_path / "direct_store"
    direct_res = pack_session(
        att_runs / "robouse_1",
        direct_store,
        config=StorageConfig(outputs=["raw"], video=False),
    )
    assert direct_res.episode_key == "state_run/task0_repeat00/attempt_001"

    # 2. Single-worker legacy run without experiment.json (falls back to manifest.json + runtime_profile)
    legacy_run = tmp_path / "legacy_single_run"
    legacy_run.mkdir()
    (legacy_run / "manifest.json").write_text(
        json.dumps(
            {
                "baseline": {"name": "legacy_v1", "runtime_profile": "libero"},
                "model": {"model": "deepseek-v41", "provider_profile": "passthrough.responses"},
                "jobs": [{"id": "task1_repeat00", "task": "task1", "suite": "libero_spatial", "seed": 3, "repeat": 0}],
            }
        ),
        encoding="utf-8",
    )
    _create_fake_session(
        legacy_run / "episodes" / "task1_repeat00" / "attempt_001" / "artifacts" / "runs" / "robouse_9",
        include_video=False,
    )
    legacy_disc = discover_run_sessions(legacy_run)
    assert len(legacy_disc) == 1
    assert legacy_disc[0].run_meta["benchmark"] == "libero"
    assert legacy_disc[0].run_meta["model"] == "deepseek-v41"
    assert legacy_disc[0].run_meta["harness_schema_version"] == 1
    assert legacy_disc[0].run_meta["seed"] == 3

    # 3. Missing run_dir must raise BEFORE creating store_config.json
    untouched_store = tmp_path / "untouched_store"
    with pytest.raises(FileNotFoundError):
        pack_run(tmp_path / "nonexistent_run", untouched_store, config=StorageConfig(outputs=["raw"]))
    assert not untouched_store.exists()

    assert classify_view_type("claude_messages/exchange_0000/meta.json") == "wire_claude"
    assert classify_view_type("pi_agent_responses/exchange_0000/meta.json") == "wire_pi_agent"
    assert classify_view_type(".pi_agent/models.json") == "agent_state"
    assert classify_view_type(".pi_agent/settings.json") == "agent_state"

    # 4. Raw archive of a pi_agent session classifies .pi_agent and pi_agent_responses cleanly
    pi_sess = tmp_path / "pi_agent_sess"
    (pi_sess / ".pi_agent").mkdir(parents=True)
    (pi_sess / ".pi_agent" / "models.json").write_text('{"providers":{}}\n', encoding="utf-8")
    (pi_sess / "pi_agent_responses" / "exchange_0000").mkdir(parents=True)
    (pi_sess / "pi_agent_responses" / "exchange_0000" / "meta.json").write_text(
        json.dumps({"index": 0, "status": 200}), encoding="utf-8"
    )
    (pi_sess / "images").mkdir(parents=True)
    (pi_sess / "images" / "f0.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (pi_sess / "environment" / "native").mkdir(parents=True)
    (pi_sess / "environment" / "native" / "physics.jsonl").write_text('{"i":1}\n', encoding="utf-8")
    (pi_sess / "environment" / "native" / "recording.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (pi_sess / "trajectory.jsonl").write_text('{"type":"SessionOpened"}\n', encoding="utf-8")
    (pi_sess / "result.json").write_text('{"success":true}\n', encoding="utf-8")
    (pi_sess / "native_outcome.json").write_text('{"task_success":true}\n', encoding="utf-8")

    pi_raw_res = write_raw_session(
        pi_sess,
        tmp_path / "pi_store",
        run_id="r_pi",
        episode_id="ep_pi",
        attempt_id="attempt_001",
    )
    assert pi_raw_res.missing_expected == []
    assert verify_raw_dir(pi_raw_res.raw_dir) == (True, [])
