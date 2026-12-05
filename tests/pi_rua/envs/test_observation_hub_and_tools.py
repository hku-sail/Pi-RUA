"""Pure-CPU unit tests for ObservationHub, InsightStore, ObservationStore, and ObservationTools."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pi_rua.core.contracts import RequestRejected
from pi_rua.envs.observation.hub import (
    InsightStore,
    ObservationData,
    ObservationHub,
    ObservationStore,
)
from pi_rua.envs.observation.tools import ObservationTools
from pi_rua.runtime.tools.toolkit import Toolkit


class _DummyProvider:
    def __init__(self, image_paths: dict[str, str] | None = None) -> None:
        self._image_paths = dict(image_paths or {})
        self._calls = 0

    def capture(self) -> ObservationData:
        self._calls += 1
        return ObservationData(
            source="dummy",
            state={"step": self._calls},
            image_paths=dict(self._image_paths),
        )


class ObservationHubAndToolsTests(unittest.TestCase):
    def test_validate_id_rejects_traversal_and_path_separators(self) -> None:
        bad_ids = [
            "",
            ".",
            "..",
            "../foo",
            "..\\foo",
            ".hidden",
            ".obs",
            "a..b",
            "foo/bar",
            "foo\\bar",
            "observer with space",
        ]
        for bad in bad_ids:
            with self.subTest(observer_id=bad):
                with self.assertRaises(ValueError):
                    ObservationHub._validate_id(bad)
                with self.assertRaises(ValueError):
                    InsightStore._validate_id(bad)

        for good in ("observer_1", "vision-v1.2", "main.obs_0"):
            with self.subTest(observer_id=good):
                ObservationHub._validate_id(good)
                InsightStore._validate_id(good)

    def test_observation_store_save_handles_external_and_internal_image_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "session"
            external_dir = Path(tmp) / "external_artifacts"
            root.mkdir()
            external_dir.mkdir()

            internal_img = root / "artifacts" / "in.png"
            internal_img.parent.mkdir(parents=True)
            internal_img.write_bytes(b"png-in")

            external_img = external_dir / "out.png"
            external_img.write_bytes(b"png-out")

            store = ObservationStore(root)
            snap1 = store.save(
                ObservationData(
                    source="dummy",
                    state={"step": 1},
                    image_paths={
                        "internal": str(internal_img),
                        "external": str(external_img),
                    },
                ),
                mutation_epoch=0,
            )
            self.assertEqual(snap1.observation_id, "obs_000001")
            self.assertEqual(snap1.image_paths["internal"], str(internal_img.resolve()))
            self.assertEqual(snap1.image_paths["external"], str(external_img.resolve()))

            # Subsequent save must still succeed (no half-written orphan directory)
            snap2 = store.save(
                ObservationData(source="dummy", state={"step": 2}, image_paths={"external": str(external_img)}),
                mutation_epoch=1,
            )
            self.assertEqual(snap2.observation_id, "obs_000002")

            # Verify persisted index uses relative path for internal and absolute path for external
            index_lines = (root / "observations" / "index.jsonl").read_text(encoding="utf-8").splitlines()
            first_record = json.loads(index_lines[0])
            self.assertEqual(first_record["image_paths"]["internal"], "artifacts/in.png")
            self.assertEqual(first_record["image_paths"]["external"], str(external_img.resolve()))

            # Fresh store reloads both snapshots identically
            reloaded = ObservationStore(root)
            reloaded_snap1 = reloaded.get("obs_000001")
            self.assertIsNotNone(reloaded_snap1)
            assert reloaded_snap1 is not None
            self.assertEqual(reloaded_snap1.image_paths["internal"], str(internal_img.resolve()))
            self.assertEqual(reloaded_snap1.image_paths["external"], str(external_img.resolve()))

    def test_observation_tools_rejects_bad_ids_and_negative_limits_with_request_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "session"
            hub = ObservationHub(_DummyProvider(), root)
            tools = ObservationTools(hub)

            for bad_id in ("..", ".", "../foo", ".hidden", "foo/bar"):
                with self.subTest(bad_id=bad_id):
                    with self.assertRaises(RequestRejected):
                        tools.get_latest_insight(bad_id)
                    with self.assertRaises(RequestRejected):
                        tools.read_insight_updates(bad_id)
                    with self.assertRaises(RequestRejected):
                        tools.publish_insight(
                            observer_id=bad_id,
                            observation_id="obs_000001",
                            world_version=0,
                            facts=["fact"],
                        )

            # Negative / invalid limits and cursors rejected both on tools and hub
            for bad_limit in (-5, -1, 0, True):
                with self.subTest(bad_limit=bad_limit):
                    with self.assertRaises(RequestRejected):
                        tools.read_insight_updates("obs_ok", limit=bad_limit)
                    with self.assertRaises(RequestRejected):
                        tools.list_observations(limit=bad_limit)
            with self.assertRaises(RequestRejected):
                tools.read_insight_updates("obs_ok", after_seq=-1)
            with self.assertRaises(ValueError):
                hub.read_insight_updates("obs_ok", limit=-5)
            with self.assertRaises(ValueError):
                hub.list_observations(limit=-1)

            # Toolkit execution converts RequestRejected / validation failures cleanly into ToolOutput(success=False)
            tk = Toolkit()
            tk.register_tools(tools.get_tools())
            bad_latest = tk.execute_tool("get_latest_insight", {"observer_id": "../foo"})
            self.assertFalse(bad_latest.success)
            self.assertTrue(bad_latest.extra.get("no_execution"))

            bad_updates = tk.execute_tool("read_insight_updates", {"observer_id": "..", "limit": 5})
            self.assertFalse(bad_updates.success)
            self.assertTrue(bad_updates.extra.get("no_execution"))

            bad_neg_limit = tk.execute_tool("read_insight_updates", {"observer_id": "obs_ok", "limit": -5})
            self.assertFalse(bad_neg_limit.success)
            self.assertTrue(bad_neg_limit.extra.get("no_execution"))

            # Valid publish -> latest -> read round-trip succeeds
            pub = tools.publish_insight(
                observer_id="obs_ok",
                observation_id="obs_000001",
                world_version=0,
                facts=["cube on table"],
            )
            self.assertTrue(pub.success)
            latest = tools.get_latest_insight("obs_ok")
            self.assertTrue(latest.success)
            self.assertEqual(latest.extra["insight"]["facts"], ["cube on table"])
            updates = tools.read_insight_updates("obs_ok", after_seq=0, limit=10)
            self.assertTrue(updates.success)
            self.assertEqual(len(updates.extra["insights"]), 1)
            self.assertEqual(updates.extra["next_cursor"], 1)

    def test_stores_expand_tilde_and_resolve_relative_roots(self) -> None:
        import os
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "fake_home"
            fake_home.mkdir()
            with patch.dict(os.environ, {"HOME": str(fake_home)}):
                ins = InsightStore("~/sess_ins")
                obs = ObservationStore("~/sess_obs")
                self.assertEqual(ins.root, (fake_home / "sess_ins").resolve())
                self.assertEqual(obs._root, (fake_home / "sess_obs").resolve())

            old_cwd = Path.cwd()
            try:
                os.chdir(tmp)
                ins_rel = InsightStore("rel/ins")
                obs_rel = ObservationStore("rel/obs")
                self.assertTrue(ins_rel.root.is_absolute())
                self.assertTrue(obs_rel._root.is_absolute())
                self.assertEqual(ins_rel.root, (Path(tmp) / "rel" / "ins").resolve())
                self.assertEqual(obs_rel._root, (Path(tmp) / "rel" / "obs").resolve())
            finally:
                os.chdir(old_cwd)

    def test_observation_tools_propagates_json_decode_error_and_clean_get_observation_miss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "session"
            hub = ObservationHub(_DummyProvider(), root)
            tools = ObservationTools(hub)

            # Corrupt insight file on disk -> JSONDecodeError must propagate (NOT be masked as RequestRejected!)
            corrupt_file = root / "observers" / "obs_corrupt" / "updates.jsonl"
            corrupt_file.parent.mkdir(parents=True, exist_ok=True)
            corrupt_file.write_text("{not valid json\n", encoding="utf-8")

            with self.assertRaises(json.JSONDecodeError):
                tools.get_latest_insight("obs_corrupt")
            with self.assertRaises(json.JSONDecodeError):
                tools.read_insight_updates("obs_corrupt")
            with self.assertRaises(json.JSONDecodeError):
                tools.publish_insight(
                    observer_id="obs_corrupt",
                    observation_id="obs_000001",
                    world_version=0,
                    facts=["fact"],
                )

            # Unknown observation_id raises RequestRejected with clean message (no KeyError outer quotes)
            with self.assertRaises(RequestRejected) as ctx:
                tools.get_observation("obs_999999")
            self.assertEqual(str(ctx.exception), "Unknown observation: obs_999999")
            self.assertFalse(str(ctx.exception).startswith("'"))

            tk = Toolkit()
            tk.register_tools(tools.get_tools())
            out = tk.execute_tool("get_observation", {"observation_id": "obs_999999"})
            self.assertFalse(out.success)
            self.assertTrue(out.extra.get("no_execution"))
            self.assertEqual(out.error, "Unknown observation: obs_999999")


if __name__ == "__main__":
    unittest.main()
