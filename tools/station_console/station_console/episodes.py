"""Station-owned metadata; immutable run identity and versioned operator annotations."""

import json
import re
import threading
from datetime import datetime
from pathlib import Path

LOCK = threading.RLock()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".new")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def episode_name(value):
    value = str(value).strip()
    if not value or len(value) > 80 or re.search(r"[\\/\x00-\x1f]", value) or "--" in value:
        raise ValueError("Episode name must be 1–80 characters, without path separators, controls or --")
    return value


def read_metadata(run):
    path = Path(run) / "episode.json"
    if path.exists():
        return json.loads(path.read_text())
    # Read-only migration view for old model runs; persist only on an explicit edit.
    for log in Path(run).glob("agent/result/sessions/*/trajectory.jsonl"):
        with log.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("type") != "SessionStart":
                    continue
                task_file = Path(run) / "task.txt"
                task = task_file.read_text() if task_file.exists() else row.get("instruction", "")
                meta = dict(
                    schema_version=1,
                    id=Path(run).name,
                    name=Path(run).name,
                    time=datetime.fromtimestamp(row["timestamp"]).astimezone().strftime("%Y%m%d-%H%M%S"),
                    task=task,
                    original_task=task,
                    model=row.get("model") or "unknown",
                    backend=row.get("agent_backend") or "unknown",
                    provider="unknown",
                    model_profile=None,
                    revisions=[],
                    migrated_from="SessionStart",
                )
                meta["display_name"] = display_name(meta)
                return meta
    return {}


def display_name(meta):
    return "--".join(str(meta[k]) for k in ("time", "name", "model", "backend"))


def create_metadata(run, name, task, profile, backend):
    meta = dict(
        schema_version=1,
        id=Path(run).name,
        time=datetime.now().astimezone().strftime("%Y%m%d-%H%M%S"),
        name=episode_name(name),
        task=task,
        original_task=task,
        model=profile["model"],
        provider=profile["provider"],
        model_profile=profile["id"],
        backend=backend,
        revisions=[],
    )
    meta["display_name"] = display_name(meta)
    atomic_json(Path(run) / "episode.json", meta)
    return meta


def annotate(run, name, description):
    with LOCK:
        meta = read_metadata(run)
        if not meta:
            raise ValueError("Legacy episode has no editable metadata")
        if not isinstance(description, str) or len(description) > 50000:
            raise ValueError("Description must be at most 50000 characters")
        meta["revisions"].append(
            dict(time=datetime.now().astimezone().isoformat(), name=meta["name"], task=meta["task"])
        )
        meta.update(name=episode_name(name), task=description)
        meta["display_name"] = display_name(meta)
        atomic_json(Path(run) / "episode.json", meta)
        return meta
