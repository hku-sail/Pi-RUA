"""Reclassify legacy run directories without deleting data; preserve old absolute paths."""

import argparse
import json
from pathlib import Path


def organize(root, apply=False):
    root = Path(root)
    plan = []
    for source in sorted(root.iterdir()):
        if source.name in ("evaluation", "debug") or not source.is_dir() or source.is_symlink():
            continue
        meta = source / "episode.json"
        category = "evaluation" if meta.exists() and json.loads(meta.read_text()).get("model_profile") else "debug"
        dest = root / category / source.name
        if dest.exists():
            raise ValueError("Destination exists: " + str(dest))
        plan.append(dict(source=str(source), destination=str(dest), category=category))
    if apply:
        (root / "evaluation").mkdir(exist_ok=True)
        (root / "debug").mkdir(exist_ok=True)
        # The caller must ensure no running job is writing any legacy directory.
        for row in plan:
            source, dest = Path(row["source"]), Path(row["destination"])
            source.rename(dest)
            source.symlink_to(dest.relative_to(root), target_is_directory=True)
        (root / "organization.json").write_text(json.dumps(dict(moves=plan, legacy_aliases=True), indent=2) + "\n")
    return plan


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--apply", action="store_true")
    args = p.parse_args()
    print(json.dumps(organize(args.root, args.apply), indent=2))
