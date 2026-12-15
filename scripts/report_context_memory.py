"""Compare four completed baseline_12 runs. Run ./exp report on each run first."""
import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

from exp_runner.metrics import normalize_usage

from pi_rua.runtime.agents.codex.model_binding import _is_compaction_request
from pi_rua.runtime.context.memory.rounds import split_rounds

MODES = ("full", "facts", "notes", "summary")
TOKEN_FIELDS = ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def aggregate(attempts):
    usage = [normalize_usage(a.get("raw_usage")) for a in attempts]
    totals = {k: sum(u[k] for u in usage) if all(u[k] is not None for u in usage) else None
              for k in TOKEN_FIELDS}
    totals["uncached_input_tokens"] = (totals["input_tokens"] - totals["cached_tokens"]
                                       if None not in (totals["input_tokens"], totals["cached_tokens"]) else None)
    totals["requests"] = len(attempts)
    for key in TOKEN_FIELDS:
        totals[f"known_{key}"] = sum(u[key] for u in usage if u[key] is not None)
    totals["unknown_usage"] = sum(u["input_tokens"] is None or u["output_tokens"] is None for u in usage)
    return totals


def episode(path, row, mode, checkpoints, first_round):
    actor, auxiliary, seen = [], [], set()
    actor_files = 0
    first_handoff_input = None
    native = 0
    attempts_dirs = sorted(path.glob("attempt_*"), key=lambda p: int(p.name.split("_")[-1]))
    final_path = attempts_dirs[-1] if attempts_dirs else None
    final_actor, final_aux = [], []
    final_handoffs = 0
    for meta_file in sorted(path.glob("attempt_*/artifacts/runs/*/codex_responses/exchange_*/meta.json")):
        meta = read(meta_file)
        actor_files += 1
        attempts = meta.get("provider_attempts") or []
        actor.extend(attempts)
        if not attempts and meta.get("status") is not None:
            actor.append({"raw_usage": meta.get("usage")})
        policy = meta.get("context_policy") or {}
        is_final = final_path in meta_file.parents
        if is_final:
            final_actor.extend(attempts or ([{"raw_usage": meta.get("usage")}] if meta.get("status") else []))
        if mode == "full":
            source = meta_file.parent / "request.codex.json.gz"
            if source.is_file():
                with gzip.open(source, "rt") as raw:
                    request = json.load(raw)
                native += int(_is_compaction_request(request))
                if (is_final and first_handoff_input is None and request.get("tools")
                        and len(split_rounds(request["input"]).ends) >= first_round):
                    first_handoff_input = normalize_usage(meta.get("usage"))["input_tokens"]
        else:
            native += int(policy.get("reason") == "native_compaction")
        options = policy.get("options") or {}
        key = options.get("checkpoint")
        directory = meta_file.parents[1]
        if key and (directory, key) not in seen:
            seen.add((directory, key))
            checkpoint = read(directory / "memory" / options["scope"] / (key + ".json"))
            first_input = normalize_usage(meta.get("usage"))["input_tokens"]
            final_handoffs += int(is_final)
            if is_final and final_handoffs == 1:
                first_handoff_input = first_input
            checkpoints.append(dict(task=row["task"], repeat=row["repeat"], mode=mode, exchange=str(meta_file),
                                    actor_input=first_input, **checkpoint))
    for artifact in sorted(path.glob("attempt_*/artifacts/runs/*/codex_responses/memory/*/*.json")):
        if artifact.name.startswith(("handoff-", "note-at-")):
            continue
        record = read(artifact)
        spent = record["attempts"] or [{"raw_usage": None}]
        auxiliary.extend(spent)
        if final_path in artifact.parents:
            final_aux.extend(spent)
    result = dict(mode=mode, **row, handoffs=final_handoffs, all_attempt_handoffs=len(seen), native_compactions=native,
                  first_scheduled_input=first_handoff_input)
    for role, attempts in (("actor", actor), ("aux", auxiliary), ("combined", actor + auxiliary),
                           ("final_attempt", final_actor + final_aux)):
        totals = aggregate(attempts)
        if not actor_files and role != "aux":
            totals = dict.fromkeys(totals)
        result.update({f"{role}_{k}": v for k, v in totals.items()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for mode in MODES:
        parser.add_argument("--" + mode, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, checkpoints, manifest = [], [], {}
    settings = [read(getattr(args, m) / "resolved_harness.json")["resolved"]["execution"]["memory"]
                for m in MODES[1:]]
    schedules = {(v.get("first_round", 24), v.get("interval", 16), v.get("keep_recent", 8)) for v in settings}
    if len(schedules) != 1:
        raise ValueError("Different handoff schedules across memory arms")
    first_round, _, _ = schedules.pop()
    expected = None
    for mode in MODES:
        run = getattr(args, mode).resolve()
        recipe = read(run / "experiment.json")
        config = read(run / "resolved_harness.json")["resolved"]["execution"]
        actual = (config.get("memory") or {}).get("mode", "full")
        if (actual != mode or config["context_policy"] != ("identity" if mode == "full" else "memory")
                or recipe["taskset"] != "libero/baseline_12"):
            raise ValueError(f"Wrong experiment for {mode}: {run}")
        with (run / "reports/tasks.csv").open() as file:
            outcomes = {(row["task"], int(row["repeat"])): row for row in csv.DictReader(file)}
        slots = {}
        for file in sorted(run.glob("worker_*/manifest.json")):
            worker = read(file)
            units = {u["id"]: u for u in worker["units"]}
            for job in worker["jobs"]:
                key = job["task"], job["repeat"]
                unit = units[job["task"]]
                if key in slots:
                    raise ValueError(f"Duplicate job: {key}")
                slots[key] = [unit["task_sha256"], unit["init_state_sha256"], job["seed"]]
                row = outcomes.get(key, dict(task=key[0], repeat=str(key[1]), classification="missing"))
                rows.append(episode(file.parent / "episodes" / job["id"], row, mode, checkpoints, first_round))
        if (len({task for task, _ in slots}) != 12 or len(slots) != recipe["planned_episodes"]
                or (expected is not None and slots != expected)):
            raise ValueError("Task, init-state, seed or repeat mismatch")
        expected = slots
        manifest[mode] = {"run": str(run), "harness_sha256": recipe["harness_sha256"],
                          "tasks": {f"{t}/{r}": v for (t, r), v in slots.items()}}
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    write(output / "manifest.json", manifest)
    with (output / "episodes.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    (output / "checkpoints.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in checkpoints))
    by_slot = {(r["task"], int(r["repeat"]), r["mode"]): r["classification"] for r in rows}
    lines = ["# LIBERO baseline_12 context memory", "", "| Task | Repeat | Full | Facts | Notes | Summary |",
             "| --- | ---: | --- | --- | --- | --- |"]
    for task, repeat in sorted(expected):
        lines.append("| " + " | ".join([task, str(repeat), *(by_slot[task, repeat, m] for m in MODES)]) + " |")
    for mode in MODES:
        subset = [r for r in rows if r["mode"] == mode]
        counts = Counter(row["classification"] for row in subset)
        valid = counts["success"] + counts["task_failure"]
        lines += ["", f"{mode}: {counts['success']}/{len(subset)} planned, {counts['success']}/{valid} valid, "
                      f"{sum(bool(r['handoffs']) for r in subset)} episodes with handoffs."]
        if mode != "full":
            paired = Counter()
            for task, repeat in expected:
                a, b = by_slot[task, repeat, mode], by_slot[task, repeat, "full"]
                if {a, b} - {"success", "task_failure"}:
                    paired["incomplete"] += 1
                else:
                    paired["tie" if a == b else ("win" if a == "success" else "loss")] += 1
            lines.append(f"Against Full: {paired['win']} wins, {paired['loss']} losses, "
                         f"{paired['tie']} ties, {paired['incomplete']} incomplete pairs.")
        for key in ("combined_uncached_input_tokens", "combined_known_output_tokens", "combined_unknown_usage", "aux_requests"):
            total = sum(r[key] for r in subset) if all(r[key] is not None for r in subset) else "unavailable"
            lines.append(f"{key}: {total}.")
    (output / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
