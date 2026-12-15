"""Reporting, listing, comparison, tagging, and log streaming CLI commands."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from ..registry import render_experiments_markdown, render_run_report, scan_all_runs, set_run_metadata
from ..utils import format_tokens
from .run_cmds import _resolve_run_path


def cmd_recipes(ws: Path) -> int:
    exp_root = ws / "configs" / "experiments"
    if not exp_root.is_dir():
        exp_root = ws / "experiments"
    specs = sorted(exp_root.rglob("*.yaml")) if exp_root.is_dir() else []
    print(f"{'RECIPE':46s} {'BENCHMARK':14s} {'MODEL':18s} {'CONC×REP':10s} DESCRIPTION")
    print("-" * 120)
    for sp in specs:
        d = yaml.safe_load(sp.read_text()) or {}
        ex = d.get("execution") or {}
        cr = f"{ex.get('concurrency', 1)}×r{ex.get('repeats', 1)}"
        print(
            f"{str(sp.relative_to(ws)):46s} {str(d.get('benchmark', '')):14s} "
            f"{str(d.get('model', '')):18s} {cr:10s} {d.get('description', '')}"
        )
    return 0


def cmd_ls(ws: Path, *, show_all: bool = False) -> int:
    render_experiments_markdown(root=ws)
    runs = scan_all_runs(root=ws)
    visible = runs if show_all else [r for r in runs if r["kind"] == "eval" and (r["tag"] in ("official", "pilot") or r["alive"])]
    print(f"{'RUN ID':52s} {'BENCH':10s} {'MODEL':20s} {'STATE':13s} {'VALID':8s} {'SUCCESS':14s} {'TOKENS':8s} DASHBOARD")
    print("-" * 157)
    for r in visible:
        succ = f"{r['success']}/{r['valid']} ({r['success']/r['valid']:.0%})" if r["valid"] else "—"
        st = "RUNNING*" if r["alive"] else r["state"]
        prog = f"{r['valid']}/{r['planned']}"
        dash = r.get("dashboard_url") or "—"
        print(
            f"{r['id'][:51]:52s} {r['benchmark'][:10]:10s} {str(r['model'])[:19]:20s} "
            f"{st[:13]:13s} {prog:8s} {succ:14s} {format_tokens(r['total_tokens'], none_str='—'):8s} {dash}"
        )
    if not show_all:
        hidden = len(runs) - len(visible)
        print(f"\n(Showing {len(visible)} active/official/pilot runs; {hidden} aborted/prepared/preflight entries hidden. Use './exp ls --all' or open work_dirs/EXPERIMENTS.md)")
    return 0


def cmd_sync(ws: Path) -> int:
    out = render_experiments_markdown(root=ws)
    print(f"Updated {out}")
    return 0


def cmd_report(ws: Path, args: argparse.Namespace) -> int:
    rpath = _resolve_run_path(ws, args.run)
    summary = render_run_report(rpath, root=ws)
    render_experiments_markdown(root=ws)
    print(
        json.dumps(
            {
                "run_dir": str(rpath),
                "report": str(rpath / "RESULTS.md"),
                "state": summary["batch_state"],
                "valid": summary["valid"],
                "success": summary["success"],
            },
            indent=2,
        )
    )
    return 0


def cmd_compare(ws: Path, args: argparse.Namespace) -> int:
    from ..compare import (
        build_comparison,
        load_comparison_spec,
        load_run_dataset,
        render_comparison_markdown,
        render_terminal_summary,
        save_comparison_outputs,
    )
    from ..compare import (
        resolve_run_path as _cmp_resolve,
    )

    title = args.title or "多模型 / 多 Harness 评测结果对比汇总"
    description = ""
    out_path: Path | None = args.output

    first = args.targets[0]
    yaml_cand = Path(first).expanduser()
    if not yaml_cand.is_file() and (ws / first).is_file():
        yaml_cand = (ws / first).resolve()

    if len(args.targets) == 1 and yaml_cand.is_file() and yaml_cand.suffix.lower() in (".yaml", ".yml"):
        datasets, spec_cfg = load_comparison_spec(yaml_cand, ws=ws)
        title = args.title or str(spec_cfg.get("title") or title)
        description = str(spec_cfg.get("description") or "")
        if out_path is None and spec_cfg.get("output"):
            raw_out = Path(str(spec_cfg["output"])).expanduser()
            out_path = raw_out if raw_out.is_absolute() else (ws / raw_out)
    else:
        datasets = []
        for item in args.targets:
            lbl = None
            ident = item
            if "=" in item and not Path(item).expanduser().exists() and not (ws / item).exists():
                lbl, ident = item.split("=", 1)
            rpath = _cmp_resolve(ws, ident)
            datasets.append(load_run_dataset(rpath, label=lbl))

    comp = build_comparison(datasets, ws=ws, title=title, description=description)
    saved = None
    if out_path is not None:
        out_resolved = out_path if out_path.is_absolute() else (ws / out_path)
        saved = save_comparison_outputs(comp, out_resolved)

    if args.markdown:
        print(render_comparison_markdown(comp))
    else:
        print(render_terminal_summary(comp))
        if saved:
            print(f"\n[compare] Saved Markdown : {saved['markdown']}")
            print(f"[compare] Saved CSV      : {saved['csv']}")
            print(f"[compare] Saved JSON     : {saved['json']}")
    return 0


def cmd_tag(ws: Path, args: argparse.Namespace) -> int:
    rpath = _resolve_run_path(ws, args.run)
    entry = set_run_metadata(rpath.name, tag=args.tag, note=args.note, root=ws)
    print(json.dumps({"run": rpath.name, **entry}, indent=2, ensure_ascii=False))
    return 0


def cmd_logs(ws: Path, args: argparse.Namespace) -> int:
    from ..log_utils import stream_colored_logs

    rpath = _resolve_run_path(ws, args.run)
    targets: list[Path] = []
    if args.worker is not None:
        targets.extend(sorted(rpath.glob(f"worker_{args.worker:02d}_*/runner.log")))
        slot_log = rpath / "slots" / f"slot_{args.worker:02d}.log"
        if slot_log.is_file():
            targets.append(slot_log)
    else:
        if (rpath / "background.log").is_file():
            targets.append(rpath / "background.log")
        targets.extend(sorted(rpath.glob("worker_*/runner.log")))
        targets.extend(sorted(rpath.glob("slots/slot_*.log")))
    if not targets:
        print(f"No log files found yet under {rpath}", file=sys.stderr)
        return 1
    return stream_colored_logs(targets, lines=args.lines, follow=args.follow)


def register_report_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    sub.add_parser("recipes", help="List all YAML experiment recipes under configs/experiments/")

    p_ls = sub.add_parser("ls", help="List tracked runs and refresh work_dirs/EXPERIMENTS.md")
    p_ls.add_argument("--all", action="store_true", help="Include aborted, prepared-only, and preflight runs")

    sub.add_parser("sync", help="Refresh work_dirs/EXPERIMENTS.md from current work_dirs")

    p_rep = sub.add_parser("report", help="Render RESULTS.md, summary.json, and CSV/reconciliation for a run")
    p_rep.add_argument("run", help="Run ID or path")

    p_cmp = sub.add_parser(
        "compare",
        help="Compare multiple runs (models/harnesses) head-to-head by task, or render a comparison YAML template",
    )
    p_cmp.add_argument(
        "targets",
        nargs="+",
        help="Either a single comparison YAML path (e.g. configs/comparisons/*.yaml) OR 1+ run IDs/paths (supports 'Label=run_id' syntax)",
    )
    p_cmp.add_argument("-o", "--output", type=Path, default=None, help="Output Markdown path (also writes .csv and .json alongside)")
    p_cmp.add_argument("--title", default=None, help="Override comparison report title")
    p_cmp.add_argument("--markdown", action="store_true", help="Print full Markdown report to stdout instead of compact terminal summary")

    p_tag = sub.add_parser("tag", help="Update tag or note for a run in work_dirs/EXPERIMENTS.md")
    p_tag.add_argument("run", help="Run ID")
    p_tag.add_argument("--tag", choices=("official", "pilot", "aborted", "prepared", "archived"))
    p_tag.add_argument("--note", default=None)

    p_logs = sub.add_parser("logs", help="View or follow live orchestrator & worker progress logs for a run")
    p_logs.add_argument("run", help="Run ID or path")
    p_logs.add_argument("-f", "--follow", action="store_true", help="Stream live logs continuously (tail -f)")
    p_logs.add_argument("-w", "--worker", type=int, default=None, help="Filter to a specific worker index (e.g. -w 0)")
    p_logs.add_argument("-n", "--lines", type=int, default=40, help="Number of recent lines per file to show")
