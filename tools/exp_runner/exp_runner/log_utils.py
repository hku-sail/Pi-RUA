"""Rich-powered semantic log formatting and live log stream highlighter."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from rich.console import Console
from rich.highlighter import RegexHighlighter
from rich.theme import Theme

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

LOG_THEME = Theme(
    {
        "log.ts": "dim cyan",
        "log.orch": "bold magenta",
        "log.worker": "bold blue",
        "log.idx": "bold yellow",
        "log.ok": "bold green",
        "log.fail": "bold red",
        "log.warn": "bold yellow",
        "log.metric_k": "cyan",
        "log.metric_v": "bold white",
        "log.tokens": "bold bright_cyan",
        "log.url": "underline bright_blue",
        "log.wait": "italic yellow",
    }
)


class ExpLogHighlighter(RegexHighlighter):
    """Automatically highlight plain-text or live runner/orchestrator log lines."""

    base_style = "log."
    highlights = [
        r"^\[(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]",
        r"\[(?P<orch>orchestrator|dynamic_runner)\]",
        r"\[(?P<worker>(?:worker|slot)_\d+[^\]]*)\]",
        r"\[(?P<idx>\d+/\d+)\]",
        r"\b(?P<ok>SUCCESS|STARTED|FINISHED|ready|listening)\b",
        r"\b(?P<fail>TASK_FAILURE|INVALID|INTERRUPTED|ERROR|failed)\b",
        r"\b(?P<warn>Skipping|busy|fallback|occupied|shifted)\b",
        r"success=(?P<ok>[1-9]\d*)",
        r"(?:fail|invalid)=(?P<fail>[1-9]\d*)",
        r"tokens=(?P<tokens>[0-9.]+[KM]?)",
        r"\b(?P<metric_k>steps|rounds|tools|http|cached|out|elapsed|workers_alive|running|completed_valid|pending|port|gpu|pid)=",
        r"(?P<url>https?://[^\s)\]]+)",
        r"(?P<wait>\[waiting LLM\.\.\.\])",
    ]


def _make_console() -> Console:
    # Respect NO_COLOR if explicitly requested; otherwise use ANSI when attached to a TTY or FORCE_COLOR=1
    force = True if os.environ.get("FORCE_COLOR") == "1" else None
    no_color = bool(os.environ.get("NO_COLOR") and not os.environ.get("FORCE_COLOR"))
    return Console(
        theme=LOG_THEME,
        highlighter=ExpLogHighlighter(),
        force_terminal=force,
        no_color=no_color,
        markup=False,
        soft_wrap=True,
        highlight=True,
    )


_CONSOLE = _make_console()


def now_ts() -> str:
    return datetime.now(SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M:%S")


def log_line(tag: str, message: str) -> None:
    """Emit a timestamped log line: colored on TTY, clean plain text when redirected to .log files."""
    line = f"[{now_ts()}] [{tag}] {message}"
    if sys.stdout.isatty() or os.environ.get("FORCE_COLOR") == "1":
        _CONSOLE.print(line)
    else:
        print(line, flush=True)


def stream_colored_logs(files: list[Path], *, lines: int = 40, follow: bool = False) -> int:
    """Tail one or more log files and render every line with Rich semantic colors (even for existing runs!)."""
    console = Console(
        theme=LOG_THEME,
        highlighter=ExpLogHighlighter(),
        force_terminal=sys.stdout.isatty(),
        markup=False,
        soft_wrap=True,
        highlight=True,
    )
    tail_cmd = ["tail", f"-n{lines}"]
    if follow:
        tail_cmd.append("-f")
    tail_cmd.extend(str(f) for f in files)

    proc = subprocess.Popen(tail_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            stripped = raw_line.rstrip("\n")
            if stripped.startswith("==> ") and stripped.endswith(" <=="):
                console.print(f"\n{stripped}", style="bold bright_yellow", highlight=False)
            else:
                console.print(stripped)
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()
        return 0
