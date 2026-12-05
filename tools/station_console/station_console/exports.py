"""Offline deterministic composition: timestamp-indexed camera frames + measured TCP + RUA events."""

import bisect
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def rows(path):
    if not path.exists():
        return []
    result = []
    for line in path.read_text().splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return result


def wrap_pixels(text, font, width):
    lines, line = [], ""
    for char in text:
        if char == "\n" or (line and font.getlength(line + char) > width):
            lines.append(line)
            line = "" if char == "\n" else char
        else:
            line += char
    if line:
        lines.append(line)
    return lines


def execution_intervals(records, lo, hi):
    pending, intervals = {}, []
    for row in records:
        event, ident = row.get("event"), row.get("request_id")
        if event == "dispatch":
            pending[ident] = float(row["monotonic_s"])
        elif event in ("result", "rejected_or_failed") and ident in pending:
            start = pending.pop(ident)
            end = float(row["monotonic_s"])
            a, b = max(lo, start - 0.15), min(hi, end + 0.15)
            if b > a:
                intervals.append((a, b))
    if pending:
        raise ValueError("Motion export has unresolved dispatched actions; inspect control receipts")
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    if not merged:
        raise ValueError("No recorded executed actions in this interval")
    return merged


def render(run, destination, start=None, end=None, mode="all"):

    import cv2

    run, destination = Path(run), Path(destination)
    index = rows(run / "video/frames.jsonl")
    if not index:
        raise ValueError("No continuous recording: old snapshots cannot reconstruct video")
    if mode not in ("all", "motion"):
        raise ValueError("Unknown export mode")
    cameras = ("head",) if mode == "all" else ("head", "left_wrist", "right_wrist")
    groups = {n: [r for r in index if r["camera"] == n] for n in cameras}
    times = {n: [r["received_monotonic_s"] for r in v] for n, v in groups.items()}
    lo = min(r["received_monotonic_s"] for r in index)
    hi = max(r["received_monotonic_s"] for r in index)
    beginning = max(lo, lo + float(start or 0))
    ending = min(hi, lo + float(end)) if end is not None else hi
    if not beginning < ending or ending - beginning > 7200:
        raise ValueError("Invalid export interval")
    intervals = (
        execution_intervals(rows(run / "controller/control.jsonl"), beginning, ending)
        if mode == "motion"
        else [(beginning, ending)]
    )
    frame_times = [
        (a + i / 15, segment) for segment, (a, b) in enumerate(intervals) for i in range(math.ceil((b - a) * 15))
    ]
    events = []
    for path in (run / "agent/result").glob("sessions/*/trajectory.jsonl"):
        events.extend(rows(path))
    # Preserve original wall timestamps; receipt wall/monotonic pair only estimates event alignment.
    reference = index[0]
    offset = reference["received_unix_s"] - reference["received_monotonic_s"]
    events.sort(key=lambda r: r.get("timestamp", 0))
    event_times = [r.get("timestamp", 0) - offset for r in events]
    captures = {n: cv2.VideoCapture(str(run / "video" / f"{n}.mp4")) for n in cameras}
    font_path = next(
        (
            p
            for p in (
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
            )
            if Path(p).exists()
        ),
        None,
    )
    font = ImageFont.truetype(font_path, 18) if font_path else ImageFont.load_default()
    temp = destination.with_suffix(".partial.mp4")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        "15",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    operations = rows(run / "operator.jsonl")
    try:
        for output_index, (now, segment) in enumerate(frame_times):
            if output_index % 15 == 0:
                progress = destination.with_suffix(".progress.json")
                temporary = progress.with_suffix(".new")
                temporary.write_text(
                    json.dumps(
                        dict(
                            percent=round(100 * output_index / len(frame_times)),
                            frames=output_index,
                            total_frames=len(frame_times),
                        )
                    )
                )
                temporary.replace(progress)
            canvas = Image.new("RGB", (1280, 720), "#10151b")
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (20, 15),
                f"{mode} | {run.name} | source +{now - lo:.2f}s | segment {segment + 1}",
                font=font,
                fill="white",
            )
            slots = (
                {"head": (16, 70, 832, 471)}
                if mode == "all"
                else {name: (16 + i * 420, 150, 408, 231) for i, name in enumerate(cameras)}
            )
            for name, (x, y, w, h) in slots.items():
                idx = bisect.bisect_right(times[name], now) - 1
                label = name + " — missing"
                if idx >= 0 and now - times[name][idx] <= 0.25:
                    captures[name].set(cv2.CAP_PROP_POS_FRAMES, groups[name][idx]["video_frame_index"])
                    okay, bgr = captures[name].read()
                    if okay:
                        rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize((w, h))
                        canvas.paste(rgb, (x, y))
                        label = f"{name}  receipt skew {1000 * (now - times[name][idx]):.0f} ms"
                draw.rectangle((x, y, x + w, y + 27), fill="#17202b")
                draw.text((x + 8, y + 3), label, font=font, fill="white")
            if mode == "all":
                draw.text((875, 58), "MODEL / TOOL TRAJECTORY", font=font, fill="#88d9ce")
                k = bisect.bisect_right(event_times, now)
                selected = [
                    r
                    for r in events[:k]
                    if r.get("type") in ("AssistantText", "ToolCall", "ToolResult", "ToolExecution", "SessionEnd")
                ][-4:]
                y = 90
                for row in selected:
                    text = row.get("text") or json.dumps(
                        {
                            key: row[key]
                            for key in ("type", "tool_name", "arguments", "phase", "success", "error")
                            if key in row
                        },
                        ensure_ascii=False,
                    )
                    if row.get("type") == "ToolResult" and row.get("output"):
                        text += " " + str(row["output"])[:350]
                    for line in wrap_pixels(text, font, 380)[:5]:
                        draw.text((875, y), line, font=font, fill="#e1e7ec")
                        y += 23
                    y += 14
                last_op = next((r for r in reversed(operations) if r.get("monotonic_s", 0) <= now), {})
                if last_op.get("pause"):
                    draw.text((20, 570), "OPERATOR PAUSE", font=font, fill="#ffce60")
            draw.text(
                (20, 650),
                "848 x 480 sources | host receipt alignment | missing frames are not extrapolated",
                font=font,
                fill="#aab6c4",
            )
            proc.stdin.write(np.asarray(canvas).tobytes())
        proc.stdin.close()
        error = proc.stderr.read().decode()
        if proc.wait() != 0:
            raise RuntimeError(error)
        os.replace(temp, destination)
        destination.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    source=run.name,
                    mode=mode,
                    source_intervals=intervals,
                    start_monotonic_s=beginning,
                    end_monotonic_s=ending,
                    fps=15,
                    alignment="host receipt; RUA wall time mapped using frame clock pair",
                    physical_success_scored=False,
                ),
                indent=2,
            )
        )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        for cap in captures.values():
            cap.release()
        temp.unlink(missing_ok=True)
    return str(destination)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("destination")
    p.add_argument("--start", type=float)
    p.add_argument("--end", type=float)
    p.add_argument("--mode", choices=("all", "motion"), default="all")
    a = p.parse_args()
    render(a.run, a.destination, a.start, a.end, a.mode)
