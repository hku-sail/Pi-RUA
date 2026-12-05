"""Browser-compatible derivatives; never rewrite the original camera evidence."""

import os
import shutil
import subprocess
import threading
from pathlib import Path

LOCK = threading.Lock()
JOBS = {}
ENCODING = threading.Semaphore(1)


def prepare(run, minimum_free_gb=5):
    run = Path(run)
    key = str(run)
    with LOCK:
        if key in JOBS:
            return dict(JOBS[key])
        sources = {n: run / "video" / (n + ".mp4") for n in ("head", "left_wrist", "right_wrist")}
        if not all(p.exists() for p in sources.values()):
            return dict(status="unavailable")
        if not (run / "summary.json").exists():
            return dict(status="waiting_for_finalization")
        outputs = {n: p.with_name(n + ".browser.mp4") for n, p in sources.items()}
        urls = {n: f"/api/runs/{run.name}/file/video/{p.name}" for n, p in outputs.items()}
        if all(p.exists() and p.stat().st_mtime >= sources[n].stat().st_mtime for n, p in outputs.items()):
            return dict(status="ready", urls=urls)
        if shutil.disk_usage(run).free < minimum_free_gb * 1024**3:
            return dict(status="failed", error="Insufficient space for browser video derivatives")
        job = JOBS[key] = dict(status="queued")

    def work():
        import imageio_ffmpeg

        try:
            with ENCODING:
                job["status"] = "encoding"
                for name, source in sources.items():
                    target = outputs[name]
                    if target.exists() and target.stat().st_mtime >= source.stat().st_mtime:
                        continue
                    temporary = target.with_name(name + ".browser.partial.mp4")
                    log = run / "video" / (name + ".browser.log")
                    with log.open("w") as stream:
                        result = subprocess.run(
                            [
                                imageio_ffmpeg.get_ffmpeg_exe(),
                                "-y",
                                "-v",
                                "error",
                                "-i",
                                str(source),
                                "-map",
                                "0:v:0",
                                "-an",
                                "-c:v",
                                "libx264",
                                "-threads",
                                "2",
                                "-preset",
                                "veryfast",
                                "-crf",
                                "23",
                                "-pix_fmt",
                                "yuv420p",
                                "-fps_mode",
                                "passthrough",
                                "-movflags",
                                "+faststart",
                                str(temporary),
                            ],
                            stdout=stream,
                            stderr=stream,
                            timeout=3600,
                        )
                    if result.returncode:
                        temporary.unlink(missing_ok=True)
                        raise RuntimeError("Video conversion failed: " + name)
                    os.replace(temporary, target)
                job.update(status="ready", urls=urls)
        except Exception as exc:
            job.update(status="failed", error=str(exc))

    threading.Thread(target=work, daemon=True).start()
    return dict(job)
