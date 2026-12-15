"""Reuse upstream Trace routes/readers without granting them station control."""

from viewer.trace_api import TraceService, register_trace_routes


def mount_trace(app, runs):
    class StationTrace(TraceService):
        def _scan_watch_roots(self):
            if not runs.is_dir():
                return []
            return [
                (session.resolve(), run.name)
                for run in sorted(runs.iterdir(), reverse=True)[:100]
                if run.is_dir()
                for session in (run / "agent/result/sessions").glob("*")
                if (session / "trajectory.jsonl").is_file()
            ]

    service = StationTrace(watch_roots=[runs], readonly=True)
    register_trace_routes(app, service)
    return service
