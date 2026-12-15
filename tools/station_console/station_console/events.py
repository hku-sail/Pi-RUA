import json
import threading
import time
from collections import deque


class Events:
    def __init__(self, path, capacity=3000):
        self.path, self.rows = path, deque(maxlen=capacity)
        self.lock = threading.Lock()
        self.seq = 0

    def emit(self, kind, **data):
        with self.lock:
            self.seq += 1
            row = dict(
                schema_version=1, seq=self.seq, kind=kind, monotonic_s=time.monotonic(), time=time.time(), **data
            )
            with self.path.open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            self.rows.append(row)
            return row

    def after(self, cursor):
        with self.lock:
            return dict(
                events=[r for r in self.rows if r["seq"] > cursor],
                gap=bool(self.rows and cursor < self.rows[0]["seq"] - 1),
                cursor=self.seq,
            )
