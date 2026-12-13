from resource import RUSAGE_SELF, getrusage
from sys import platform
from time import monotonic, process_time

import numpy as np


class Metrics:
    """Collect timing and frame counts for a bounded run, without recording video."""

    def __init__(self):
        self.wall = monotonic()
        self.cpu = process_time()
        self.capture_to_send = []
        self.result_age = []
        self.render = []
        self.send = []
        self.skipped = 0
        self.repeated = 0
        self.last_id = None
        self.delivered = 0

    def record(self, start, rendered, sent, frame, sample, live, delivered):
        self.render.append(rendered - start)
        self.send.append(sent - rendered)
        self.delivered += delivered
        if sample is not None:
            self.result_age.append(sent - sample.frame.time)
        if not live or frame is None or not delivered:
            self.last_id = None
            return
        self.capture_to_send.append(sent - frame.time)
        if self.last_id is not None:
            self.repeated += frame.id == self.last_id
            self.skipped += max(0, frame.id - self.last_id - 1)
        self.last_id = frame.id

    def report(self):
        elapsed = max(0.001, monotonic() - self.wall)
        rss = getrusage(RUSAGE_SELF).ru_maxrss / (2**20 if platform == "darwin" else 2**10)
        cpu = 100 * (process_time() - self.cpu) / elapsed
        print(
            f"{self.delivered} frames delivered in {elapsed:.2f}s "
            f"({self.delivered / elapsed:.2f} FPS). Peak RSS {rss:.1f} MiB. CPU {cpu:.1f}%."
        )
        print(f"Live capture IDs: {self.skipped} skipped and {self.repeated} repeated.")
        for title, values in [
            ("Update and render", self.render),
            ("Sink send", self.send),
            ("Application capture to send", self.capture_to_send),
            ("Fresh mask age at send", self.result_age),
        ]:
            if values:
                p50, p95, p99 = np.percentile(values, [50, 95, 99]) * 1000
                print(f"{title}: p50 {p50:.2f} ms, p95 {p95:.2f} ms, p99 {p99:.2f} ms")
