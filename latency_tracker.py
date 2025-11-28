# core/latency_tracker.py

import time
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class LatencyTracker:
    """
    Simple latency tracker for measuring how long
    different stages of the pipeline take.

    Usage:
        tracker = LatencyTracker()
        with tracker.measure("stt_decode"):
            ... do work ...
        print(tracker.summary())
    """
    records: Dict[str, List[float]] = field(default_factory=dict)

    def measure(self, label: str):
        """Context manager to measure a block of code."""
        tracker = self

        class _TimerContext:
            def __enter__(self_inner):
                self_inner._start = time.perf_counter()
                return self_inner

            def __exit__(self_inner, exc_type, exc, tb):
                elapsed = (time.perf_counter() - self_inner._start) * 1000.0  # ms
                tracker.records.setdefault(label, []).append(elapsed)

        return _TimerContext()

    def add(self, label: str, ms: float) -> None:
        """Manually add a latency measurement in milliseconds."""
        self.records.setdefault(label, []).append(ms)

    def summary(self) -> str:
        """Return a human-readable summary of recorded latencies."""
        lines = ["Latency Summary (ms):"]
        for label, values in self.records.items():
            if not values:
                continue
            avg = sum(values) / len(values)
            minimum = min(values)
            maximum = max(values)
            lines.append(
                f"  - {label}: avg={avg:.2f} ms, min={minimum:.2f} ms, max={maximum:.2f} ms, n={len(values)}"
            )
        if len(lines) == 1:
            lines.append("  (no measurements yet)")
        return "\n".join(lines)
