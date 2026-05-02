"""
src/utils/metrics.py
─────────────────────
Lightweight Prometheus-compatible metrics registry (zero extra dependencies).

Tracks:
  - http_requests_total        counter  (path / method / status)
  - http_request_latency_ms    histogram
  - prediction_errors_total    counter  (path)
  - process_uptime_seconds     gauge

Rendered at GET /metrics in Prometheus text exposition format.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from typing import Dict, List, Tuple

from src.utils.logger import get_logger

logger = get_logger(__name__)

_LATENCY_BUCKETS: Tuple[float, ...] = (
    1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, float("inf")
)


class MetricsRegistry:
    """Thread-safe in-process metrics store with Prometheus text rendering."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._request_counts: Dict[Tuple[str, str, int], int] = defaultdict(int)
        self._latencies: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        self._error_counts: Dict[str, int] = defaultdict(int)
        self._start_time: float = time.time()

    def record_request(
        self,
        path: str,
        method: str,
        status_code: int,
        latency_ms: float,
    ) -> None:
        """Record a completed HTTP request.

        Args:
            path: URL path.
            method: HTTP method.
            status_code: HTTP response status code.
            latency_ms: End-to-end latency in milliseconds.
        """
        with self._lock:
            self._request_counts[(path, method, status_code)] += 1
            self._latencies[(path, method)].append(latency_ms)

    def record_error(self, path: str) -> None:
        """Increment the prediction error counter for *path*.

        Args:
            path: URL path where the error occurred.
        """
        with self._lock:
            self._error_counts[path] += 1

    def render(self) -> str:
        """Render all metrics in Prometheus text exposition format.

        Returns:
            Multi-line string for the ``/metrics`` endpoint.
        """
        with self._lock:
            lines: List[str] = []

            uptime = time.time() - self._start_time
            lines += [
                "# HELP process_uptime_seconds Time since the process started.",
                "# TYPE process_uptime_seconds gauge",
                f"process_uptime_seconds {uptime:.2f}",
                "",
                "# HELP http_requests_total Total HTTP requests by path/method/status.",
                "# TYPE http_requests_total counter",
            ]
            for (path, method, status), count in sorted(self._request_counts.items()):
                lines.append(
                    f'http_requests_total{{path="{path}",method="{method}",status="{status}"}} {count}'
                )

            lines += [
                "",
                "# HELP http_request_latency_ms Request latency histogram in ms.",
                "# TYPE http_request_latency_ms histogram",
            ]
            for (path, method), samples in sorted(self._latencies.items()):
                bucket_counts = {b: 0 for b in _LATENCY_BUCKETS}
                total = sum(samples)
                count = len(samples)
                for s in samples:
                    for b in _LATENCY_BUCKETS:
                        if s <= b:
                            bucket_counts[b] += 1
                for b, bc in bucket_counts.items():
                    le = "+Inf" if b == float("inf") else str(b)
                    lines.append(
                        f'http_request_latency_ms_bucket{{path="{path}",method="{method}",le="{le}"}} {bc}'
                    )
                lines.append(f'http_request_latency_ms_sum{{path="{path}",method="{method}"}} {total:.4f}')
                lines.append(f'http_request_latency_ms_count{{path="{path}",method="{method}"}} {count}')

            lines += [
                "",
                "# HELP prediction_errors_total Total prediction errors by path.",
                "# TYPE prediction_errors_total counter",
            ]
            for path, count in sorted(self._error_counts.items()):
                lines.append(f'prediction_errors_total{{path="{path}"}} {count}')

            return "\n".join(lines) + "\n"

    def summary(self) -> Dict[str, int]:
        """Return a simple summary dict of total request counts."""
        with self._lock:
            return {f"{m} {p} {s}": c for (p, m, s), c in self._request_counts.items()}
