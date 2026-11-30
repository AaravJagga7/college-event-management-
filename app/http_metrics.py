"""Request count, errors and latency per endpoint and status, as Prometheus counters and a histogram."""

import threading
from collections import Counter
from typing import Any, List

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)      # seconds
_lock = threading.Lock()
_requests: Counter = Counter()                      # (endpoint, status) -> requests
_buckets: Counter = Counter()                       # (endpoint, upper bound) -> requests at or under it
_seconds: Counter = Counter()                       # endpoint -> total seconds


def endpoint_of(request: Any) -> str:
    """The route's pattern, not the raw path, so ids and unknown addresses cannot create endless series."""
    return getattr(request.scope.get("route"), "path", None) or "unmatched"


def observe(endpoint: str, status: int, seconds: float) -> None:
    with _lock:
        _requests[(endpoint, status)] += 1
        _seconds[endpoint] += seconds
        for bound in BUCKETS:
            if seconds <= bound:
                _buckets[(endpoint, bound)] += 1


def text() -> str:
    with _lock:
        totals: Counter = Counter()
        for (endpoint, _), count in _requests.items():
            totals[endpoint] += count
        lines: List[str] = ["# HELP rvce_http_requests_total Requests by endpoint and status code",
                            "# TYPE rvce_http_requests_total counter"]
        lines += [f'rvce_http_requests_total{{endpoint="{e}",status="{s}"}} {n}' for (e, s), n in sorted(_requests.items())]
        lines += ["# HELP rvce_http_request_duration_seconds Time taken to answer requests",
                  "# TYPE rvce_http_request_duration_seconds histogram"]
        for endpoint, count in sorted(totals.items()):
            label = f'endpoint="{endpoint}"'
            lines += [f'rvce_http_request_duration_seconds_bucket{{{label},le="{b}"}} {_buckets[(endpoint, b)]}'
                      for b in BUCKETS]
            lines += [f'rvce_http_request_duration_seconds_bucket{{{label},le="+Inf"}} {count}',
                      f'rvce_http_request_duration_seconds_sum{{{label}}} {_seconds[endpoint]:.6f}',
                      f'rvce_http_request_duration_seconds_count{{{label}}} {count}']
    return "\n".join(lines) + "\n"
