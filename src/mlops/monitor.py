"""Label-free diagnostics for the first and latest non-overlapping score windows."""
import math
from bisect import bisect_right
from collections import deque

from src.persistence.investigation_store import SAFETY

WINDOW = 100
SHIFT_LIMIT = 0.20
LATENCY_LIMIT = 100.0


def distance(left, right):
    a, b = sorted(left), sorted(right)
    return max(abs(bisect_right(a, x)/len(a) - bisect_right(b, x)/len(b)) for x in a+b)


def monitor(rows, metadata):
    first, recent = [], deque(maxlen=WINDOW)
    latencies = []
    invalid = gaps = anomalies = 0
    previous = None
    machine = metadata.get("machine")
    for row in rows:
        score, latency, step = (row.get(k) for k in ("anomaly_score", "inference_latency_ms", "time_step"))
        if (type(score) not in (float, int) or not 0 <= score <= 1
                or type(latency) not in (float, int) or not math.isfinite(latency) or latency < 0
                or type(step) is not int or type(row.get("is_anomaly")) is not bool
                or (previous is not None and step <= previous)
                or not row.get("machine") or (machine and row["machine"] != machine)
                or row.get("config_id") != metadata.get("config_id")
                or row.get("model_version") != metadata.get("model_version")
                or any(row.get(k) is not v for k, v in SAFETY.items())):
            invalid += 1
            continue
        machine = row["machine"]
        if previous is not None and step != previous + 1:
            gaps += 1
        previous = step
        if len(first) < WINDOW:
            first.append(score)
        recent.append(score)
        latencies.append(latency)
        anomalies += row["is_anomaly"]
    n = len(latencies)
    latency = None
    if n:
        latencies.sort()
        index = .95*(n-1)
        latency = latencies[int(index)] + (index % 1)*(latencies[math.ceil(index)]-latencies[int(index)])
    shift = distance(first, recent) if n >= 2*WINDOW and not (invalid or gaps) else None
    signals = []
    if invalid or gaps:
        signals.append("data_quality")
    if shift is not None and shift >= SHIFT_LIMIT:
        signals.append("score_shift")
    if latency is not None and latency > LATENCY_LIMIT:
        signals.append("high_latency")
    return {
        "machine": machine, "release_id": metadata.get("release_id"),
        "samples": n, "invalid_rows": invalid, "step_gaps": gaps,
        "anomaly_rate": anomalies/n if n else None, "p95_latency_ms": latency,
        "ks_distance": shift, "window": WINDOW, "shift_limit": SHIFT_LIMIT,
        "latency_limit_ms": LATENCY_LIMIT, "signals": signals,
        "accuracy_assessed": False, **SAFETY,
    }
