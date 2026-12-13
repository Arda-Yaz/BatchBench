import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

SERVER_PHASES = ("queue", "batch_wait", "executor_wait", "inference", "server")


@dataclass(frozen=True)
class BatchSample:
    number: int
    size: int
    trigger: str


@dataclass(frozen=True)
class RequestSample:
    scheduled_offset_ms: float
    send_delay_ms: float
    http_ms: float
    status: int
    server_ms: dict[str, float]
    batch: BatchSample | None = None


def percentiles(values: Iterable[float]) -> dict[str, float | None]:
    ordered = sorted(values)
    return {
        name: ordered[math.ceil(fraction * len(ordered)) - 1] if ordered else None
        for name, fraction in (("p50", 0.50), ("p95", 0.95))
    }


def summarize(samples: list[RequestSample], elapsed: float) -> dict:
    accepted = [sample for sample in samples if sample.status == 200]
    batches = {sample.batch.number: sample.batch for sample in accepted if sample.batch is not None}
    batch_sizes = {
        trigger: dict(sorted(Counter(batch.size for batch in batches.values() if batch.trigger == trigger).items()))
        for trigger in ("full", "timeout")
    }
    latency = {
        "send_delay": percentiles(sample.send_delay_ms for sample in samples),
        "http": percentiles(sample.http_ms for sample in accepted),
    }
    for phase in SERVER_PHASES:
        latency[phase] = percentiles(sample.server_ms[phase] for sample in accepted)
    return {
        "offered": len(samples),
        "accepted": len(accepted),
        "rejected": len(samples) - len(accepted),
        "duration_s": elapsed,
        "throughput_rps": len(accepted) / elapsed,
        "latency_ms": latency,
        "batch_sizes": batch_sizes,
    }
