import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

Encoder = Callable[[list[str]], list[list[float]]]


@dataclass(frozen=True)
class BatchTiming:
    number: int
    size: int
    trigger: str
    dispatched_at: float
    encode_started_at: float
    encode_finished_at: float


@dataclass
class Job:
    text: str
    queued_at: float
    result: asyncio.Future[list[float]]
    dequeued_at: float = 0.0
    timing: BatchTiming | None = None


def timed_encode(encode: Encoder, texts: list[str]) -> tuple[list[list[float]], float, float]:
    started_at = perf_counter()
    vectors = encode(texts)
    return vectors, started_at, perf_counter()


class Batcher:
    def __init__(self, batch_size: int, max_wait_ms: int, queue_capacity: int, *, measure: bool = False):
        self.batch_size = batch_size
        self.max_wait = max_wait_ms / 1000
        self.queue: asyncio.Queue[Job] = asyncio.Queue(maxsize=queue_capacity)
        self.measure = measure
        self.batch_number = 0

    def submit(self, text: str) -> Job:
        loop = asyncio.get_running_loop()
        job = Job(text, perf_counter(), loop.create_future())
        self.queue.put_nowait(job)
        return job

    def append_job(self, batch: list[Job], job: Job) -> None:
        if self.measure:
            job.dequeued_at = perf_counter()
        batch.append(job)

    async def collect(self) -> list[Job]:
        first = await self.queue.get()
        batch = []
        self.append_job(batch, first)
        deadline = first.queued_at + self.max_wait
        while len(batch) < self.batch_size:
            try:
                self.append_job(batch, self.queue.get_nowait())
                continue
            except asyncio.QueueEmpty:
                pass

            remaining = deadline - perf_counter()
            if remaining <= 0:
                break
            try:
                async with asyncio.timeout(remaining):
                    self.append_job(batch, await self.queue.get())
            except TimeoutError:
                # Some event-loop clocks can wake a timer before the deadline.
                continue
        return batch

    async def run(self, encode: Encoder) -> None:
        while True:
            batch = await self.collect()
            live = [job for job in batch if not job.result.cancelled()]
            try:
                if live:
                    texts = [job.text for job in live]
                    timing = None
                    if self.measure:
                        dispatched_at = perf_counter()
                        vectors, started_at, finished_at = await asyncio.to_thread(timed_encode, encode, texts)
                        self.batch_number += 1
                        trigger = "full" if len(batch) == self.batch_size else "timeout"
                        timing = BatchTiming(
                            self.batch_number, len(live), trigger, dispatched_at, started_at, finished_at
                        )
                    else:
                        vectors = await asyncio.to_thread(encode, texts)
                    if len(vectors) != len(live):
                        raise ValueError("Encoder returned the wrong number of embeddings")
                    for job, vector in zip(live, vectors, strict=True):
                        if not job.result.done():
                            job.timing = timing
                            job.result.set_result(vector)
            except Exception as exc:
                for job in live:
                    if not job.result.done():
                        job.result.set_exception(exc)
            finally:
                for _ in batch:
                    self.queue.task_done()
