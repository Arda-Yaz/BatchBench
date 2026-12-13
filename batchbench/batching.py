import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

Encoder = Callable[[list[str]], list[list[float]]]


@dataclass
class Job:
    text: str
    queued_at: float
    result: asyncio.Future[list[float]]


class Batcher:
    def __init__(self, batch_size: int, max_wait_ms: int, queue_capacity: int):
        self.batch_size = batch_size
        self.max_wait = max_wait_ms / 1000
        self.queue: asyncio.Queue[Job] = asyncio.Queue(maxsize=queue_capacity)

    def submit(self, text: str) -> asyncio.Future[list[float]]:
        loop = asyncio.get_running_loop()
        result = loop.create_future()
        self.queue.put_nowait(Job(text, perf_counter(), result))
        return result

    async def collect(self) -> list[Job]:
        first = await self.queue.get()
        batch = [first]
        deadline = first.queued_at + self.max_wait
        while len(batch) < self.batch_size:
            try:
                batch.append(self.queue.get_nowait())
                continue
            except asyncio.QueueEmpty:
                pass

            remaining = deadline - perf_counter()
            if remaining <= 0:
                break
            try:
                async with asyncio.timeout(remaining):
                    batch.append(await self.queue.get())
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
                    vectors = await asyncio.to_thread(encode, [job.text for job in live])
                    if len(vectors) != len(live):
                        raise ValueError("Encoder returned the wrong number of embeddings")
                    for job, vector in zip(live, vectors, strict=True):
                        if not job.result.done():
                            job.result.set_result(vector)
            except Exception as exc:
                for job in live:
                    if not job.result.done():
                        job.result.set_exception(exc)
            finally:
                for _ in batch:
                    self.queue.task_done()
