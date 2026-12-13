import asyncio
import os
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from time import perf_counter

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from .batching import Batcher, Encoder
from .model import load_encoder

QUEUE_FULL = "Embedding queue is full"


@dataclass(frozen=True)
class Settings:
    mode: str = "single"
    max_batch_size: int = 8
    max_wait_ms: int = 10
    queue_capacity: int = 24
    cpu_threads: int = 2

    def __post_init__(self) -> None:
        if self.mode not in {"single", "batch"}:
            raise ValueError("mode must be single or batch")
        if min(self.max_batch_size, self.queue_capacity, self.cpu_threads) < 1:
            raise ValueError("batch size, queue capacity, and CPU threads must be positive")
        if self.max_wait_ms < 0:
            raise ValueError("max wait must be nonnegative")

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        return cls(
            mode=os.getenv("BATCHBENCH_MODE", defaults.mode),
            max_batch_size=int(os.getenv("BATCHBENCH_MAX_BATCH_SIZE", defaults.max_batch_size)),
            max_wait_ms=int(os.getenv("BATCHBENCH_MAX_WAIT_MS", defaults.max_wait_ms)),
            queue_capacity=int(os.getenv("BATCHBENCH_QUEUE_CAPACITY", defaults.queue_capacity)),
            cpu_threads=int(os.getenv("BATCHBENCH_CPU_THREADS", defaults.cpu_threads)),
        )


class EmbedRequest(BaseModel):
    text: str = Field(min_length=1)


class EmbedResponse(BaseModel):
    embedding: list[float]


def create_app(
    settings: Settings | None = None, encoder: Encoder | None = None, *, measure: bool = False
) -> FastAPI:
    settings = settings if settings is not None else Settings.from_env()
    batch_size = settings.max_batch_size if settings.mode == "batch" else 1

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        encode = encoder if encoder is not None else load_encoder(settings.cpu_threads)
        batcher = Batcher(batch_size, settings.max_wait_ms, settings.queue_capacity, measure=measure)
        app.state.batcher = batcher
        worker = asyncio.create_task(batcher.run(encode))
        try:
            yield
        finally:
            await batcher.queue.join()
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker

    app = FastAPI(lifespan=lifespan, openapi_url=None)

    @app.post("/embed")
    async def embed(request: EmbedRequest, response: Response) -> EmbedResponse:
        try:
            job = app.state.batcher.submit(request.text)
        except asyncio.QueueFull:
            raise HTTPException(status_code=503, detail=QUEUE_FULL) from None
        vector = await job.result
        if job.timing is not None:
            timing = job.timing
            phases = {
                "queue": job.dequeued_at - job.queued_at,
                "batch_wait": timing.dispatched_at - job.dequeued_at,
                "executor_wait": timing.encode_started_at - timing.dispatched_at,
                "inference": timing.encode_finished_at - timing.encode_started_at,
                "server": perf_counter() - job.queued_at,
            }
            response.headers["Server-Timing"] = ", ".join(
                f"{name};dur={seconds * 1000:.6f}" for name, seconds in phases.items()
            )
            response.headers["X-BatchBench-Batch"] = f"{timing.number}:{timing.size}:{timing.trigger}"
        return EmbedResponse(embedding=vector)

    return app
