import argparse
import asyncio
import math
import platform
import socket
from contextlib import asynccontextmanager
from dataclasses import replace
from itertools import product
from time import perf_counter

import httpx
import uvicorn

from .app import QUEUE_FULL, Settings, create_app
from .batching import Encoder
from .model import MODEL, REVISION, load_encoder

TEXTS = (
    "The train arrived early.",
    "A baker mixed the dough before sunrise and let it rise by the kitchen window.",
    "Please close the door.",
    "The city library lends bicycles as well as books during the summer months.",
    "The committee scheduled a second meeting to discuss the changes to the budget.",
    "Two blackbirds crossed the garden.",
    "Every autumn the volunteers clear the footpath, repair its wooden bridges, and mark the trail for hikers.",
    "A small boat drifted across the harbor after the wind dropped in the evening.",
    "Where is the nearest bus stop?",
    "An old photograph shows the shop before the town built a new station across the street.",
    "The kettle is boiling.",
    "A clear map shows the river splitting into three channels near the edge of the floodplain.",
    "The museum replaced its paper guide with a recording visitors can play on their own phones.",
    "She folded the letter twice.",
    "The delivery driver checked the address, rang the bell, and waited on the front step.",
    "Saturday looks clear.",
)

# Each entry is an absolute arrival offset and the number of requests due then.
TRAFFIC = {
    "sparse": tuple((index * 0.080, 1) for index in range(32)),
    "burst": tuple((index * 0.250, 64) for index in range(4)),
}


@asynccontextmanager
async def serve(settings: Settings, encoder: Encoder):
    app = create_app(settings, encoder)
    config = uvicorn.Config(app, access_log=False, log_level="warning")
    server = uvicorn.Server(config)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(10):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("Benchmark server exited before listening")
                    await asyncio.sleep(0.005)
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            await task


async def embed(client: httpx.AsyncClient, text: str) -> float | None:
    start = perf_counter()
    response = await client.post("/embed", json={"text": text})
    if response.status_code == 503 and response.json() == {"detail": QUEUE_FULL}:
        return None
    response.raise_for_status()
    if len(response.json()["embedding"]) != 384:
        raise ValueError("Expected a 384-dimensional embedding")
    return (perf_counter() - start) * 1000


async def replay(
    client: httpx.AsyncClient, arrivals: tuple[tuple[float, int], ...]
) -> tuple[list[float], int, float]:
    requests: list[asyncio.Task[float | None]] = []
    started_at = perf_counter()
    async with asyncio.TaskGroup() as group:
        for offset, count in arrivals:
            target = started_at + offset
            while (delay := target - perf_counter()) > 0:
                await asyncio.sleep(delay)
            for _ in range(count):
                payload = TEXTS[len(requests) % len(TEXTS)]
                requests.append(group.create_task(embed(client, payload)))
    elapsed = perf_counter() - started_at
    latencies = sorted(value for task in requests if (value := task.result()) is not None)
    return latencies, len(requests) - len(latencies), elapsed


def percentile(latencies: list[float], fraction: float) -> str:
    if not latencies:
        return "n/a"
    return f"{latencies[math.ceil(fraction * len(latencies)) - 1]:.2f}"


async def benchmark(repeats: int = 1) -> None:
    import torch

    settings = Settings()
    print(f"Loading {MODEL} on CPU…", flush=True)
    encoder = load_encoder(settings.cpu_threads)
    encoder(list(TEXTS[:1]))
    encoder(list(TEXTS[:settings.max_batch_size]))
    print(f"{platform.platform()} | Python {platform.python_version()} | PyTorch {torch.__version__}")
    print(f"Model revision {REVISION}")
    print(f"Threads {settings.cpu_threads}, queue {settings.queue_capacity}, "
          f"max batch {settings.max_batch_size}, max wait {settings.max_wait_ms} ms")
    print("| Run | Traffic | Mode | Offered | OK | OK req/s | p50 ms | p95 ms | Rejected |", flush=True)
    print("| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=64)
    for run in range(1, repeats + 1):
        modes = ("single", "batch") if run % 2 else ("batch", "single")
        for (traffic, arrivals), mode in product(TRAFFIC.items(), modes):
            async with serve(replace(settings, mode=mode), encoder) as url:
                async with httpx.AsyncClient(base_url=url, limits=limits, trust_env=False) as client:
                    if await embed(client, TEXTS[0]) is None:
                        raise RuntimeError("Warm-up request was rejected")
                    latencies, rejected, elapsed = await replay(client, arrivals)
            ok = len(latencies)
            print(f"| {run} | {traffic} | {mode} | {ok + rejected} | {ok} | {ok / elapsed:.2f} | "
                  f"{percentile(latencies, 0.50)} | {percentile(latencies, 0.95)} | {rejected} |",
                  flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare single and batched CPU embedding inference.")
    parser.add_argument("--repeats", type=int, default=1, help="runs per traffic pattern and mode (default: 1)")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    asyncio.run(benchmark(args.repeats))
