import argparse
import asyncio
import json
import platform
import socket
import subprocess
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from datetime import datetime, timezone
from itertools import cycle, islice, product
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import httpx
import uvicorn

from .app import QUEUE_FULL, Settings, create_app
from .batching import Encoder
from .benchmark_metrics import SERVER_PHASES, BatchSample, RequestSample, summarize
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
    app = create_app(settings, encoder, measure=True)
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


def is_queue_rejection(response: httpx.Response) -> bool:
    if response.status_code != 503:
        return False
    try:
        return response.json() == {"detail": QUEUE_FULL}
    except ValueError:
        return False


async def embed(client: httpx.AsyncClient, text: str, start_time: float, offset: float) -> RequestSample:
    start = perf_counter()
    response = await client.post("/embed", json={"text": text})
    rejected = is_queue_rejection(response)
    if not rejected:
        response.raise_for_status()
        if response.status_code != 200 or len(response.json()["embedding"]) != 384:
            raise ValueError("Expected HTTP 200 with a 384-dimensional embedding")
    finished = perf_counter()
    scheduled_ms = offset * 1000
    delay_ms = (start - (start_time + offset)) * 1000
    http_ms = (finished - start) * 1000
    if rejected:
        return RequestSample(scheduled_ms, delay_ms, http_ms, 503, {})
    phases = dict(field.strip().split(";dur=", 1) for field in response.headers["Server-Timing"].split(","))
    server_ms = {name: float(value) for name, value in phases.items()}
    number, size, trigger = response.headers["X-BatchBench-Batch"].split(":")
    batch = BatchSample(int(number), int(size), trigger)
    return RequestSample(scheduled_ms, delay_ms, http_ms, 200, server_ms, batch)


async def replay(
    client: httpx.AsyncClient, arrivals: tuple[tuple[float, int], ...]
) -> tuple[list[RequestSample], float]:
    requests: list[asyncio.Task[RequestSample]] = []
    started_at = perf_counter()
    async with asyncio.TaskGroup() as group:
        for offset, count in arrivals:
            target = started_at + offset
            while (delay := target - perf_counter()) > 0:
                await asyncio.sleep(delay)
            for _ in range(count):
                payload = TEXTS[len(requests) % len(TEXTS)]
                requests.append(group.create_task(embed(client, payload, started_at, offset)))
    elapsed = perf_counter() - started_at
    return [task.result() for task in requests], elapsed


async def drive(url: str, arrivals: tuple[tuple[float, int], ...]) -> tuple[list[RequestSample], float]:
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=64)
    async with httpx.AsyncClient(base_url=url, limits=limits, trust_env=False) as client:
        if (await embed(client, TEXTS[0], perf_counter(), 0)).status != 200:
            raise RuntimeError("Warm-up request was rejected")
        return await replay(client, arrivals)


def run_driver(url: str, arrivals: tuple[tuple[float, int], ...]) -> tuple[list[RequestSample], float]:
    return asyncio.run(drive(url, arrivals))


def git_metadata() -> dict:
    cwd = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL)
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit.decode("ascii").strip(), "dirty": bool(status.strip())}


def format_ms(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "n/a"


def print_diagnostics(results: list[dict]) -> None:
    print("\nStage p95 in ms and encoder calls by batch size (size:count)")
    print("| Run | Traffic | Mode | Send delay | Queue | Batch wait | Executor wait | Inference | Server | Full | Timeout |")
    print("| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
    for row in results:
        stages = " | ".join(
            format_ms(row["latency_ms"][phase]["p95"]) for phase in ("send_delay", *SERVER_PHASES)
        )
        full, timeout = (
            ", ".join(f"{size}:{count}" for size, count in row["batch_sizes"][trigger].items()) or "–"
            for trigger in ("full", "timeout")
        )
        print(f"| {row['run']} | {row['traffic']} | {row['mode']} | {stages} | {full} | {timeout} |")


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".batchbench-", dir=path.parent) as directory:
        pending = Path(directory) / "report.json"
        pending.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        pending.replace(path)


async def benchmark(repeats: int = 1, *, settings: Settings = Settings(), json_out: Path | None = None) -> None:
    import torch

    print(f"Loading {MODEL} on CPU…", flush=True)
    encoder = load_encoder(settings.cpu_threads)
    encoder(list(TEXTS[:1]))
    largest_replay = max(sum(count for _, count in arrivals) for arrivals in TRAFFIC.values())
    encoder(list(islice(cycle(TEXTS), min(settings.max_batch_size, largest_replay))))
    machine = {
        "os": platform.platform(), "processor": platform.processor(),
        "python": platform.python_version(), "torch": str(torch.__version__),
    }
    git = git_metadata() if json_out is not None else None
    print(f"{machine['os']} | Python {machine['python']} | PyTorch {machine['torch']}")
    print(f"Model revision {REVISION}")
    print(f"Threads {settings.cpu_threads}, queue {settings.queue_capacity}, "
          f"max batch {settings.max_batch_size}, max wait {settings.max_wait_ms} ms")
    print("| Run | Traffic | Mode | Offered | OK | OK req/s | p50 ms | p95 ms | Rejected |", flush=True)
    print("| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
    results = []
    loop = asyncio.get_running_loop()
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as driver:
        for run in range(1, repeats + 1):
            modes = ("single", "batch") if run % 2 else ("batch", "single")
            for (traffic, arrivals), mode in product(TRAFFIC.items(), modes):
                async with serve(replace(settings, mode=mode), encoder) as url:
                    samples, elapsed = await loop.run_in_executor(driver, run_driver, url, arrivals)
                row = {"run": run, "traffic": traffic, "mode": mode, **summarize(samples, elapsed)}
                http = row["latency_ms"]["http"]
                print(f"| {run} | {traffic} | {mode} | {row['offered']} | {row['accepted']} | "
                      f"{row['throughput_rps']:.2f} | {format_ms(http['p50'])} | {format_ms(http['p95'])} | "
                      f"{row['rejected']} |", flush=True)
                if json_out is not None:
                    row["requests"] = [asdict(sample) for sample in samples]
                results.append(row)
    print_diagnostics(results)
    if json_out is not None:
        config = asdict(settings)
        del config["mode"]
        report = {
            "schema_version": 1,
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": {"name": MODEL, "revision": REVISION, "device": "cpu"},
            "git": git,
            "machine": machine,
            "settings": {**config, "repeats": repeats, "driver": "separate_process"},
            "runs": results,
        }
        write_report(json_out, report)
        print(f"\nJSON report saved to {json_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare single and batched CPU embedding inference.")
    parser.add_argument("--repeats", type=int, default=1, help="runs per traffic pattern and mode (default: 1)")
    defaults = Settings()
    parser.add_argument("--max-batch-size", type=int, default=defaults.max_batch_size, help="batch limit (default: 8)")
    parser.add_argument("--max-wait-ms", type=int, default=defaults.max_wait_ms, help="batch deadline (default: 10 ms)")
    parser.add_argument("--queue-capacity", type=int, default=defaults.queue_capacity, help="queue slots (default: 24)")
    parser.add_argument("--cpu-threads", type=int, default=defaults.cpu_threads, help="PyTorch CPU threads (default: 2)")
    parser.add_argument("--json-out", type=Path, help="write summaries and raw request samples to this JSON file")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    try:
        settings = Settings(max_batch_size=args.max_batch_size, max_wait_ms=args.max_wait_ms,
                            queue_capacity=args.queue_capacity, cpu_threads=args.cpu_threads)
    except ValueError as exc:
        parser.error(str(exc))
    asyncio.run(benchmark(args.repeats, settings=settings, json_out=args.json_out))


if __name__ == "__main__":
    main()
