# BatchBench

BatchBench compares two ways to serve CPU embeddings with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). `POST /embed` accepts `{"text":"hello"}` and returns a JSON object with a 384-number `embedding` array. `single` encodes one request at a time. `batch` dispatches when the batch is full or the oldest request reaches its wait deadline. Both modes return HTTP `503` when the waiting queue is full. Queue capacity excludes the batch already collected by the worker or in inference.

## Run

With [uv](https://docs.astral.sh/uv/) installed, run the benchmark from the repository root. The first run installs dependencies and downloads the model.

```sh
uv run --python 3.12 --extra model python -m batchbench.benchmark
```

Append `--repeats 4` to replay each traffic pattern four times per mode. The benchmark alternates which mode runs first and prints one row per run, traffic pattern, and mode.

Set `BATCHBENCH_MODE` to `single` (default) or `batch` to choose the mode for the standalone endpoint.

```sh
uv run --python 3.12 --extra model uvicorn batchbench.app:create_app --factory
```

Optional environment variables are `BATCHBENCH_MAX_BATCH_SIZE` (8), `BATCHBENCH_MAX_WAIT_MS` (10), `BATCHBENCH_QUEUE_CAPACITY` (24), and `BATCHBENCH_CPU_THREADS` (2). The benchmark uses those defaults for every run.

## Benchmark

Each mode receives the same fixed texts at the same scheduled offsets over loopback HTTP. Sparse traffic sends 32 requests, one every 80 ms. Burst traffic sends four groups of 64 concurrent requests at 250 ms intervals. Both modes share a loaded model with two PyTorch CPU threads and a 24-slot waiting queue. Model loading, server startup, and warm-up occur before timing.

Throughput counts HTTP 200 responses per second from the first scheduled arrival until the last response finishes, including gaps between arrivals. Nearest-rank p50 and p95 use successful requests from HTTP client send through response decoding. Rejections count queue-full HTTP 503 responses.

Measured on 2026-12-13 on an AMD Ryzen 5 7600 (Windows 11, Python 3.12.14, PyTorch 2.7.1+cpu).

| Traffic | Mode | Offered | OK | OK req/s | p50 ms | p95 ms | Rejected |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sparse | single | 32 | 32 | 12.72 | 11.98 | 14.76 | 0 |
| sparse | batch | 32 | 32 | 12.65 | 26.30 | 28.94 | 0 |
| burst | single | 256 | 89 | 45.05 | 940.17 | 1532.24 | 167 |
| burst | batch | 256 | 243 | 90.06 | 787.89 | 2117.97 | 13 |

Batching added 14.32 ms to sparse p50. In the burst run it doubled successful throughput and rejected 154 fewer requests. Burst p95 rose from 1.53 s to 2.12 s, with percentiles calculated over the requests each mode accepted.

## Tests

```sh
uv run --python 3.12 python -m unittest discover -s tests -v
```

CI installs the base package and uses a fake encoder to check request-to-vector routing, deadline flush, and queue rejection in both modes.
