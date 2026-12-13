# BatchBench

BatchBench compares two ways to serve CPU embeddings with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). `POST /embed` accepts `{"text":"hello"}` and returns a JSON object with a 384-number `embedding` array. `single` encodes one request at a time. `batch` dispatches when the batch is full or the oldest request reaches its wait deadline. Both modes return HTTP `503` when the waiting queue is full. Queue capacity excludes the batch already collected by the worker or in inference.

## Run

With [uv](https://docs.astral.sh/uv/) installed, run the benchmark from the repository root. The first run installs dependencies and downloads the model.

```sh
uv run --python 3.12 --extra model python -m batchbench.benchmark
```

Use `--repeats` to replay each traffic pattern multiple times per mode. The benchmark alternates which mode runs first. Set `--max-batch-size`, `--max-wait-ms`, `--queue-capacity`, or `--cpu-threads` to compare configurations. This example writes a JSON report with per-request measurements, batch counts, settings, model revision, and the Git commit and dirty-tree status when available.

```sh
uv run --python 3.12 --extra model python -m batchbench.benchmark --repeats 2 --max-batch-size 4 --max-wait-ms 5 --queue-capacity 24 --cpu-threads 2 --json-out results.json
```

Set `BATCHBENCH_MODE` to `single` (default) or `batch` to choose the mode for the standalone endpoint.

```sh
uv run --python 3.12 --extra model uvicorn batchbench.app:create_app --factory
```

Optional server environment variables are `BATCHBENCH_MAX_BATCH_SIZE` (8), `BATCHBENCH_MAX_WAIT_MS` (10), `BATCHBENCH_QUEUE_CAPACITY` (24), and `BATCHBENCH_CPU_THREADS` (2). The benchmark starts with the same defaults and uses its own command-line options.

## Benchmark

The load generator runs in a separate process and sends the same fixed texts at the same scheduled offsets to each mode over loopback HTTP. Sparse traffic sends 32 requests, one every 80 ms. Burst traffic sends four groups of 64 concurrent requests at 250 ms intervals. Both modes share a loaded model and use the same CPU and queue settings. Model loading, server startup, and warm-up occur before timing.

Throughput counts HTTP 200 responses per second from the first scheduled arrival until the last response finishes, including gaps between arrivals. Nearest-rank p50 and p95 use successful requests from HTTP client send through response decoding. Rejections count queue-full HTTP 503 responses.

The diagnostics table shows p95 for the delay from scheduled arrival to HTTP send, then the server-side queue, batch assembly, executor wait, and encoder stages. Server time spans queue admission through embedding availability in the handler. Send delay uses every offered request. Server stages use successful requests. Each histogram counts encoder calls once by batch size. `Full` means the worker collected its configured capacity, including size one in single mode. `Timeout` means a partial batch dispatched once its oldest request's wait expired.

Measured on 2026-12-13 on an AMD Ryzen 5 7600 (Windows 11, Python 3.12.14, PyTorch 2.7.1+cpu) with `--repeats 2` and default batch, queue, and CPU settings. Throughput and latency columns show medians of the two run-level values. Request counts are per run.

| Traffic | Mode | Offered | OK | OK req/s | HTTP p50 ms | HTTP p95 ms | Server p95 ms | Rejected |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sparse | single | 32 | 32 | 12.78 | 13.15 | 15.44 | 10.51 | 0 |
| sparse | batch | 32 | 32 | 12.71 | 26.65 | 30.11 | 25.17 | 0 |
| burst | single | 256 | 256 | 81.56 | 1271.58 | 2564.51 | 108.41 | 0 |
| burst | batch | 256 | 256 | 81.98 | 1173.04 | 2625.34 | 35.91 | 0 |

Batching raised median sparse HTTP p50 from 13.15 to 26.65 ms. During bursts, it reduced median server p95 from 108.41 to 35.91 ms. HTTP p95 was about 2.6 s in both modes, so the measured server interval accounts for only part of the end-to-end delay.

## Tests

```sh
uv run --python 3.12 python -m unittest discover -s tests -v
```

CI installs the base package and uses a fake encoder to check response routing, deadline flush, queue rejection, recovery after an encoder error, and cancellation of one request during a batch. The tests also check benchmark response handling and batch-count aggregation.
