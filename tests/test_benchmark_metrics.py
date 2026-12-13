import unittest
from time import perf_counter

import httpx

from batchbench.benchmark import embed
from batchbench.benchmark_metrics import SERVER_PHASES, BatchSample, RequestSample, summarize


class BenchmarkMetricsTests(unittest.TestCase):
    def test_summary_counts_batches_once_and_excludes_rejections_from_http_percentiles(self):
        server = dict.fromkeys(SERVER_PHASES, 3.0)
        full = BatchSample(2, 2, "full")
        partial = BatchSample(3, 1, "timeout")
        summary = summarize([
            RequestSample(0, 1, 10, 200, server, full),
            RequestSample(0, 3, 20, 200, server, full),
            RequestSample(0, 6, 30, 200, server, partial),
            RequestSample(0, 9, 100, 503, {}),
        ], elapsed=0.5)
        self.assertEqual(summary["batch_sizes"], {"full": {2: 1}, "timeout": {1: 1}})
        self.assertEqual((summary["offered"], summary["accepted"], summary["rejected"]), (4, 3, 1))
        self.assertEqual(summary["throughput_rps"], 6)
        self.assertEqual(summary["latency_ms"]["http"], {"p50": 20, "p95": 30})
        self.assertEqual(summary["latency_ms"]["send_delay"], {"p50": 3, "p95": 9})

    def test_summary_without_successes_has_no_server_or_http_percentiles(self):
        summary = summarize([RequestSample(0, 1, 10, 503, {})], elapsed=0.5)
        self.assertEqual(summary["latency_ms"]["http"], {"p50": None, "p95": None})
        self.assertEqual(summary["latency_ms"]["inference"], {"p50": None, "p95": None})
        self.assertEqual(summary["batch_sizes"], {"full": {}, "timeout": {}})


class BenchmarkHttpTests(unittest.IsolatedAsyncioTestCase):
    async def test_plaintext_errors_are_not_queue_rejections(self):
        for status in (500, 503):
            with self.subTest(status=status):
                transport = httpx.MockTransport(lambda request: httpx.Response(status, text="Unexpected error"))
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    with self.assertRaises(httpx.HTTPStatusError) as raised:
                        await embed(client, "hello", perf_counter(), 0)
                self.assertEqual(raised.exception.response.status_code, status)
