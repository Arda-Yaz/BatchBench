import asyncio
import threading
import unittest
from collections import Counter
from contextlib import asynccontextmanager
from time import perf_counter

import httpx

from batchbench.app import Settings, create_app
from batchbench.batching import Encoder


@asynccontextmanager
async def client_for(settings: Settings, encoder: Encoder, *, measure=False, raise_app_exceptions=True):
    app = create_app(settings, encoder, measure=measure)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client, app


def fake_vectors(texts: list[str]) -> list[list[float]]:
    return [[float(text.split()[0])] for text in texts]


class EmbedTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_batches_keep_each_requests_own_embedding(self):
        calls = []

        def encode(texts):
            calls.append(texts)
            return fake_vectors(texts)

        settings = Settings(mode="batch", max_batch_size=3, max_wait_ms=5_000)
        texts = ["4 first", "8 second request", "1 third", "6 fourth", "2 fifth request", "9 last"]
        async with client_for(settings, encode, measure=True) as (client, _):
            async with asyncio.timeout(2):
                responses = await asyncio.gather(
                    *(client.post("/embed", json={"text": text}) for text in texts)
                )
        self.assertEqual([len(batch) for batch in calls], [3, 3])
        self.assertEqual(Counter(response.headers["X-BatchBench-Batch"] for response in responses),
                         {"1:3:full": 3, "2:3:full": 3})
        for response, expected in zip(responses, fake_vectors(texts), strict=True):
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"embedding": expected})

    async def test_deadline_flushes_a_partial_batch(self):
        calls = []

        def encode(texts):
            calls.append((texts, perf_counter()))
            return fake_vectors(texts)

        settings = Settings(mode="batch", max_batch_size=4, max_wait_ms=40)
        async with client_for(settings, encode, measure=True) as (client, _):
            start = perf_counter()
            response = await asyncio.wait_for(client.post("/embed", json={"text": "5 lone"}), 2)
        self.assertEqual([texts for texts, _ in calls], [["5 lone"]])
        self.assertGreaterEqual(calls[0][1] - start, 0.040)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"embedding": [5.0]})
        self.assertEqual(response.headers["X-BatchBench-Batch"], "1:1:timeout")
        phases = dict(item.strip().split(";dur=") for item in response.headers["Server-Timing"].split(","))
        self.assertEqual(phases.keys(), {"queue", "batch_wait", "executor_wait", "inference", "server"})
        self.assertTrue(all(float(duration) >= 0 for duration in phases.values()))
        self.assertGreaterEqual(float(phases["server"]), float(phases["inference"]))

    async def test_full_queue_rejects_new_requests_in_both_modes(self):
        for mode in ("single", "batch"):
            with self.subTest(mode=mode):
                await self.check_rejection(mode)

    async def check_rejection(self, mode: str):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()

        def encode(texts):
            if texts == ["1 running"]:
                loop.call_soon_threadsafe(started.set)
                if not release.wait(5):
                    raise TimeoutError("Test failed to release the encoder")
            return fake_vectors(texts)

        settings = Settings(mode=mode, max_batch_size=2, max_wait_ms=15, queue_capacity=1)
        async with client_for(settings, encode) as (client, app):
            try:
                async with asyncio.timeout(2):
                    first = asyncio.create_task(client.post("/embed", json={"text": "1 running"}))
                    await started.wait()
                    second = asyncio.create_task(client.post("/embed", json={"text": "2 queued"}))
                    while not app.state.batcher.queue.full():
                        await asyncio.sleep(0.001)
                    rejected = await client.post("/embed", json={"text": "3 rejected"})
                    self.assertEqual(rejected.status_code, 503)
                    self.assertEqual(rejected.json(), {"detail": "Embedding queue is full"})
            finally:
                release.set()
            responses = await asyncio.wait_for(asyncio.gather(first, second), 2)
            self.assertEqual([response.status_code for response in responses], [200, 200])
            self.assertEqual([response.json() for response in responses],
                             [{"embedding": [1.0]}, {"embedding": [2.0]}])
            for response in responses:
                self.assertNotIn("Server-Timing", response.headers)

    async def test_encoder_failure_allows_the_next_batch_to_run(self):
        def encode(texts):
            if "1 fails" in texts:
                raise RuntimeError("test encoder failure")
            return fake_vectors(texts)

        settings = Settings(mode="batch", max_batch_size=2, max_wait_ms=5_000)
        async with client_for(settings, encode, raise_app_exceptions=False) as (client, _):
            async with asyncio.timeout(2):
                failed = await asyncio.gather(
                    client.post("/embed", json={"text": "1 fails"}),
                    client.post("/embed", json={"text": "2 same batch"}),
                )
                recovered = await asyncio.gather(
                    client.post("/embed", json={"text": "3 next"}),
                    client.post("/embed", json={"text": "4 next"}),
                )
        self.assertEqual([response.status_code for response in failed], [500, 500])
        self.assertEqual([response.status_code for response in recovered], [200, 200])
        self.assertEqual([response.json() for response in recovered],
                         [{"embedding": [3.0]}, {"embedding": [4.0]}])

    async def test_cancelled_request_leaves_its_batch_mate_untouched(self):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()

        def encode(texts):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(5):
                raise TimeoutError("Test failed to release the encoder")
            return fake_vectors(texts)

        settings = Settings(mode="batch", max_batch_size=2, max_wait_ms=5_000)
        async with client_for(settings, encode) as (client, _):
            cancelled = asyncio.create_task(client.post("/embed", json={"text": "1 cancelled"}))
            survivor = asyncio.create_task(client.post("/embed", json={"text": "2 survives"}))
            try:
                async with asyncio.timeout(2):
                    await started.wait()
                    cancelled.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await cancelled
            finally:
                release.set()
            response = await asyncio.wait_for(survivor, 2)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"embedding": [2.0]})
