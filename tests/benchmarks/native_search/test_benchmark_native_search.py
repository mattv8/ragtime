import asyncio
import io
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from scripts import benchmark_native_search as bench


class BenchmarkTests(unittest.TestCase):
    def test_distinct_reproducible_mixed_corpus(self) -> None:
        docs = [bench.fixture(i) for i in range(10_001)]
        self.assertEqual(len({doc for doc, _ in docs}), 10_001)
        self.assertEqual(docs[-1], bench.fixture(10_000))
        self.assertTrue(any("def " in doc for doc, _ in docs))
        self.assertTrue(any("def " not in doc for doc, _ in docs))

    def test_invalid_workloads_rejected_before_running(self) -> None:
        for args in (["--size", "0"], ["--size", "100000000"], ["--batch-size", "-1"], ["--batch-size", "129"], ["--queries", "257"], ["--mode", "embedding"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bench.parse_args(args)

    def test_nearest_rank_including_tail(self) -> None:
        self.assertEqual(bench.percentiles(list(range(100, 0, -1))), {"p50": 50, "p95": 95, "p99": 99})

    def test_text_search_uses_no_model(self) -> None:
        with patch.object(bench, "load_adapter", side_effect=AssertionError):
            report = asyncio.run(bench.run(bench.parse_args(["--size", "32"])))
        self.assertEqual(report["quality"]["recall_at_5"], 1)
        self.assertIsNone(report["final_device"])
        self.assertIsNone(report["final_provider"])
        self.assertIsNone(report["queue_wait_total_ms"])
        if sys.platform in {"linux", "darwin"}:
            self.assertGreater(report["peak_rss_bytes"], 0)
        else:
            self.assertIsNone(report["peak_rss_bytes"])

    def test_unsupported_platform_reports_unavailable_peak_rss(self) -> None:
        with patch.object(bench, "sys", SimpleNamespace(platform="win32")), patch.object(bench, "load_adapter", side_effect=AssertionError):
            report = asyncio.run(bench.run(bench.parse_args(["--size", "8"])))
        self.assertIsNone(report["peak_rss_bytes"])
        self.assertIsNone(report["queue_wait_total_ms"])


class EmbeddingTests(unittest.IsolatedAsyncioTestCase):
    async def test_overlapping_queries_partial_batch_and_actual_ranking(self) -> None:
        started = asyncio.Event()
        queried = asyncio.Event()

        async def documents(texts: list[str]) -> list[list[float]]:
            started.set()
            await asyncio.wait_for(queried.wait(), 1)
            return [[1.0, 0.0] for _ in texts]

        async def query(text: str) -> list[float]:
            await asyncio.wait_for(started.wait(), 1)
            queried.set()
            return [1.0, 0.0]

        args = bench.parse_args(["--mode", "embedding", "--asset-dir", ".", "--size", "8", "--batch-size", "3"])
        with patch.object(bench, "load_adapter") as load:
            adapter = load.return_value
            adapter.aembed_documents = AsyncMock(side_effect=documents)
            adapter.aembed_query = AsyncMock(side_effect=query)
            adapter.aclose = AsyncMock()
            adapter.status.return_value = {"device": "cpu", "provider": "CPUExecutionProvider", "queue_wait_total_ms": 42, "queue_wait_ms": 3, "batches": 6}
            report = await bench.run(args)
        load.assert_called_once_with(Path("."))
        adapter.aclose.assert_awaited_once()
        self.assertEqual([len(call.args[0]) for call in adapter.aembed_documents.await_args_list], [3, 3, 2])
        self.assertEqual(report["final_device"], "cpu")
        self.assertEqual(report["final_provider"], "CPUExecutionProvider")
        self.assertEqual(report["queue_wait_total_ms"], 42)
        self.assertEqual(report["last_queue_wait_ms"], 3)
        self.assertEqual(report["scheduler_batches"], 6)
        self.assertGreater(report["documents_per_second"], 0)
        self.assertLess(report["quality"]["recall_at_1"], 1)
        self.assertEqual(report["queries"], 3)

    async def test_cpu_to_cuda_switch_reports_final_status_without_inventing_device_history(self) -> None:
        batches = 0

        async def documents(texts: list[str]) -> list[list[float]]:
            nonlocal batches
            batches += 1
            return [[1.0, 0.0] for _ in texts]

        def status() -> dict[str, str | int]:
            device, provider = ("cpu", "CPUExecutionProvider") if batches < 2 else ("cuda", "CUDAExecutionProvider")
            return {"device": device, "provider": provider, "queue_wait_total_ms": 0, "queue_wait_ms": 0, "batches": batches}

        args = bench.parse_args(["--mode", "embedding", "--asset-dir", ".", "--size", "4", "--batch-size", "2"])
        with patch.object(bench, "load_adapter") as load:
            adapter = load.return_value
            adapter.aembed_documents = documents
            adapter.aembed_query = AsyncMock(return_value=[1.0, 0.0])
            adapter.aclose = AsyncMock()
            adapter.status.side_effect = status
            report = await bench.run(args)
        self.assertEqual(report["final_device"], "cuda")
        self.assertEqual(report["final_provider"], "CUDAExecutionProvider")
        self.assertTrue({"measured_device", "unmeasured_devices", "provider"}.isdisjoint(report))

    async def test_closes_on_inference_error(self) -> None:
        args = bench.parse_args(["--mode", "embedding", "--asset-dir", ".", "--size", "1"])
        with patch.object(bench, "load_adapter") as load:
            adapter = load.return_value
            adapter.aembed_documents = AsyncMock(side_effect=ValueError("bad pack"))
            adapter.aembed_query = AsyncMock(return_value=[1.0])
            adapter.aclose = AsyncMock()
            with self.assertRaisesRegex(ValueError, "bad pack"):
                await bench.run(args)
            adapter.aclose.assert_awaited_once()
