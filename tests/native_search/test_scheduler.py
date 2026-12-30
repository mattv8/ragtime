import asyncio
import threading
import time
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

from ragtime.indexer.resource_governor import IndexingResourceGovernor, MiB, ResourceLimitError, ResourceRequest, _Metrics
from ragtime.search import scheduler


class RecordingInference:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.resume = threading.Event()
        self.resume.set()
        self.unloaded = threading.Event()
        self.calls: list[list[str]] = []
        self.threads: list[int] = []
        self.device = "cpu"
        self.probes: list[int] = []
        self.calibrating = threading.Event()
        self.finish = threading.Event()
        self.finish.set()
        self.selection = "cuda"

    def factory(self, threads: int) -> "RecordingInference":
        self.threads.append(threads)
        self.device = "cpu"
        self.unloaded.clear()
        return self

    def status(self) -> dict[str, Any]:
        return {"loaded": not self.unloaded.is_set(), "device": self.device, "threads": self.threads[-1], "calibration_pending": not self.probes}

    def calibrate(self) -> None:
        self.probes.append(len(self.calls))
        self.calibrating.set()
        if not self.finish.wait(5):
            raise TimeoutError
        self.device = self.selection

    def unload(self) -> None:
        self.unloaded.set()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        self.entered.set()
        if not self.resume.wait(3):
            raise TimeoutError
        return [[float(len(text))] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class SchedulerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.metrics = _Metrics(time.monotonic(), 4096 * MiB, 3000 * MiB, cpu_capacity=8.0)
        self.governor = IndexingResourceGovernor(sampler=lambda: self.metrics)
        self.enterContext(patch("ragtime.indexer.resource_governor.resource_governor", self.governor))
        self.model = RecordingInference()
        self.candidate = RecordingInference()
        self.instances: list[RecordingInference] = []
        self.factory = self.create_model
        self.worker = scheduler.EmbeddingScheduler(self.factory)
        self.addAsyncCleanup(self.worker.close)
        self.addCleanup(self.model.resume.set)
        self.addCleanup(self.candidate.finish.set)

    def create_model(self, threads: int) -> RecordingInference:
        prepared = [self.model, self.candidate]
        model = prepared[len(self.instances)] if len(self.instances) < len(prepared) else RecordingInference()
        self.instances.append(model)
        return model.factory(threads)

    async def block_first_batch(self) -> asyncio.Task[list[list[float]]]:
        self.model.resume.clear()
        task = asyncio.create_task(self.worker.embed_documents(["first"]))
        self.assertTrue(await asyncio.to_thread(self.model.entered.wait, 2))
        return task

    async def test_lazy_padded_token_budget_order_and_idle_unload(self) -> None:
        self.assertFalse(self.worker.status()["loaded"])
        self.assertEqual(await self.worker.embed_documents([]), [])
        self.assertFalse(self.model.threads)
        texts = ["a" * 2048] + ["x" * size for size in range(1, 17)]
        with patch.object(scheduler, "_IDLE_SECONDS", 0):
            self.assertEqual(await self.worker.embed_documents(texts), [[float(len(text))] for text in texts])
            self.assertTrue(await asyncio.to_thread(self.model.unloaded.wait, 2))
        self.assertLessEqual(len(self.model.calls[0]), 4)
        self.assertEqual(self.model.threads, [2])
        self.assertFalse(self.worker.status()["loaded"])
        self.assertEqual(self.worker.status()["batches"], len(self.model.calls))

    async def test_backpressure_and_bounded_query_priority(self) -> None:
        first = await self.block_first_batch()
        docs = [asyncio.create_task(self.worker.embed_documents([str(i)])) for i in range(40)]
        queries = [asyncio.create_task(self.worker.embed_query("query")) for _ in range(8)]
        await asyncio.sleep(0)
        self.assertLess(self.worker.status()["queue_depth"], len(docs))
        self.model.resume.set()
        await asyncio.gather(first, *docs, *queries)
        self.assertEqual(self.model.calls[1], ["query"])
        self.assertLess(self.model.calls.index(["0"]), 9)
        self.assertEqual([call for call in self.model.calls[1:] if call != ["query"]], [[str(i)] for i in range(40)])
        self.assertGreater(self.worker.status()["queue_wait_total_ms"], 0)

    async def test_cancellation_and_close_drain_running_batch_but_skip_cancelled_waiter(self) -> None:
        active = await self.block_first_batch()
        queued = asyncio.create_task(self.worker.embed_query("skip"))
        await asyncio.sleep(0)
        queued.cancel()
        active.cancel()
        closing = asyncio.create_task(self.worker.close())
        await asyncio.sleep(0)
        active.cancel()
        self.assertFalse(closing.done())
        self.assertFalse(active.done())
        self.assertFalse(self.model.unloaded.is_set())
        self.model.resume.set()
        for task in (active, queued):
            with self.assertRaises(asyncio.CancelledError):
                await task
        await closing
        self.assertTrue(self.model.unloaded.is_set())
        self.assertEqual(self.model.calls, [["first"]])
        self.assertEqual(self.governor.snapshot()["committed_bytes"], 0)
        with self.assertRaises(RuntimeError):
            await self.worker.embed_query("late")

    async def test_cross_loop_competitor_waits_for_accelerator_and_releases_old_session(self) -> None:
        first = await self.block_first_batch()
        other = RecordingInference()
        submitted = threading.Event()

        async def run() -> None:
            worker = scheduler.EmbeddingScheduler(other.factory)
            try:
                asyncio.get_running_loop().call_soon(submitted.set)
                await worker.embed_query("other")
                self.assertTrue(self.model.unloaded.is_set())
            finally:
                await worker.close()

        competitor = asyncio.create_task(asyncio.to_thread(asyncio.run, run()))
        self.assertTrue(await asyncio.to_thread(submitted.wait, 2))
        self.assertFalse(other.entered.is_set())
        self.model.resume.set()
        await asyncio.gather(first, competitor)
        self.assertEqual(other.calls, [["other"]])

    async def test_pressure_reduces_native_threads(self) -> None:
        self.metrics.pressure = True
        await self.worker.embed_query("pressure")
        self.assertEqual(self.model.threads, [1])

    async def test_short_index_refresh_does_not_pay_for_device_calibration(self) -> None:
        for _ in range(5):
            await self.worker.embed_documents(["manual"] * 8)
        self.assertEqual(self.instances, [self.model])
        self.assertEqual(self.worker.status()["device"], "cpu")

    async def start_blocked_trial(self) -> None:
        self.candidate.finish.clear()
        await self.worker.embed_documents(["doc"] * 512)
        await self.worker.embed_query("interactive")
        self.assertEqual(self.instances, [self.model])
        await self.worker.embed_documents(["next"])
        self.assertTrue(await asyncio.to_thread(self.candidate.calibrating.wait, 2))

    async def test_queries_finish_during_blocked_trial_and_success_replaces_cpu(self) -> None:
        await self.start_blocked_trial()
        self.assertEqual(self.candidate.calls, [["local search"]])
        self.assertEqual(self.candidate.threads, [2])
        self.assertEqual(self.governor.snapshot()["committed_bytes"], 1024 * MiB)
        self.assertEqual(self.governor._unmaterialized_reservations(), 1024 * MiB)
        self.model.resume.clear()
        self.model.entered.clear()
        task = asyncio.create_task(self.worker.embed_query("query"))
        self.assertTrue(await asyncio.to_thread(self.model.entered.wait, 2))
        self.assertEqual(self.governor.snapshot()["committed_bytes"], (1024 + 384) * MiB)
        self.assertEqual(self.governor._native_cpu, 2)
        self.model.resume.set()
        self.assertEqual(await asyncio.wait_for(task, 1), [5.0])
        self.assertFalse(self.candidate.finish.is_set())
        self.candidate.finish.set()
        self.assertTrue(await asyncio.to_thread(self.model.unloaded.wait, 2))
        await self.worker.embed_documents(["more"] * 64)
        self.assertEqual(self.instances, [self.model, self.candidate])
        self.assertEqual(self.worker.status()["device"], "cuda")
        self.metrics.pressure = True
        await self.worker.embed_query("fallback")
        self.assertEqual(self.worker.status()["device"], "cpu")
        self.assertEqual(self.instances[-1].threads, [1])

    async def test_no_speedup_disposes_candidate_and_never_reprobes_hot_session(self) -> None:
        self.candidate.selection = "cpu"
        await self.worker.embed_documents(["long"] * 640)
        self.assertTrue(await asyncio.to_thread(self.candidate.unloaded.wait, 2))
        for _ in range(3):
            await self.worker.embed_documents(["more"])
        self.assertEqual(self.instances, [self.model, self.candidate])
        self.assertEqual(self.candidate.probes, [1])
        self.assertFalse(self.model.unloaded.is_set())
        self.assertEqual(self.governor.snapshot()["committed_bytes"], 0)

    async def test_close_drains_blocked_trial_even_if_close_is_cancelled(self) -> None:
        await self.start_blocked_trial()
        closing = asyncio.create_task(self.worker.close())
        await asyncio.sleep(0)
        closing.cancel()
        await asyncio.sleep(0)
        self.assertFalse(closing.done())
        self.candidate.finish.set()
        with self.assertRaises(asyncio.CancelledError):
            await closing
        self.assertTrue(self.candidate.unloaded.is_set())
        self.assertTrue(self.model.unloaded.is_set())
        self.assertEqual(self.governor.snapshot()["committed_bytes"], 0)

    async def test_new_pressure_during_trial_prevents_publication(self) -> None:
        await self.start_blocked_trial()
        self.metrics.pressure = True
        self.candidate.finish.set()
        self.assertTrue(await asyncio.to_thread(self.candidate.unloaded.wait, 2))
        self.assertEqual(self.worker.status()["device"], "cpu")

    async def test_trial_cannot_replace_another_pack(self) -> None:
        await self.start_blocked_trial()
        replacement = RecordingInference()
        other = scheduler.EmbeddingScheduler(replacement.factory)
        self.addAsyncCleanup(other.close)
        await other.embed_query("new pack")
        self.candidate.finish.set()
        self.assertTrue(await asyncio.to_thread(self.candidate.unloaded.wait, 2))
        self.assertTrue(self.model.unloaded.is_set())
        self.assertTrue(other.status()["loaded"])
        self.assertEqual(other.status()["device"], "cpu")

    async def test_trial_capacity_is_additive_and_credits_an_outer_primary_lease(self) -> None:
        self.metrics.cpu_capacity = 6
        self.metrics.system_available_bytes = (512 + 384 + 1024) * MiB
        await self.governor.start()
        self.addAsyncCleanup(self.governor.stop)
        self.governor._worker_target = 4
        request = ResourceRequest("outer", "embedding", 384 * MiB, cpu_slots=2)
        async with self.governor.acquire(request):
            await self.start_blocked_trial()
            self.assertEqual(self.governor.snapshot()["committed_bytes"], (384 + 1024) * MiB)
            self.assertEqual(self.governor._trial_cpu, 2)
            self.assertFalse(self.governor.reserve_calibration(384 * MiB, 1024 * MiB))
            allowed, reason = self.governor._can_admit(ResourceRequest("other", "chunking", 0, cpu_slots=1))
            self.assertFalse(allowed)
            self.assertEqual(reason, "cpu_capacity")
            self.assertEqual(await self.worker.embed_query("query"), [5.0])

    async def test_below_threshold_expired_or_unhealthy_work_stays_on_cpu(self) -> None:
        with patch.object(scheduler, "_CALIBRATION_WINDOW", 0):
            await self.worker.embed_documents(["doc"] * 512)
            await self.worker.embed_documents(["expired"])
        await self.worker.embed_documents(["doc"] * 511)
        self.assertEqual(self.model.probes, [])
        self.metrics.system_available_bytes = 1700 * MiB
        await self.worker.embed_documents(["low memory"])
        await self.wait_for_trial()
        self.metrics.system_available_bytes = 3000 * MiB
        self.metrics.cpu_capacity = 4.0
        await self.worker.embed_documents(["only three slots"])
        await self.wait_for_trial()
        self.metrics.cpu_capacity = 8.0
        self.metrics.pressure = True
        await self.worker.embed_documents(["under pressure"])
        await self.worker.embed_documents(["still under pressure"])
        await self.wait_for_trial()
        self.assertEqual(self.model.probes, [])
        self.assertFalse(self.candidate.probes)

    async def wait_for_trial(self) -> None:
        if self.worker._trial:
            await asyncio.wait_for(self.worker._trial, 2)

    async def test_same_factory_transfers_residency_and_recent_work_without_unload(self) -> None:
        other = scheduler.EmbeddingScheduler(self.factory)
        self.addAsyncCleanup(other.close)
        await self.worker.embed_documents(["doc"] * 512)
        await asyncio.to_thread(asyncio.run, other.embed_query("bridge"))
        self.assertFalse(self.worker.status()["loaded"])
        self.assertTrue(other.status()["loaded"])
        self.candidate.finish.clear()
        await self.worker.embed_documents(["more"])
        self.assertTrue(await asyncio.to_thread(self.candidate.calibrating.wait, 2))
        await other.close()
        self.assertFalse(self.model.unloaded.is_set())
        self.assertEqual(self.model.threads, [2])
        self.assertEqual(len(self.candidate.probes), 1)
        self.candidate.finish.set()
        await self.worker.close()
        self.assertTrue(self.model.unloaded.is_set())

    async def test_cancelled_waiter_does_not_count_another_scheduler_queue(self) -> None:
        first = await self.block_first_batch()
        other = scheduler.EmbeddingScheduler(RecordingInference().factory)
        self.addAsyncCleanup(other.close)
        waiting = asyncio.create_task(other.embed_query("query"))
        cancelled = asyncio.create_task(self.worker.embed_query("skip"))
        await asyncio.sleep(0)
        cancelled.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await cancelled
        self.assertEqual(self.worker.status()["queue_depth"], 0)
        self.assertEqual(other.status()["queue_depth"], 1)
        self.model.resume.set()
        await asyncio.gather(first, waiting)

    async def test_insufficient_headroom_prevents_cold_load(self) -> None:
        self.metrics.system_available_bytes = 510 * MiB
        with self.assertRaises(ResourceLimitError):
            await self.worker.embed_query("no space")
        self.assertFalse(self.model.threads)

    async def test_unavailable_desktop_sampler_preserves_fail_closed_governor_policy(self) -> None:
        self.metrics = _Metrics(time.monotonic())
        with self.assertRaises(ResourceLimitError) as error:
            await self.worker.embed_query("offline")
        self.assertEqual(error.exception.reason, "metrics_unavailable")
        self.assertFalse(self.model.threads)

    async def test_single_slot_outer_lease_is_reused_and_not_double_charged(self) -> None:
        self.metrics.cpu_capacity = 0.5
        await self.governor.start()
        self.addAsyncCleanup(self.governor.stop)
        request = ResourceRequest("outer", "embedding", 400 * MiB, cpu_slots=1, provider_key="builtin")
        async with self.governor.acquire(request):
            result = await asyncio.wait_for(self.worker.embed_query("nested"), 2)
            self.assertEqual(result, [6.0])
            self.assertEqual(self.model.threads, [1])
            self.assertEqual(self.governor.snapshot()["committed_bytes"], 400 * MiB)

    async def start_single_slot(self) -> None:
        self.metrics.cpu_capacity = 1
        await self.governor.start()
        self.addAsyncCleanup(self.governor.stop)

    def observe_native_contention(self) -> asyncio.Event:
        loop = asyncio.get_running_loop()
        blocked = asyncio.Event()
        admission = self.governor.native_embedding

        @contextmanager
        def observed(*args: Any, **kwargs: Any) -> Iterator[tuple[int, bool]]:
            with admission(*args, **kwargs) as result:
                if not result[0]:
                    loop.call_soon_threadsafe(blocked.set)
                yield result

        self.enterContext(patch.object(self.governor, "native_embedding", observed))
        return blocked

    def observe_shared_waiter(self) -> asyncio.Event:
        queued = asyncio.Event()
        grant = self.governor._grant_waiters

        def observed() -> None:
            grant()
            if any(waiter.request.kind == "shared" for waiter in self.governor._waiters):
                queued.set()

        self.enterContext(patch.object(self.governor, "_grant_waiters", observed))
        return queued

    async def test_downgrade_retains_memory_and_unblocks_one_slot(self) -> None:
        await self.start_single_slot()
        blocked = self.observe_native_contention()
        request = ResourceRequest("private", "index_loading", 128 * MiB, cpu_slots=1, kind="index_load")
        async with self.governor.acquire(request) as lease:
            lease.report_resident_bytes(100 * MiB)
            native = asyncio.create_task(self.worker.embed_query("waiting"))
            try:
                await asyncio.wait_for(blocked.wait(), 1)
                self.assertFalse(native.done())
                await lease.release_cpu()
                await lease.release_cpu()
                self.assertEqual(await asyncio.wait_for(native, 1), [7.0])
                self.assertEqual(request.cpu_slots, 1)
                self.assertEqual(lease.request.cpu_slots, 0)
                self.assertEqual(self.governor.snapshot()["committed_bytes"], 128 * MiB)
                self.assertEqual(self.governor._unmaterialized_reservations(), 28 * MiB)
                self.metrics.system_available_bytes = (512 + 28 + 383) * MiB
                with self.assertRaises(ResourceLimitError):
                    await self.worker.embed_query("too little headroom")
            finally:
                native.cancel()
                await asyncio.gather(native, return_exceptions=True)
        self.assertEqual(self.governor.snapshot()["committed_bytes"], 0)

    async def test_cancel_downgraded_owner_releases_memory_but_not_a_new_cpu_lease(self) -> None:
        await self.start_single_slot()
        ready = asyncio.Event()

        async def resident() -> None:
            async with self.governor.acquire(ResourceRequest("snapshot", "index_loading", 100 * MiB, cpu_slots=1, kind="index_load")) as lease:
                await lease.release_cpu()
                ready.set()
                await asyncio.Event().wait()

        owner = asyncio.create_task(resident())
        try:
            await asyncio.wait_for(ready.wait(), 1)
            async with self.governor.acquire(ResourceRequest("next", "chunking", MiB, cpu_slots=1)):
                owner.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await owner
                self.assertEqual(self.governor.snapshot()["committed_bytes"], MiB)
                self.assertFalse(self.governor._can_admit(ResourceRequest("third", "chunking", 0, cpu_slots=1))[0])
        finally:
            owner.cancel()
            await asyncio.gather(owner, return_exceptions=True)
        self.assertEqual(self.governor.snapshot()["committed_bytes"], 0)

    async def test_native_gets_a_turn_before_ongoing_one_slot_backlog_drains(self) -> None:
        await self.start_single_slot()
        blocked = self.observe_native_contention()
        ordinary = ResourceRequest("busy", "chunking", MiB, cpu_slots=1)
        order: list[str] = []

        async def produce() -> None:
            for _ in range(8):
                async with self.governor.acquire(ordinary):
                    order.append("ordinary")
                    await asyncio.sleep(0)

        async def query() -> None:
            await self.worker.embed_query("urgent")
            order.append("query")

        async with self.governor.acquire(ordinary):
            producers = [asyncio.create_task(produce()) for _ in range(2)]
            native = asyncio.create_task(query())
            await asyncio.wait_for(blocked.wait(), 1)
        await asyncio.wait_for(asyncio.gather(native, *producers), 2)
        self.assertLess(order.index("query"), 16, order)
        self.assertEqual(order.count("ordinary"), 16)
        self.assertEqual(self.governor.snapshot()["committed_bytes"], 0)

    async def test_cancel_native_cpu_waiter_does_not_consume_or_strand_a_slot(self) -> None:
        await self.start_single_slot()
        queued = self.observe_shared_waiter()
        ordinary = ResourceRequest("busy", "chunking", MiB, cpu_slots=1)
        async with self.governor.acquire(ordinary):
            native = asyncio.create_task(self.worker.embed_query("cancel"))
            await asyncio.wait_for(queued.wait(), 1)
            native.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await native
            self.assertEqual(self.governor.snapshot()["committed_bytes"], MiB)
        async with asyncio.timeout(1):
            async with self.governor.acquire(ordinary):
                self.assertFalse(self.model.calls)
        self.assertEqual(self.governor.snapshot()["committed_bytes"], 0)

    async def test_cancellation_racing_cpu_grant_returns_the_slot_and_provider_credit(self) -> None:
        await self.start_single_slot()
        queued = self.observe_shared_waiter()
        ordinary = ResourceRequest("busy", "chunking", MiB, cpu_slots=1)
        async with self.governor.acquire(ordinary):
            native = asyncio.create_task(self.worker.embed_query("cancel"))
            await asyncio.wait_for(queued.wait(), 1)
        native.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await native
        self.assertFalse(self.governor._leases)
        self.assertFalse(any(self.governor._provider_active.values()))
        self.assertFalse(self.model.calls)
        async with asyncio.timeout(1):
            async with self.governor.acquire(ordinary):
                self.assertEqual(self.governor.snapshot()["committed_bytes"], MiB)

    async def test_bridge_waiter_releases_device_for_nested_owner_and_then_progresses(self) -> None:
        await self.start_single_slot()
        queued = self.observe_shared_waiter()
        acquired = asyncio.Event()

        async def owner() -> None:
            async with self.governor.acquire(ResourceRequest("outer", "embedding", 384 * MiB, cpu_slots=1)):
                acquired.set()
                await queued.wait()
                await self.worker.embed_query("holder")

        async def bridge() -> None:
            worker = scheduler.EmbeddingScheduler(self.factory)
            try:
                await worker.embed_query("bridge")
            finally:
                await worker.close()

        holder = asyncio.create_task(owner())
        await asyncio.wait_for(acquired.wait(), 1)
        await asyncio.wait_for(asyncio.gather(holder, asyncio.to_thread(asyncio.run, bridge())), 2)
        self.assertEqual(self.model.calls, [["holder"], ["bridge"]])
        self.assertFalse(self.governor._leases)
        self.assertEqual(self.governor.snapshot()["committed_bytes"], 0)

    async def test_ordinary_work_progresses_before_backlogged_native_batches_finish(self) -> None:
        await self.start_single_slot()
        first = await self.block_first_batch()
        native = [asyncio.create_task(self.worker.embed_documents([str(i)])) for i in range(16)]
        observed: list[int] = []

        async def ordinary() -> None:
            for _ in range(4):
                async with self.governor.acquire(ResourceRequest("ordinary", "chunking", MiB, cpu_slots=1)):
                    observed.append(len(self.model.calls))
                    await asyncio.sleep(0)

        producer = asyncio.create_task(ordinary())
        await asyncio.sleep(0)
        self.model.resume.set()
        await asyncio.wait_for(asyncio.gather(first, producer, *native), 2)
        self.assertLess(observed[0], len(self.model.calls))
        self.assertFalse(self.governor._leases)
        self.assertEqual(self.governor.snapshot()["committed_bytes"], 0)

    async def test_native_slot_blocks_other_indexing_until_drained(self) -> None:
        self.metrics.cpu_capacity = 1
        await self.governor.start()
        self.addAsyncCleanup(self.governor.stop)
        active = await self.block_first_batch()
        self.assertGreater(self.governor.snapshot()["committed_bytes"], 0)
        admitted = asyncio.Event()

        async def chunk() -> None:
            async with self.governor.acquire(ResourceRequest("job", "chunking", MiB, cpu_slots=1)):
                admitted.set()

        other = asyncio.create_task(chunk())
        await asyncio.sleep(0)
        self.assertFalse(admitted.is_set())
        self.model.resume.set()
        await active
        await asyncio.wait_for(other, 0.5)
        self.assertTrue(admitted.is_set())
