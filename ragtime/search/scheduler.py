"""Fair native embedding admission shared by the app and sync bridge loops."""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import copy_context
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar

_MAX_DOCUMENTS = 16
_PADDED_TOKENS = 2048
_QUERY_BURST = 4
_IDLE_SECONDS = 120
# BGE-small weights, cold session construction and bounded attention workspace.
_PEAK_BYTES = 384 * 1024 * 1024
_ACCELERATOR_PEAK_BYTES = 1024 * 1024 * 1024
# On a 32-row refresh, CoreML compilation alone can exceed all CPU work combined.
_CALIBRATION_DOCUMENTS = 512
_CALIBRATION_WINDOW = 60
_ACCELERATORS = {"cuda", "coreml", "directml"}
_T = TypeVar("_T")


class Inference(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...
    def calibrate(self) -> None: ...
    def unload(self) -> None: ...
    def status(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class _Batch(Generic[_T]):
    operation: Callable[[Inference], _T]
    documents: int = 0
    first: bool = False
    long_job: bool = False


def _batches(texts: list[str]) -> Iterator[list[str]]:
    batch: list[str] = []
    longest = 0
    for text in texts:
        # Estimate WordPiece cost without loading a second tokenizer. Account
        # for padding to the longest sequence and the pack's truncation cap.
        tokens = min(512, 2 + (len(text) + 2) // 3)
        if len(batch) == _MAX_DOCUMENTS or (len(batch) + 1) * max(longest, tokens) > _PADDED_TOKENS:
            yield batch
            batch = []
            longest = 0
        batch.append(text)
        longest = max(longest, tokens)
    if batch:
        yield batch


class _Device:
    """One default accelerator and its CPU fallback share a single execution slot.

    Only an independently admitted candidate may overlap the serving session.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.queries: deque[Future[None]] = deque()
        self.documents: deque[Future[None]] = deque()
        self.active: Future[None] | None = None
        self.burst = 0
        self.resident: EmbeddingScheduler | None = None
        self.attempted: Inference | None = None

    def _dispatch(self) -> None:
        if self.active or not (self.queries or self.documents):
            return
        if self.queries and (self.burst < _QUERY_BURST or not self.documents):
            self.active = self.queries.popleft()
            self.burst += 1
        else:
            self.active = self.documents.popleft()
            self.burst = 0
        self.active.set_result(None)

    @asynccontextmanager
    async def turn(self, query: bool, owner: EmbeddingScheduler | None = None) -> AsyncIterator[None]:
        queue = self.queries if query else self.documents
        ticket: Future[None] = Future()
        with self.lock:
            queue.append(ticket)
            self._dispatch()
        try:
            # Only the queue owner may cancel/remove a ticket. A concurrent
            # Future lets each waiter resume on its own event loop.
            if owner:
                owner._depth += 1
            try:
                await asyncio.shield(asyncio.wrap_future(ticket))
            finally:
                if owner:
                    owner._depth -= 1
            yield
        finally:
            with self.lock:
                if self.active is ticket:
                    self.active = None
                else:
                    queue.remove(ticket)
                self._dispatch()


_device = _Device()


async def _drain(task: asyncio.Future[_T]) -> _T:
    """Never return a native slot while a cancelled caller's thread is running."""
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled():
            task.exception()
        raise


class EmbeddingScheduler:
    def __init__(self, factory: Callable[[int], Inference]) -> None:
        self._factory = factory
        self._model: Inference | None = None
        self._threads = 0
        self._completed: deque[float] = deque(maxlen=_CALIBRATION_DOCUMENTS)
        self._docs = asyncio.Semaphore(16)
        self._queries = asyncio.Semaphore(4)
        self._pending = 0
        self._empty = asyncio.Event()
        self._empty.set()
        self._closed = False
        self._idle: asyncio.TimerHandle | None = None
        self._unloading: asyncio.Task[None] | None = None
        self._trial: asyncio.Task[None] | None = None
        self._depth = 0
        self._wait_ms = self._total_ms = 0.0
        self._batches = 0

    def status(self) -> dict[str, Any]:
        model = self._model
        details = model.status() if model else {"loaded": False, "device": "unknown", "provider": None, "threads": self._threads, "fallback_reason": None}
        return {
            **details,
            "calibration_pending": bool(details.get("calibration_pending")) and model is not _device.attempted,
            "queue_depth": self._depth,
            "queue_wait_ms": self._wait_ms,
            "queue_wait_total_ms": self._total_ms,
            "batches": self._batches,
        }

    @asynccontextmanager
    async def _request(self) -> AsyncIterator[None]:
        if self._closed:
            raise RuntimeError("Embedding scheduler is closed")
        if self._idle:
            self._idle.cancel()
        self._pending += 1
        self._empty.clear()
        try:
            yield
        finally:
            self._pending -= 1
            if not self._pending:
                self._empty.set()
                if self._model and not self._closed:
                    self._idle = asyncio.get_running_loop().call_later(_IDLE_SECONDS, self._expire)

    def _expire(self) -> None:
        self._unloading = asyncio.create_task(self._unload())

    def _release(self) -> None:
        if self._model:
            self._model.unload()
            self._model = None
            _device.resident = None
            _device.attempted = None

    async def _unload(self) -> None:
        async with _device.turn(False):
            if not self._pending and self._model:
                await _drain(asyncio.get_running_loop().run_in_executor(None, self._release))

    async def close(self) -> None:
        self._closed = True
        if self._idle:
            self._idle.cancel()
        await _drain(asyncio.create_task(self._finish()))

    async def _finish(self) -> None:
        await self._empty.wait()
        if self._trial and not self._trial.done():
            await asyncio.shield(self._trial)
        if self._unloading:
            await asyncio.shield(self._unloading)
        if self._model:
            await self._unload()

    def _take_residency(self) -> None:
        previous = _device.resident
        if previous is None or previous is self:
            return
        if previous._factory is not self._factory:
            previous._release()
            return
        self._model, previous._model = previous._model, None
        self._threads, previous._threads = previous._threads, 0
        self._completed, previous._completed = previous._completed, self._completed
        _device.resident = self

    def _sustained_work(self) -> bool:
        cutoff = time.monotonic() - _CALIBRATION_WINDOW
        while self._completed and self._completed[0] <= cutoff:
            self._completed.popleft()
        return len(self._completed) >= _CALIBRATION_DOCUMENTS

    def _record_batch(self, batch: _Batch[Any]) -> None:
        eligible = batch.long_job or (batch.first and self._sustained_work())
        self._completed.extend([time.monotonic()] * batch.documents)
        model = self._model
        if not eligible or self._closed or not model or model is _device.attempted or _device.queries:
            return
        if (not self._trial or self._trial.done()) and model.status().get("calibration_pending"):
            self._trial = asyncio.create_task(self._calibrate(model, self._threads))

    async def _calibrate(self, primary: Inference, threads: int) -> None:
        from ragtime.indexer.resource_governor import resource_governor  # inline-import: keep

        candidate: Inference | None = None

        def probe() -> None:
            nonlocal candidate
            model = self._factory(threads)
            if model is primary:
                return
            candidate = model
            model.embed_query("local search")
            model.calibrate()

        async with _device.turn(False):
            if self._closed or self._model is not primary or _device.queries or primary is _device.attempted:
                return
            if not resource_governor.reserve_calibration(_PEAK_BYTES, _ACCELERATOR_PEAK_BYTES):
                return
            _device.attempted = primary

        loop = asyncio.get_running_loop()
        try:
            # A one-thread default executor must still be able to serve queries.
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="embedding-trial") as executor:
                await _drain(loop.run_in_executor(executor, probe))
            if candidate is None or candidate.status().get("device") not in _ACCELERATORS:
                return
            async with _device.turn(False):
                owner = _device.resident
                if self._closed or not owner or owner._closed or owner._factory is not self._factory:
                    return
                if owner._model is primary and owner._threads == threads and resource_governor.calibration_healthy():
                    owner._model, candidate = candidate, primary
                    _device.attempted = None
        except Exception:
            # An optional provider failure must not fail the serving CPU model.
            return
        finally:
            try:
                if candidate is not None:
                    await _drain(loop.run_in_executor(None, candidate.unload))
            finally:
                resource_governor.release_calibration()

    def _run(self, batch: _Batch[_T], queued: float) -> _T | None:
        from ragtime.indexer.resource_governor import resource_governor  # inline-import: keep

        self._take_residency()
        status = self._model.status() if self._model else {}
        accelerated = status.get("device") in _ACCELERATORS
        optional_peak = _ACCELERATOR_PEAK_BYTES if accelerated else 0
        with resource_governor.native_embedding(_PEAK_BYTES, optional_peak_bytes=optional_peak) as (threads, granted):
            if not threads:
                return None
            if self._threads != threads or (accelerated and not granted):
                self._release()
            if not self._model:
                self._model = self._factory(threads)
                self._threads = threads
                _device.resident = self
            self._wait_ms = (time.monotonic() - queued) * 1000
            self._total_ms += self._wait_ms
            self._batches += 1
            return batch.operation(self._model)

    async def _attempt(self, batch: _Batch[_T], queued: float) -> _T | None:
        context = copy_context()
        async with _device.turn(not batch.documents, self):
            loop = asyncio.get_running_loop()
            result = await _drain(loop.run_in_executor(None, lambda: context.run(self._run, batch, queued)))
            if result is not None and batch.documents:
                self._record_batch(batch)
            return result

    async def _submit(self, batch: _Batch[_T]) -> _T:
        from ragtime.indexer.resource_governor import resource_governor  # inline-import: keep

        queued = time.monotonic()
        query = not batch.documents
        async with self._queries if query else self._docs:
            result = await self._attempt(batch, queued)
            while result is None:
                async with resource_governor.native_cpu_turn():
                    result = await self._attempt(batch, queued)
            return result

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        async with self._request():
            vectors: list[list[float]] = []
            for index, batch in enumerate(_batches(texts)):
                long_job = index == 1 and len(texts) > _CALIBRATION_DOCUMENTS
                vectors.extend(await self._submit(_Batch(lambda model: model.embed_documents(batch), len(batch), first=index == 0, long_job=long_job)))
            return vectors

    async def embed_query(self, text: str) -> list[float]:
        async with self._request():
            return await self._submit(_Batch(lambda model: model.embed_query(text)))
