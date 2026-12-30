"""Process-local embedding clients shared by server indexing, retrieval and Desktop."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from ragtime.search import inference
from ragtime.search.inference import EmbeddingError

if TYPE_CHECKING:
    from anyio.from_thread import BlockingPortal

    from ragtime.search.scheduler import EmbeddingScheduler

BUILTIN_PROVIDER = "builtin"
BUILTIN_MODEL = "bge-small-en-v1.5"
BUILTIN_DIMENSION = inference.EMBEDDING_DIMENSIONS
BUILTIN_ENDPOINT = "builtin"
_SERVER_ASSETS = Path("/opt/ragtime/models")
_PINNED_FINGERPRINT = inference.BGE_SMALL_V1_FINGERPRINT
_UNAVAILABLE = "Built-in embeddings are unavailable. Check the bundled model files and retry."
_CUDA_UNAVAILABLE = "Using CPU because CUDA is unavailable. Check the NVIDIA driver, CUDA 13 runtime and cuDNN 9."
_clients: dict[Path, BuiltinEmbeddings] = {}
_invalid_packs: set[Path] = set()
_lock = threading.Lock()
_T = TypeVar("_T")


def _assets(asset_dir: Path | None) -> Path:
    if asset_dir is not None:
        return Path(asset_dir).absolute()
    from ragtime.core.profiles import desktop_launch

    launch = desktop_launch()
    return (launch.payload_root / "models").absolute() if launch is not None else _SERVER_ASSETS


def builtin_fingerprint(*, asset_dir: Path | None = None) -> str:
    """Verify before binding a generation. Run off-loop for the first full read."""
    directory = _assets(asset_dir)
    try:
        fingerprint = inference.asset_fingerprint(directory)
        if fingerprint != _PINNED_FINGERPRINT:
            raise EmbeddingError(_UNAVAILABLE)
    except (OSError, EmbeddingError) as exc:
        with _lock:
            _invalid_packs.add(directory)
        raise EmbeddingError(_UNAVAILABLE) from exc
    with _lock:
        _invalid_packs.discard(directory)
    return fingerprint


class BuiltinEmbeddings:
    """LangChain's four embedding methods without importing the server's FAISS stack."""

    provider = BUILTIN_PROVIDER
    model = BUILTIN_MODEL
    dimension = BUILTIN_DIMENSION
    endpoint = BUILTIN_ENDPOINT

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        # Both loops must share the exact same factory to reuse a warm native session.
        self._factory = self._new_model
        self._schedulers: dict[asyncio.AbstractEventLoop, EmbeddingScheduler] = {}
        self._sync_resources = ExitStack()
        self._portal: BlockingPortal | None = None
        self._pending = 0
        self._failed = False
        self._closed = False

    @property
    def fingerprint(self) -> str:
        return builtin_fingerprint(asset_dir=self._directory)

    def _new_model(self, threads: int) -> inference.BuiltinInference:
        return inference.BuiltinInference(self._directory, threads=threads)

    def _scheduler(self) -> EmbeddingScheduler:
        from ragtime.search.scheduler import EmbeddingScheduler  # inline-import: keep; load only on semantic requests.

        loop = asyncio.get_running_loop()
        with _lock:
            if self._closed:
                raise RuntimeError("Embedding client closed")
            if loop not in self._schedulers:
                self._schedulers = {owner: scheduler for owner, scheduler in self._schedulers.items() if not owner.is_closed() or scheduler.status()["loaded"]}
                self._schedulers[loop] = EmbeddingScheduler(self._factory)
            return self._schedulers[loop]

    @asynccontextmanager
    async def _request(self) -> AsyncIterator[EmbeddingScheduler]:
        with _lock:
            self._pending += 1
        try:
            await asyncio.to_thread(builtin_fingerprint, asset_dir=self._directory)
            yield self._scheduler()
        except Exception as exc:
            with _lock:
                self._failed = True
            raise EmbeddingError(_UNAVAILABLE) from exc
        else:
            with _lock:
                self._failed = False
        finally:
            with _lock:
                self._pending -= 1

    async def aembed_query(self, text: str) -> list[float]:
        if not isinstance(text, str):
            raise TypeError("embedding input must be str")
        async with self._request() as scheduler:
            return await scheduler.embed_query(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
            raise TypeError("documents must be a list of str")
        if not texts:
            return []
        async with self._request() as scheduler:
            return await scheduler.embed_documents(texts)

    def _sync(self, operation: Callable[[], Coroutine[Any, Any, _T]]) -> _T:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("Use aembed_query or aembed_documents on an event loop")

        from anyio.from_thread import start_blocking_portal  # inline-import: keep; only synchronous LangChain callers need a bridge.

        # A synchronous FAISS worker must not occupy a slot in the same executor
        # that it waits on. Reuse a private loop rather than reloading per batch.
        with _lock:
            if self._closed:
                raise RuntimeError("Embedding client closed")
            if self._portal is None:
                self._portal = self._sync_resources.enter_context(start_blocking_portal())
            portal = self._portal
        return portal.call(operation)

    def embed_query(self, text: str) -> list[float]:
        return self._sync(lambda: self.aembed_query(text))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if isinstance(texts, list) and not texts:
            return []
        return self._sync(lambda: self.aembed_documents(texts))

    def status(self) -> dict[str, Any]:
        """Return scheduler diagnostics without probing a device or reading a pack."""
        with _lock:
            schedulers = list(self._schedulers.values())
            pending = self._pending
            unavailable = self._failed or self._directory in _invalid_packs
        snapshots = [scheduler.status() for scheduler in schedulers]
        latest = next((item for item in snapshots if item.get("loaded")), snapshots[-1] if snapshots else {})
        state = "ready" if latest.get("loaded") else "idle"
        if unavailable:
            state = "unavailable"
        if pending and state != "ready":
            state = "loading"
        message = _UNAVAILABLE if state == "unavailable" else None
        if state == "ready" and latest.get("fallback_reason") == "cuda_unavailable":
            message = _CUDA_UNAVAILABLE
        return {
            **latest,
            "state": state,
            "device": latest.get("device") if state == "ready" else None,
            "message": message,
        }

    async def aclose(self) -> None:
        """Drain all queues for this pack, including synchronous LangChain work."""
        with _lock:
            if self._closed:
                return
            self._closed = True
            if _clients.get(self._directory) is self:
                del _clients[self._directory]
                _invalid_packs.discard(self._directory)
            schedulers, self._schedulers = self._schedulers, {}
        try:
            for loop, scheduler in schedulers.items():
                if loop is not asyncio.get_running_loop() and loop.is_running():
                    await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(scheduler.close(), loop))
                else:
                    # A completed asyncio.run() no longer services its idle timer.
                    await scheduler.close()
        finally:
            if self._portal is not None:
                await asyncio.to_thread(self._sync_resources.close)


def get_builtin_embeddings(*, asset_dir: Path | None = None) -> BuiltinEmbeddings:
    """Return the shared client. No file reads, device probes or model setup."""
    directory = _assets(asset_dir)
    with _lock:
        if directory not in _clients:
            _clients[directory] = BuiltinEmbeddings(directory)
        return _clients[directory]


def builtin_embedding_status(*, asset_dir: Path | None = None) -> dict[str, str | None]:
    """Only expose the three non-sensitive fields needed by settings."""
    directory = _assets(asset_dir)
    with _lock:
        client = _clients.get(directory)
        if client is None and directory in _invalid_packs:
            return {"state": "unavailable", "device": None, "message": _UNAVAILABLE}
    if client is None:
        return {"state": "idle", "device": None, "message": None}
    status = client.status()
    return {key: status[key] for key in ("state", "device", "message")}


async def retry_builtin_embeddings(*, asset_dir: Path | None = None) -> dict[str, str | None]:
    """Explicitly exercise the local runtime, never the caller's data."""
    try:
        await get_builtin_embeddings(asset_dir=asset_dir).aembed_query("local search")
    except EmbeddingError:
        pass
    return builtin_embedding_status(asset_dir=asset_dir)


async def close_builtin_embeddings() -> None:
    with _lock:
        clients = list(_clients.values())
        _invalid_packs.clear()
    await asyncio.gather(*(client.aclose() for client in clients))
