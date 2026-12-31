"""Lazy offline inference for the shared BGE small English search pack.

The model pack is loaded only from `<asset_dir>/model.onnx` and `<asset_dir>/tokenizer.json`.
Missing or malformed assets fail with `EmbeddingError`; there is no substitute embedding path.
"""

from __future__ import annotations

import hashlib
import os
import platform
import threading
from collections import OrderedDict
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, NamedTuple

MODEL_FILE = "model.onnx"
TOKENIZER_FILE = "tokenizer.json"
EMBEDDING_DIMENSIONS = 384
MAX_TOKENS = 512
MAX_BATCH_SIZE = 16
_MAX_THREADS = 8
_MAX_INPUT_CHARS = 65536
_MAX_PADDED_TOKENS = 2048
_MIN_BUCKET_WIDTH = 32
_CPU = "CPUExecutionProvider"
_DEVICES = {_CPU: "cpu", "CUDAExecutionProvider": "cuda", "CoreMLExecutionProvider": "coreml", "DmlExecutionProvider": "directml"}
_MIN_COSINE = 0.999
_MIN_SPEEDUP = 0.10
_CALIBRATION_SECONDS = 3.0
_MAX_SELECTIONS = 32
_CUDA_ARENA_BYTES = 512 * 1024 * 1024
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
PROCESSING_VERSION = "bge-small-en-v1.5|cls|l2|max512|query-instruction-v1"
# Desktop digest of the weights and tokenizer pinned in desktop/packaging/sources.json
# plus the v1 processing contract. A different pack needs a new identity.
BGE_SMALL_V1_FINGERPRINT = "d4d5013a45d6f97e30c5df454763b60d78ea391ff5d5068b5de959aec50a8bd2"
PAD_TOKEN = "[PAD]"
_MODEL_INPUTS = frozenset({"input_ids", "attention_mask", "token_type_ids"})
_REQUIRED_INPUTS = frozenset({"input_ids", "attention_mask"})


class EmbeddingError(RuntimeError):
    """Raised when the local embedding model cannot produce valid vectors."""


class _Runtime(NamedTuple):
    np: Any
    ort: Any
    tokenizer_cls: Any


class _CalibrationKey(NamedTuple):
    directory: Path
    threads: int
    version: str
    providers: tuple[str, ...]
    cuda_devices: str | None


# Cache decisions, never sessions. Native trials must not block ordinary CPU loads.
_selections: OrderedDict[_CalibrationKey, tuple[str, str | None]] = OrderedDict()
_cache_lock = threading.Lock()
_trial_lock = threading.Lock()
_hash_lock = threading.Lock()
_FileStamp = tuple[int, int, int, int, int]


def _selection(key: _CalibrationKey) -> tuple[str, str | None] | None:
    with _cache_lock:
        result = _selections.get(key)
        if result is not None:
            _selections.move_to_end(key)
        return result


def _remember(key: _CalibrationKey, provider: str, reason: str | None) -> None:
    with _cache_lock:
        _selections[key] = provider, reason
        _selections.move_to_end(key)
        if len(_selections) > _MAX_SELECTIONS:
            _selections.popitem(last=False)


def _load_runtime() -> _Runtime:
    # Some ONNX Runtime builds report to Microsoft as soon as they load. Never let an inherited value allow that.
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    try:
        import numpy as np

        Tokenizer = import_module("tokenizers").Tokenizer
        ort = import_module("onnxruntime")
        ort.disable_telemetry_events()  # Windows event tracing
    except ImportError as exc:
        raise EmbeddingError("embedding runtime is unavailable") from exc
    return _Runtime(np=np, ort=ort, tokenizer_cls=Tokenizer)


def _asset_paths(asset_dir: Path) -> tuple[Path, Path]:
    paths = (asset_dir / MODEL_FILE, asset_dir / TOKENIZER_FILE)
    for path in paths:
        if not path.is_file():
            raise EmbeddingError(f"missing embedding asset: {path.name}")
    return paths


def _stamp(path: Path) -> _FileStamp:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=8)
def _fingerprint(paths: tuple[Path, Path], stamps: tuple[_FileStamp, _FileStamp], processing: str) -> str:
    digest = hashlib.sha256()
    digest.update(processing.encode("utf-8") + b"\0")
    for path, stamp in zip(paths, stamps, strict=True):
        digest.update(path.name.encode("utf-8") + b"\0")
        digest.update(str(stamp[2]).encode("ascii") + b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if _stamp(path) != stamp:
            raise EmbeddingError("embedding assets changed during verification")
    return digest.hexdigest()


def asset_fingerprint(asset_dir: Path) -> str:
    """Hash pack bytes and the processing version once per immutable file pair."""
    with _hash_lock:
        paths = _asset_paths(Path(asset_dir))
        return _fingerprint(paths, (_stamp(paths[0]), _stamp(paths[1])), PROCESSING_VERSION)


def _run(np: Any, session: Any, feeds: dict[str, Any]) -> Any:
    outputs = session.run(None, feeds)
    if not outputs:
        raise EmbeddingError("embedding model returned no outputs")
    hidden = outputs[0]
    if not hidden.ndim or hidden.shape[0] != len(feeds["input_ids"]):
        raise EmbeddingError("embedding model returned an unexpected batch size")
    if hidden.ndim != 3 or not hidden.shape[1] or hidden.shape[2] != EMBEDDING_DIMENSIONS:
        raise EmbeddingError("embedding model returned a malformed dimension")
    if hidden.dtype.kind != "f":
        raise EmbeddingError("embedding model returned a non-finite or non-floating value")
    # Copy just CLS, not the (potentially 512x larger) full hidden state.
    vectors = np.ascontiguousarray(hidden[:, 0, :], dtype=np.float64)
    if not np.isfinite(vectors).all():
        raise EmbeddingError("embedding model returned a non-finite value")
    with np.errstate(over="ignore"):
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise EmbeddingError("embedding vector cannot be normalized")
    vectors /= norms
    return vectors


def _session(runtime: _Runtime, path: Path, threads: int, provider: str) -> Any:
    options = runtime.ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    if provider != _CPU:
        options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    if provider == "DmlExecutionProvider":
        # DirectML requires sequential execution (ORT's default) and no memory pattern.
        options.enable_mem_pattern = False
    providers: list[Any] = [provider]
    if provider == "CUDAExecutionProvider":
        providers = [(provider, {"gpu_mem_limit": _CUDA_ARENA_BYTES, "arena_extend_strategy": "kSameAsRequested"})]
    session = runtime.ort.InferenceSession(str(path), sess_options=options, providers=providers)
    input_names = {item.name for item in session.get_inputs()}
    if not _REQUIRED_INPUTS <= input_names <= _MODEL_INPUTS:
        raise EmbeddingError("embedding model has unexpected inputs")
    session.disable_fallback()
    if session.get_providers()[0] != provider:
        raise EmbeddingError("provider unavailable")
    if provider != _CPU and not any(part.ep_name == provider and part.get_nodes() for part in session.get_provider_graph_assignment_info()):
        raise EmbeddingError("provider has no assigned nodes")
    return session


def _measure(np: Any, session: Any, feeds: dict[str, Any], deadline: float) -> tuple[Any, float]:
    times = []
    for _ in range(4):
        start = perf_counter()
        if start >= deadline:
            raise TimeoutError
        vectors = _run(np, session, feeds)
        end = perf_counter()
        if end >= deadline:
            raise TimeoutError
        times.append(end - start)
    return vectors, median(times[1:])  # Exclude cold graph compilation.


def _memory_pressure(exc: Exception) -> bool:
    message = str(exc).lower()
    return isinstance(exc, MemoryError) or any(
        marker in message for marker in ("out of memory", "out_of_memory", "failed to allocate", "bad_alloc", "e_outofmemory")
    )


def _require_text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("embedding input must be str")
    return value


class BuiltinInference:
    """Synchronous BGE small English embeddings loaded lazily from local files."""

    def __init__(self, asset_dir: Path, *, threads: int) -> None:
        self._asset_dir = Path(asset_dir)
        self._threads = max(1, min(threads, _MAX_THREADS))
        self._lock = threading.Lock()
        self._runtime: _Runtime | None = None
        self._key: _CalibrationKey | None = None
        self._pending = False
        self._np: Any = None
        self._cpu: Any = None
        self._session: Any = None
        self._tokenizer: Any = None
        self._provider: str | None = None
        self._reason: str | None = None
        self._batch_size = MAX_BATCH_SIZE

    def status(self) -> dict[str, Any]:
        provider = self._provider
        key = self._key
        pending = self._pending
        reason = self._reason
        if pending and key is not None:
            # A different warm client may have ruled out this provider since load.
            cached = _selection(key)
            if cached and cached[0] == _CPU:
                pending, reason = False, cached[1]
        return {
            "loaded": provider is not None,
            "provider": provider,
            "device": _DEVICES[provider] if provider else "unknown",
            "threads": self._threads,
            "fallback_reason": reason,
            "calibration_pending": pending,
        }

    def unload(self) -> None:
        with self._lock:
            self._pending = False
            self._key = None
            self._runtime = None
            self._provider = self._reason = None
            self._session = self._cpu = self._tokenizer = self._np = None
            self._batch_size = MAX_BATCH_SIZE

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list):
            raise TypeError("documents must be a list of str")
        for text in texts:
            _require_text(text)
        if not texts:
            return []
        with self._lock:
            self._ensure_loaded()
            vectors: list[list[float]] = []
            for start in range(0, len(texts), MAX_BATCH_SIZE):
                vectors.extend(self._embed_batch(texts[start : start + MAX_BATCH_SIZE]))
            if self._runtime is not None and self._key is None:
                self._prepare_calibration(self._runtime)
            return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([QUERY_INSTRUCTION + _require_text(text)[:_MAX_INPUT_CHARS]])[0]

    def _ensure_loaded(self) -> None:
        if self._provider is not None:
            return
        model_path, tokenizer_path = _asset_paths(self._asset_dir)
        runtime = _load_runtime()
        try:
            tokenizer = runtime.tokenizer_cls.from_file(str(tokenizer_path))
            tokenizer.enable_truncation(max_length=MAX_TOKENS)
            tokenizer.no_padding()
            pad_id = tokenizer.token_to_id(PAD_TOKEN)
            if pad_id is None:
                raise EmbeddingError("tokenizer has no padding token")
            self._cpu = _session(runtime, model_path, self._threads, _CPU)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("cannot load local embedding pack") from exc
        self._np = runtime.np
        self._tokenizer = tokenizer
        self._pad_id = pad_id
        self._session = self._cpu
        self._provider = _CPU
        self._runtime = runtime

    def _prepare_calibration(self, runtime: _Runtime) -> None:
        # Only read packaged provider metadata after a successful CPU batch.
        try:
            available = set(runtime.ort.get_available_providers())
            version = getattr(runtime.ort, "__version__", "")
            # This BGE graph's CoreML compilation holds the GIL on the pinned
            # Apple Silicon build, stalling interactive queries even off-loop.
            if (
                "CoreMLExecutionProvider" in available
                and version == "1.28.0"
                and platform.system() == "Darwin"
                and platform.machine() == "arm64"
                and asset_fingerprint(self._asset_dir) == BGE_SMALL_V1_FINGERPRINT
            ):
                available.remove("CoreMLExecutionProvider")
                self._reason = "coreml_session_blocks_event_loop"
            if not any(name != _CPU and name in _DEVICES for name in available):
                self._runtime = None
                return
            self._key = _CalibrationKey(self._asset_dir.resolve(), self._threads, version, tuple(sorted(available)), os.getenv("CUDA_VISIBLE_DEVICES"))
            cached = _selection(self._key)
            if cached and cached[0] == _CPU:
                self._reason = cached[1]
            else:
                self._pending = True
        except Exception:
            self._runtime = None
            self._reason = "provider_metadata_unavailable"

    def calibrate(self) -> None:
        """Run only under scheduler admission with a warm CPU baseline and spare memory."""
        with self._lock:
            key, runtime = self._key, self._runtime
            if not self._pending or key is None or runtime is None:
                return
            self._pending = False
            with _trial_lock:
                try:
                    self._provider = self._select_provider(runtime, key)
                except Exception:
                    self._reason = "calibration_failed"
                    self._session = self._cpu
                    self._provider = _CPU
                _remember(key, self._provider, self._reason)

    def _candidate(self, runtime: _Runtime, path: Path, provider: str) -> Any:
        try:
            return _session(runtime, path, self._threads, provider)
        except Exception:
            # A CUDA build advertises the EP even when drivers or host libraries
            # cannot load. Keep the diagnostic stable and omit native error paths.
            self._reason = "cuda_unavailable" if provider == "CUDAExecutionProvider" else "provider_probe_failed"
            return None

    def _select_provider(self, runtime: _Runtime, key: _CalibrationKey) -> str:
        model_path = key.directory / MODEL_FILE
        cached = _selection(key)
        if cached:
            provider, self._reason = cached
            if provider != _CPU:
                session = self._candidate(runtime, model_path, provider)
                if session is None:
                    return _CPU
                self._session = session
            return provider
        candidates = [name for name in _DEVICES if name != _CPU and name in key.providers]
        deadline = perf_counter() + _CALIBRATION_SECONDS
        probe = [QUERY_INSTRUCTION + "maintenance interval", "Replace the filter every six months. " * 6]
        feeds = self._feeds([self._tokenizer.encode(text) for text in probe])
        reference, baseline = _measure(self._np, self._cpu, feeds, deadline)
        for provider in candidates:
            if perf_counter() >= deadline:
                break
            session = self._candidate(runtime, model_path, provider)
            if session is None:
                continue
            try:
                vectors, elapsed = _measure(self._np, session, feeds, deadline)
                if (self._np.sum(reference * vectors, axis=1) < _MIN_COSINE).any():
                    self._reason = "quality_mismatch"
                elif elapsed >= baseline * (1 - _MIN_SPEEDUP):
                    self._reason = "no_speedup"
                else:
                    self._session = session
                    self._reason = None
                    return provider
            except Exception:
                self._reason = "provider_probe_failed"
        return _CPU

    def _feeds(self, encodings: list[Any]) -> dict[str, Any]:
        shape = (len(encodings), max(len(item.ids) for item in encodings))
        feeds = {}
        fields = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
        for node in self._cpu.get_inputs():
            fill = self._pad_id if node.name == "input_ids" else 0
            data = self._np.full(shape, fill, dtype=self._np.int64)
            for row, item in enumerate(encodings):
                values = getattr(item, fields[node.name])
                data[row, : len(values)] = values
            feeds[node.name] = data
        return feeds

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        # Encode serially to avoid a nested Rayon pool. Bound tokenizer overflow allocation too.
        buckets: dict[int, list[tuple[int, Any]]] = {}
        for index, text in enumerate(texts):
            item = self._tokenizer.encode(text[:_MAX_INPUT_CHARS])
            width = len(item.ids)
            if not 0 < width <= MAX_TOKENS:
                raise EmbeddingError("tokenizer returned an invalid sequence length")
            bucket = max(_MIN_BUCKET_WIDTH, 1 << (width - 1).bit_length())
            buckets.setdefault(bucket, []).append((index, item))
        result = self._np.empty((len(texts), EMBEDDING_DIMENSIONS), dtype=self._np.float64)
        for bucket, rows in buckets.items():
            limit = _MAX_PADDED_TOKENS // bucket
            offset = 0
            while offset < len(rows):
                batch = rows[offset : offset + min(limit, self._batch_size)]
                try:
                    feeds = self._feeds([item for _, item in batch])
                    result[[index for index, _ in batch]] = _run(self._np, self._session, feeds)
                    offset += len(batch)
                except Exception as exc:
                    if _memory_pressure(exc) and len(batch) > 1:
                        self._batch_size = len(batch) // 2
                    elif self._session is not self._cpu:
                        self._session = self._cpu
                        self._reason = "provider_memory" if _memory_pressure(exc) else "provider_failed"
                        self._provider = _CPU
                        if self._key is not None:
                            _remember(self._key, _CPU, self._reason)
                    elif isinstance(exc, EmbeddingError):
                        raise
                    else:
                        raise EmbeddingError("local embedding inference failed") from exc
        return result.tolist()
