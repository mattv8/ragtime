"""Local CPU embeddings for the desktop search model.

The model pack is loaded only from `<asset_dir>/model.onnx` and `<asset_dir>/tokenizer.json`.
Missing or malformed assets fail with `EmbeddingError`; there is no substitute embedding path.
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
from importlib import import_module
from pathlib import Path
from typing import Any, NamedTuple

MODEL_FILE = "model.onnx"
TOKENIZER_FILE = "tokenizer.json"
EMBEDDING_DIMENSIONS = 384
MAX_TOKENS = 512
MAX_BATCH_SIZE = 16
INTRA_OP_THREADS = 2
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
PROCESSING_VERSION = "bge-small-en-v1.5|cls|l2|max512|query-instruction-v1"
PAD_TOKEN = "[PAD]"
_MODEL_INPUTS = frozenset({"input_ids", "attention_mask", "token_type_ids"})
_REQUIRED_INPUTS = frozenset({"input_ids", "attention_mask"})


class EmbeddingError(RuntimeError):
    """Raised when the local embedding model cannot produce valid vectors."""


class _Runtime(NamedTuple):
    np: Any
    ort: Any
    tokenizer_cls: Any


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


def asset_fingerprint(asset_dir: Path) -> str:
    """Return a deterministic SHA256 over the model bytes, tokenizer bytes and processing version."""
    model_path, tokenizer_path = _asset_paths(Path(asset_dir))
    digest = hashlib.sha256()
    digest.update(PROCESSING_VERSION.encode("utf-8") + b"\0")
    for path in (model_path, tokenizer_path):
        digest.update(path.name.encode("utf-8") + b"\0")
        digest.update(str(path.stat().st_size).encode("ascii") + b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _checked_vector(values: Any) -> list[float]:
    if not isinstance(values, list) or len(values) != EMBEDDING_DIMENSIONS:
        raise EmbeddingError("embedding model returned a malformed dimension")
    checked: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise EmbeddingError("embedding model returned a non-finite value")
        checked.append(float(value))
    return checked


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0 or not math.isfinite(norm):
        raise EmbeddingError("embedding vector cannot be normalized")
    return [value / norm for value in vector]


def _cls_vectors(hidden_states: Any, batch_size: int) -> list[list[float]]:
    """Take the first token of each sequence from `(batch, tokens, 384)` output and normalize it."""
    if not isinstance(hidden_states, list) or len(hidden_states) != batch_size:
        raise EmbeddingError("embedding model returned an unexpected batch size")
    vectors: list[list[float]] = []
    for sequence in hidden_states:
        if not isinstance(sequence, list) or not sequence:
            raise EmbeddingError("embedding model returned an unexpected sequence")
        vectors.append(_l2_normalize(_checked_vector(sequence[0])))
    return vectors


def _to_lists(value: Any) -> Any:
    return value.tolist() if hasattr(value, "tolist") else value


def _require_text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("embedding input must be str")
    return value


class DesktopEmbeddings:
    """Synchronous BGE small English embeddings loaded lazily from local files."""

    def __init__(self, asset_dir: Path) -> None:
        self._asset_dir = Path(asset_dir)
        self._lock = threading.Lock()
        self._runtime: _Runtime | None = None
        self._session: Any = None
        self._tokenizer: Any = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list):
            raise TypeError("documents must be a list of str")
        checked = [_require_text(text) for text in texts]
        if not checked:
            return []
        self._ensure_loaded()
        vectors: list[list[float]] = []
        for start in range(0, len(checked), MAX_BATCH_SIZE):
            vectors.extend(self._embed_batch(checked[start : start + MAX_BATCH_SIZE]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        query = QUERY_INSTRUCTION + _require_text(text)
        self._ensure_loaded()
        return self._embed_batch([query])[0]

    def _ensure_loaded(self) -> None:
        with self._lock:
            if self._session is not None:
                return
            model_path, tokenizer_path = _asset_paths(self._asset_dir)
            runtime = _load_runtime()
            tokenizer = runtime.tokenizer_cls.from_file(str(tokenizer_path))
            tokenizer.enable_truncation(max_length=MAX_TOKENS)
            pad_id = tokenizer.token_to_id(PAD_TOKEN)
            if pad_id is None:
                raise EmbeddingError("tokenizer has no padding token")
            tokenizer.enable_padding(pad_id=pad_id, pad_token=PAD_TOKEN)
            options = runtime.ort.SessionOptions()
            options.intra_op_num_threads = INTRA_OP_THREADS
            options.inter_op_num_threads = 1
            session = runtime.ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
            input_names = {item.name for item in session.get_inputs()}
            if not _REQUIRED_INPUTS <= input_names or not input_names <= _MODEL_INPUTS:
                raise EmbeddingError("embedding model has unexpected inputs")
            self._runtime = runtime
            self._tokenizer = tokenizer
            self._session = session

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        if self._runtime is None:
            raise EmbeddingError("The local embedding runtime has not been loaded")
        encodings = self._tokenizer.encode_batch(texts)
        np = self._runtime.np
        feeds: dict[str, Any] = {
            "input_ids": np.asarray([item.ids for item in encodings], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in encodings], dtype=np.int64),
        }
        if "token_type_ids" in {item.name for item in self._session.get_inputs()}:
            feeds["token_type_ids"] = np.asarray([item.type_ids for item in encodings], dtype=np.int64)
        outputs = self._session.run(None, feeds)
        if not outputs:
            raise EmbeddingError("embedding model returned no outputs")
        return _cls_vectors(_to_lists(outputs[0]), len(texts))
