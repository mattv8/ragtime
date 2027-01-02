from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from ragtime import desktop_embeddings
from ragtime.desktop_embeddings import (
    EMBEDDING_DIMENSIONS,
    MAX_BATCH_SIZE,
    QUERY_INSTRUCTION,
    DesktopEmbeddings,
    EmbeddingError,
    asset_fingerprint,
)
from ragtime.search import inference

REAL_MODEL_DIR_ENV = "RAGTIME_DESKTOP_EMBEDDINGS_TEST_ASSET_DIR"


class _FakeEncoding:
    def __init__(self, text: str) -> None:
        self.ids = [101] + [7] * len(text.split()) + [102]
        self.attention_mask = [1] * len(self.ids)
        self.type_ids = [0] * len(self.ids)


class _FakeTokenizer:
    source_path: str
    created: list[_FakeTokenizer] = []

    def __init__(self) -> None:
        self.truncation: int | None = None
        self.encoded: list[str] = []

    @classmethod
    def from_file(cls, path: str) -> _FakeTokenizer:
        tokenizer = cls()
        tokenizer.source_path = path
        cls.created.append(tokenizer)
        return tokenizer

    def enable_truncation(self, max_length: int) -> None:
        self.truncation = max_length

    def no_padding(self) -> None:
        pass

    def token_to_id(self, token: str) -> int | None:
        return 0 if token == "[PAD]" else None

    def encode(self, text: str) -> _FakeEncoding:
        self.encoded.append(text)
        return _FakeEncoding(text)


class _FakeSessionOptions:
    def __init__(self) -> None:
        self.intra_op_num_threads: int | None = None
        self.inter_op_num_threads: int | None = None


class _FakeSession:
    def __init__(self, path: str, sess_options, providers, output_factory) -> None:
        self.path = path
        self.sess_options = sess_options
        self.providers = providers
        self.output_factory = output_factory
        self.feeds: list[dict] = []

    def get_inputs(self):
        return [SimpleNamespace(name=name) for name in ("input_ids", "attention_mask", "token_type_ids")]

    def get_providers(self):
        return self.providers

    def disable_fallback(self):
        pass

    def run(self, outputs, feeds):
        self.feeds.append(feeds)
        batch = len(feeds["input_ids"])
        seq = len(feeds["input_ids"][0])
        return [np.asarray(self.output_factory(batch, seq))]


def _good_output(batch: int, seq: int) -> list:
    cls = [((index % 7) - 3) + 0.5 for index in range(EMBEDDING_DIMENSIONS)]
    other = [9.0] * EMBEDDING_DIMENSIONS
    return [[cls] + [other] * (seq - 1) for _ in range(batch)]


class _FakeRuntime:
    def __init__(self, output_factory=_good_output) -> None:
        self.output_factory = output_factory
        self.sessions: list[_FakeSession] = []
        self.np = np
        self.tokenizer_cls = _FakeTokenizer
        self.ort = SimpleNamespace(
            SessionOptions=_FakeSessionOptions, InferenceSession=self._make_session, get_available_providers=lambda: ["CPUExecutionProvider"]
        )

    def _make_session(self, path, sess_options, providers):
        session = _FakeSession(path, sess_options, providers, lambda b, s: self.output_factory(b, s))
        self.sessions.append(session)
        return session

    def as_namespace(self):
        return SimpleNamespace(np=self.np, ort=self.ort, tokenizer_cls=self.tokenizer_cls)


def _make_assets(root: Path, model: bytes = b"model-bytes", tokenizer: bytes = b"{}") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "model.onnx").write_bytes(model)
    (root / "tokenizer.json").write_bytes(tokenizer)
    return root


class TelemetryTests(unittest.TestCase):
    """ONNX Runtime can report to Microsoft as soon as it loads, so the switch must come first."""

    def test_reporting_is_off_before_the_library_loads(self) -> None:
        events: list[tuple[str, str | None]] = []

        def load(name: str) -> SimpleNamespace:
            events.append((name, os.environ.get("ORT_DISABLE_TELEMETRY")))
            return SimpleNamespace(Tokenizer=object, disable_telemetry_events=lambda: events.append(("events off", None)))

        with mock.patch.dict(os.environ, ORT_DISABLE_TELEMETRY="0"), mock.patch.object(inference, "import_module", load):
            inference._load_runtime()
            self.assertEqual(os.environ["ORT_DISABLE_TELEMETRY"], "1")
        self.assertIn(("onnxruntime", "1"), events)
        self.assertEqual(events[-1], ("events off", None))
        self.assertTrue(all(value != "0" for _, value in events))

    def test_a_real_process_cannot_inherit_reporting(self) -> None:
        """The native library reads the process environment, not Python's copy."""
        script = """
import ctypes, os, sys
from ragtime.search import inference
assert "onnxruntime" not in sys.modules
runtime = inference._load_runtime()
read = ctypes.cdll.ucrtbase.getenv if sys.platform == "win32" else ctypes.CDLL(None).getenv
read.restype, read.argtypes = ctypes.c_char_p, [ctypes.c_char_p]
print(read(b"ORT_DISABLE_TELEMETRY").decode(), os.environ["ORT_DISABLE_TELEMETRY"], runtime.ort.__name__)
"""
        if find_spec("onnxruntime") is None:
            self.skipTest("onnxruntime is not installed")
        for inherited in ({}, {"ORT_DISABLE_TELEMETRY": "0"}):
            with self.subTest(inherited=inherited):
                environment = {key: value for key, value in os.environ.items() if key != "ORT_DISABLE_TELEMETRY"} | inherited
                environment["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)
                result = subprocess.run([sys.executable, "-B", "-c", script], env=environment, capture_output=True, text=True, timeout=120)
                self.assertEqual(result.stdout.split()[-3:], ["1", "1", "onnxruntime"], result.stderr[-500:])

    def test_only_this_module_loads_the_library(self) -> None:
        root = Path(desktop_embeddings.__file__).parent
        users = [
            path.relative_to(root).as_posix()
            for path in root.rglob("*.py")
            if "node_modules" not in path.parts and "onnxruntime" in path.read_text(encoding="utf-8")
        ]
        self.assertEqual(users, ["search/inference/__init__.py"])


class DesktopEmbeddingsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.asset_dir = _make_assets(Path(self._tmp.name) / "pack")
        _FakeTokenizer.created = []

    def _embedder(self, runtime: _FakeRuntime | None = None) -> tuple[DesktopEmbeddings, _FakeRuntime]:
        runtime = runtime or _FakeRuntime()
        patcher = mock.patch.object(inference, "_load_runtime", return_value=runtime.as_namespace())
        patcher.start()
        self.addCleanup(patcher.stop)
        return DesktopEmbeddings(self.asset_dir), runtime

    def test_query_vector_is_384_finite_and_unit_length(self) -> None:
        embedder, _ = self._embedder()

        vector = embedder.embed_query("part number 4X-19")

        self.assertEqual(len(vector), EMBEDDING_DIMENSIONS)
        self.assertTrue(all(math.isfinite(value) for value in vector))
        self.assertAlmostEqual(math.sqrt(sum(value * value for value in vector)), 1.0, places=9)

    def test_cls_token_is_pooled_not_later_tokens(self) -> None:
        embedder, _ = self._embedder()

        vectors = embedder.embed_documents(["one two three"])

        cls = [((index % 7) - 3) + 0.5 for index in range(EMBEDDING_DIMENSIONS)]
        norm = math.sqrt(sum(value * value for value in cls))
        self.assertEqual(vectors[0], [value / norm for value in cls])

    def test_query_instruction_only_applies_to_queries(self) -> None:
        embedder, runtime = self._embedder()

        embedder.embed_query("bearing seal")
        embedder.embed_documents(["bearing seal"])

        tokenizer = _FakeTokenizer.created[0]
        self.assertEqual(tokenizer.encoded, [QUERY_INSTRUCTION + "bearing seal", "bearing seal"])
        self.assertEqual(len(runtime.sessions), 1)

    def test_documents_are_embedded_in_order_with_batch_limit(self) -> None:
        embedder, runtime = self._embedder()
        texts = [f"doc {index}" for index in range(MAX_BATCH_SIZE * 2 + 1)]

        vectors = embedder.embed_documents(texts)

        self.assertEqual(len(vectors), len(texts))
        session = runtime.sessions[0]
        self.assertEqual([len(feed["input_ids"]) for feed in session.feeds], [16, 16, 1])
        self.assertEqual(_FakeTokenizer.created[0].encoded, texts)

    def test_empty_document_list_returns_without_loading_model(self) -> None:
        embedder, runtime = self._embedder()

        self.assertEqual(embedder.embed_documents([]), [])
        self.assertEqual(runtime.sessions, [])

    def test_inputs_must_be_text(self) -> None:
        embedder, _ = self._embedder()

        with self.assertRaises(TypeError):
            embedder.embed_documents(["ok", 3])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            embedder.embed_query(None)  # type: ignore[arg-type]

    def test_truncation_padding_and_cpu_session_settings(self) -> None:
        embedder, runtime = self._embedder()

        embedder.embed_documents(["short", "two words"])

        tokenizer = _FakeTokenizer.created[0]
        self.assertEqual(tokenizer.truncation, 512)
        session = runtime.sessions[0]
        self.assertEqual(session.feeds[0]["input_ids"][0].tolist(), [101, 7, 102, 0])
        self.assertEqual(session.feeds[0]["attention_mask"][0].tolist(), [1, 1, 1, 0])
        self.assertEqual(session.providers, ["CPUExecutionProvider"])
        self.assertEqual(session.sess_options.intra_op_num_threads, 2)
        self.assertEqual(session.sess_options.inter_op_num_threads, 1)

    def test_model_and_tokenizer_load_only_from_local_paths(self) -> None:
        embedder, runtime = self._embedder()

        embedder.embed_query("local")

        tokenizer = _FakeTokenizer.created[0]
        self.assertEqual(tokenizer.source_path, str(self.asset_dir / "tokenizer.json"))
        self.assertFalse(hasattr(_FakeTokenizer, "from_pretrained"))
        self.assertEqual(runtime.sessions[0].path, str(self.asset_dir / "model.onnx"))

    def test_missing_model_fails_before_runtime_loads(self) -> None:
        (self.asset_dir / "model.onnx").unlink()
        loader = mock.Mock()
        with mock.patch.object(inference, "_load_runtime", loader):
            with self.assertRaisesRegex(EmbeddingError, "model.onnx"):
                DesktopEmbeddings(self.asset_dir).embed_query("q")

        loader.assert_not_called()

    def test_missing_tokenizer_fails_strictly(self) -> None:
        (self.asset_dir / "tokenizer.json").unlink()
        embedder, runtime = self._embedder()

        with self.assertRaisesRegex(EmbeddingError, "tokenizer.json"):
            embedder.embed_documents(["x"])
        self.assertEqual(runtime.sessions, [])

    def test_missing_runtime_is_a_clear_error(self) -> None:
        def unavailable():
            raise EmbeddingError("embedding runtime is unavailable")

        with mock.patch.object(inference, "_load_runtime", unavailable):
            with self.assertRaisesRegex(EmbeddingError, "runtime is unavailable"):
                DesktopEmbeddings(self.asset_dir).embed_query("q")

    def test_unexpected_model_inputs_are_rejected(self) -> None:
        runtime = _FakeRuntime()
        runtime.ort.InferenceSession = lambda path, sess_options, providers: SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="pixel_values")],
        )
        embedder, _ = self._embedder(runtime)

        with self.assertRaisesRegex(EmbeddingError, "unexpected inputs"):
            embedder.embed_query("q")

    def test_malformed_dimension_is_rejected(self) -> None:
        def short_dimension(batch: int, seq: int) -> list:
            row = [0.5] * (EMBEDDING_DIMENSIONS - 1)
            return [[row] for _ in range(batch)]

        embedder, _ = self._embedder(_FakeRuntime(short_dimension))

        with self.assertRaisesRegex(EmbeddingError, "malformed dimension"):
            embedder.embed_query("q")

    def test_batch_size_mismatch_is_rejected(self) -> None:
        def drop_row(batch: int, seq: int) -> list:
            return _good_output(batch - 1, seq) if batch > 1 else []

        embedder, _ = self._embedder(_FakeRuntime(drop_row))

        with self.assertRaisesRegex(EmbeddingError, "batch size"):
            embedder.embed_documents(["a", "b"])

    def test_non_finite_values_are_rejected(self) -> None:
        def nan_value(batch: int, seq: int) -> list:
            cls = [0.5] * EMBEDDING_DIMENSIONS
            cls[10] = float("nan")
            return [[cls] for _ in range(batch)]

        embedder, _ = self._embedder(_FakeRuntime(nan_value))

        with self.assertRaisesRegex(EmbeddingError, "non-finite"):
            embedder.embed_query("q")

    def test_boolean_values_are_rejected(self) -> None:
        def bool_value(batch: int, seq: int) -> list:
            cls = [True] * EMBEDDING_DIMENSIONS
            return [[cls] for _ in range(batch)]

        embedder, _ = self._embedder(_FakeRuntime(bool_value))

        with self.assertRaisesRegex(EmbeddingError, "non-finite"):
            embedder.embed_query("q")

    def test_zero_vector_cannot_be_normalized(self) -> None:
        def zeros(batch: int, seq: int) -> list:
            return [[[0.0] * EMBEDDING_DIMENSIONS] for _ in range(batch)]

        embedder, _ = self._embedder(_FakeRuntime(zeros))

        with self.assertRaisesRegex(EmbeddingError, "cannot be normalized"):
            embedder.embed_query("q")

    def test_overflowing_values_cannot_be_normalized(self) -> None:
        def huge(batch: int, seq: int) -> list:
            return [[[1e200] * EMBEDDING_DIMENSIONS] for _ in range(batch)]

        embedder, _ = self._embedder(_FakeRuntime(huge))

        with self.assertRaisesRegex(EmbeddingError, "cannot be normalized"):
            embedder.embed_query("q")

    def test_flat_output_without_tokens_is_rejected(self) -> None:
        def flat(batch: int, seq: int) -> list:
            return [[0.5] * EMBEDDING_DIMENSIONS for _ in range(batch)]

        embedder, _ = self._embedder(_FakeRuntime(flat))

        with self.assertRaisesRegex(EmbeddingError, "malformed dimension"):
            embedder.embed_query("q")

    def test_fingerprint_is_deterministic_and_content_sensitive(self) -> None:
        first = asset_fingerprint(self.asset_dir)
        copy = _make_assets(Path(self._tmp.name) / "copy")

        self.assertEqual(first, asset_fingerprint(self.asset_dir))
        self.assertEqual(first, asset_fingerprint(copy))
        self.assertRegex(first, r"^[0-9a-f]{64}$")

        # Same size, so only the bytes differ. A new path avoids the cache keyed by file timestamps.
        changed = _make_assets(Path(self._tmp.name) / "changed", model=b"other-model")
        self.assertNotEqual(first, asset_fingerprint(changed))

    def test_fingerprint_changes_with_tokenizer_and_processing_version(self) -> None:
        first = asset_fingerprint(self.asset_dir)
        (self.asset_dir / "tokenizer.json").write_bytes(b'{"changed": true}')
        self.assertNotEqual(first, asset_fingerprint(self.asset_dir))

        (self.asset_dir / "tokenizer.json").write_bytes(b"{}")
        with mock.patch.object(inference, "PROCESSING_VERSION", "other-processing"):
            self.assertNotEqual(first, asset_fingerprint(self.asset_dir))

    def test_fingerprint_fails_for_missing_assets(self) -> None:
        (self.asset_dir / "model.onnx").unlink()

        with self.assertRaisesRegex(EmbeddingError, "model.onnx"):
            asset_fingerprint(self.asset_dir)


@unittest.skipUnless(os.environ.get(REAL_MODEL_DIR_ENV), f"set {REAL_MODEL_DIR_ENV} to a synthetic model pack directory")
class RealModelDesktopEmbeddingsTests(unittest.TestCase):
    def test_real_pack_produces_normalized_384_vectors(self) -> None:
        if find_spec("onnxruntime") is None or find_spec("tokenizers") is None:
            self.skipTest("onnxruntime and tokenizers are required for real-model tests")

        embedder = DesktopEmbeddings(Path(os.environ[REAL_MODEL_DIR_ENV]))
        vectors = embedder.embed_documents(["alpha bracket", "beta valve"])
        query = embedder.embed_query("alpha bracket")

        for vector in [*vectors, query]:
            self.assertEqual(len(vector), EMBEDDING_DIMENSIONS)
            self.assertAlmostEqual(math.sqrt(sum(value * value for value in vector)), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
