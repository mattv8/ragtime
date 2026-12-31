"""Behavior of the shared, offline LangChain embedding adapter."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from ragtime.indexer.resource_governor import IndexingResourceGovernor, MiB, _Metrics
from ragtime.search import local
from ragtime.search.inference import EmbeddingError

# Existing Desktop fingerprint of b"model", b"tokenizer" and the v1 query instruction.
_FIXTURE_FINGERPRINT = "3de51a127d1e2982bc6ef8a15fa56a1b4d9d111986decad1b21a7508378b1a04"


class LocalEmbeddingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        assets = tempfile.TemporaryDirectory()
        self.addCleanup(assets.cleanup)
        self.assets = Path(assets.name)
        governor = IndexingResourceGovernor(sampler=lambda: _Metrics(time.monotonic(), 4096 * MiB, 3000 * MiB, cpu_capacity=4))
        self.enterContext(patch("ragtime.indexer.resource_governor.resource_governor", governor))
        self.addAsyncCleanup(local.close_builtin_embeddings)

    def write_pack(self) -> None:
        (self.assets / "model.onnx").write_bytes(b"model")
        (self.assets / "tokenizer.json").write_bytes(b"tokenizer")

    def test_settings_metadata_and_status_need_no_runtime_or_assets(self) -> None:
        code = """
import sys
from ragtime.search import local
model = local.get_builtin_embeddings()
assert model.status()["state"] == "idle"
assert local.builtin_embedding_status() == {"state": "idle", "device": None, "message": None}
assert not {"numpy", "tokenizers", "onnxruntime", "langchain", "langchain_core", "prisma"}.intersection(sys.modules)
"""
        result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_desktop_assets_are_resolved_without_heavy_imports(self) -> None:
        code = """
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from ragtime.search import local
with patch("ragtime.core.profiles.desktop_launch", return_value=SimpleNamespace(payload_root=Path("payload"))):
    assert local._assets(None) == (Path("payload") / "models").absolute()
    assert local._assets(Path("override")) == Path("override").absolute()
assert not {"numpy", "tokenizers", "onnxruntime", "langchain", "langchain_core", "prisma"}.intersection(sys.modules)
"""
        result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_native_governor_import_preserves_lazy_indexer_exports(self) -> None:
        code = """
import sys
import ragtime.indexer as indexer
from ragtime.indexer.resource_governor import resource_governor
assert not {"ragtime.indexer.models", "ragtime.indexer.service", "ragtime.config"}.intersection(sys.modules)
assert not hasattr(indexer, "nonexistent")
from ragtime.indexer import IndexConfig, IndexJob, IndexStatus, models
assert IndexConfig is models.IndexConfig and IndexJob is models.IndexJob and IndexStatus is models.IndexStatus
assert "ragtime.indexer.service" not in sys.modules
"""
        result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)

    async def test_empty_requests_need_no_pack_and_status_has_no_side_effects(self) -> None:
        model = local.get_builtin_embeddings(asset_dir=self.assets)
        self.assertEqual((model.provider, model.model, model.dimension, model.endpoint), ("builtin", "bge-small-en-v1.5", 384, "builtin"))
        self.assertEqual(await model.aembed_documents([]), [])
        self.assertEqual(model.embed_documents([]), [])
        self.assertEqual(local.builtin_embedding_status(asset_dir=self.assets), {"state": "idle", "device": None, "message": None})

    @patch.object(local, "_PINNED_FINGERPRINT", _FIXTURE_FINGERPRINT)
    def test_generation_identity_preserves_desktop_and_rejects_replaced_assets(self) -> None:
        self.write_pack()
        model = local.get_builtin_embeddings(asset_dir=self.assets)
        self.assertEqual(local.builtin_fingerprint(asset_dir=self.assets), _FIXTURE_FINGERPRINT)
        self.assertEqual(model.fingerprint, _FIXTURE_FINGERPRINT)
        changed = self.assets / "new"
        changed.write_bytes(b"other")
        changed.replace(self.assets / "model.onnx")
        with self.assertRaises(EmbeddingError):
            _ = model.fingerprint
        self.assertEqual(local.builtin_embedding_status(asset_dir=self.assets)["state"], "unavailable")

    def test_corrupt_pack_cannot_be_bound_before_client_creation(self) -> None:
        self.write_pack()
        with self.assertRaises(EmbeddingError):
            local.builtin_fingerprint(asset_dir=self.assets)
        self.assertEqual(local.builtin_embedding_status(asset_dir=self.assets)["state"], "unavailable")
        self.assertEqual(local.builtin_embedding_status()["state"], "idle")

    async def test_unavailable_pack_never_leaks_paths_or_falls_back_to_other_models(self) -> None:
        model = local.get_builtin_embeddings(asset_dir=self.assets)
        with self.assertRaises(RuntimeError):
            await model.aembed_query("private query")
        self.write_pack()
        status = await local.retry_builtin_embeddings(asset_dir=self.assets)
        self.assertEqual(status["state"], "unavailable")
        self.assertIsNone(status["device"])
        self.assertTrue(status["message"])
        self.assertNotIn(str(self.assets), str(status))
        self.assertNotIn("private query", str(status))
        self.assertEqual(local.builtin_embedding_status()["state"], "idle")

    @patch.object(local, "_PINNED_FINGERPRINT", _FIXTURE_FINGERPRINT)
    async def test_sync_call_cannot_block_a_running_event_loop_which_may_own_admission(self) -> None:
        self.write_pack()
        model = local.get_builtin_embeddings(asset_dir=self.assets)
        with patch("ragtime.search.inference.BuiltinInference", _TestInference), self.assertRaises(RuntimeError):
            model.embed_query("would block")
        self.assertEqual(local.builtin_embedding_status(asset_dir=self.assets)["state"], "idle")

    @patch.object(local, "_PINNED_FINGERPRINT", _FIXTURE_FINGERPRINT)
    async def test_async_and_sync_callers_share_one_warm_session(self) -> None:
        self.write_pack()
        model = local.get_builtin_embeddings(asset_dir=self.assets)
        with patch("ragtime.search.inference.BuiltinInference", side_effect=_TestInference) as factory:
            await model.aembed_query("first")
            await asyncio.to_thread(model.embed_query, "second")
            await model.aembed_query("third")
            self.assertEqual(factory.call_count, 1)

    @patch.object(local, "_PINNED_FINGERPRINT", _FIXTURE_FINGERPRINT)
    async def test_shutdown_releases_session_after_a_short_lived_loop_exits(self) -> None:
        self.write_pack()
        model = local.get_builtin_embeddings(asset_dir=self.assets)
        native = _TestInference(self.assets, threads=2)
        with patch("ragtime.search.inference.BuiltinInference", return_value=native):
            await asyncio.to_thread(asyncio.run, model.aembed_query("standalone"))
            self.assertTrue(native.loaded)
            await local.close_builtin_embeddings()
            self.assertFalse(native.loaded)

    @patch.object(local, "_PINNED_FINGERPRINT", _FIXTURE_FINGERPRINT)
    async def test_admin_status_reports_cuda_fallback_while_cpu_is_ready(self) -> None:
        self.write_pack()
        native = _TestInference(self.assets, threads=2)
        with patch("ragtime.search.inference.BuiltinInference", return_value=native):
            await local.get_builtin_embeddings(asset_dir=self.assets).aembed_query("search")
            native.fallback_reason = "cuda_unavailable"
            status = local.builtin_embedding_status(asset_dir=self.assets)
            self.assertEqual((status["state"], status["device"]), ("ready", "cpu"))
            self.assertIn("CUDA", str(status["message"]))

    @patch.object(local, "_PINNED_FINGERPRINT", _FIXTURE_FINGERPRINT)
    async def test_shutdown_drains_active_query_and_status_does_not_block(self) -> None:
        self.write_pack()
        model = local.get_builtin_embeddings(asset_dir=self.assets)
        started, resume = threading.Event(), threading.Event()

        class SlowInference(_TestInference):
            def embed_query(self, text: str) -> list[float]:
                started.set()
                if not resume.wait(3):
                    raise TimeoutError
                return super().embed_query(text)

        with patch("ragtime.search.inference.BuiltinInference", SlowInference):
            active = asyncio.create_task(model.aembed_query("request"))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 2))
                self.assertEqual(local.builtin_embedding_status(asset_dir=self.assets)["state"], "loading")
                closing = asyncio.create_task(model.aclose())
                await asyncio.sleep(0)
                self.assertFalse(closing.done())
            finally:
                resume.set()
            self.assertEqual(await active, [7.0, 1.0])
            await closing
        self.assertEqual(local.builtin_embedding_status(asset_dir=self.assets)["state"], "idle")

    async def test_retry_recovers_without_restarting_and_unloads_on_close(self) -> None:
        model = local.get_builtin_embeddings(asset_dir=self.assets)
        self.assertEqual((await local.retry_builtin_embeddings(asset_dir=self.assets))["state"], "unavailable")
        self.write_pack()
        with patch.object(local, "_PINNED_FINGERPRINT", _FIXTURE_FINGERPRINT), patch("ragtime.search.inference.BuiltinInference", _TestInference):
            status = await local.retry_builtin_embeddings(asset_dir=self.assets)
            self.assertEqual(status, {"state": "ready", "device": "cpu", "message": None})
            self.assertEqual(await model.aembed_query("needle"), [6.0, 1.0])
            self.assertEqual(await model.aembed_documents(["a", "bb"]), [[1.0, 0.0], [2.0, 0.0]])
            self.assertEqual(await asyncio.to_thread(model.embed_query, "needle"), [6.0, 1.0])
            self.assertEqual(await asyncio.to_thread(model.embed_documents, ["abc"]), [[3.0, 0.0]])
            self.assertGreater(model.status()["batches"], 0)
            (self.assets / "model.onnx").write_bytes(b"changed")
            with self.assertRaises(RuntimeError):
                await model.aembed_query("needle")
            await model.aclose()
            self.assertEqual(local.builtin_embedding_status(asset_dir=self.assets)["state"], "idle")


class _TestInference:
    """Stand in for the native weights while exercising real scheduling and lifecycle."""

    def __init__(self, asset_dir: Path, *, threads: int) -> None:
        self.threads = threads
        self.loaded = False
        self.fallback_reason: str | None = None

    def status(self) -> dict[str, object]:
        return {"loaded": self.loaded, "device": "cpu", "provider": "CPUExecutionProvider", "threads": self.threads, "fallback_reason": self.fallback_reason}

    def calibrate(self) -> None:
        raise AssertionError("Small requests must not probe a device")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.loaded = True
        return [[float(len(text)), 0.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.loaded = True
        return [float(len(text)), 1.0]

    def unload(self) -> None:
        self.loaded = False
