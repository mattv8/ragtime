from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from ragtime.search import inference

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"


class _Runtime:
    def __init__(self) -> None:
        self.np = np
        self.ort = self
        self.tokenizer_cls = SimpleNamespace(from_file=lambda path: self)
        self.SessionOptions = lambda: SimpleNamespace(add_session_config_entry=lambda key, value: None)
        self.provider = CUDA
        self.assigned = True
        self.clock = 0.0
        self.cost = 0.001
        self.drift = False
        self.calls: list[tuple[str, int, int]] = []
        self.capacity = 16
        self.options: dict[str, Any] = {}
        self.cuda_options: dict[str, Any] = {}

    def enable_truncation(self, max_length: int) -> None:
        self.limit = max_length

    def no_padding(self) -> None:
        pass

    def token_to_id(self, token: str) -> int:
        return 0

    def encode(self, text: str) -> Any:
        size = min(self.limit, len(text) + 2)
        return SimpleNamespace(ids=[size] * size, attention_mask=[1] * size)

    def get_available_providers(self) -> list[str]:
        return [self.provider, CPU]

    def InferenceSession(self, path: str, sess_options: Any, providers: list[Any]) -> Any:
        provider = providers[0]
        if isinstance(provider, tuple):
            provider, self.cuda_options = provider
        self.options[provider] = sess_options

        def run(outputs: Any, feeds: Any) -> list[Any]:
            ids = feeds["input_ids"]
            batch, width = ids.shape
            self.calls.append((provider, batch, width))
            self.clock += 0.01 if provider == CPU else self.cost
            if (provider != CPU or not self.assigned) and batch > self.capacity:
                raise RuntimeError("out of memory /private/path")
            hidden = np.zeros((batch, width, 384), dtype=np.float32)
            hidden[:, 0, 0] = ids[:, 0]
            hidden[:, 0, 1] = 1
            if provider != CPU and self.drift:
                hidden *= -1
            hidden[:, 1:, :] = np.nan
            return [hidden]

        return SimpleNamespace(
            run=run,
            get_inputs=lambda: [SimpleNamespace(name=name) for name in ("input_ids", "attention_mask")],
            get_providers=lambda: [provider],
            get_provider_graph_assignment_info=lambda: [SimpleNamespace(ep_name=provider if self.assigned else CPU, get_nodes=lambda: [1])],
            disable_fallback=lambda: None,
        )


class InferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        for name in ("model.onnx", "tokenizer.json"):
            (root / name).touch()
        self.runtime = _Runtime()
        self.loader = self.enterContext(patch.object(inference, "_load_runtime", return_value=self.runtime))
        self.enterContext(patch.object(inference, "perf_counter", lambda: self.runtime.clock))
        self.root = root
        self.model = inference.BuiltinInference(root, threads=1)

    def test_direct_requests_never_trial_an_accelerator(self) -> None:
        self.model.embed_query("hello")
        self.model.embed_documents(["doc"] * 32)
        self.assertEqual(set(self.runtime.options), {CPU})
        self.assertEqual([name for name, _, _ in self.runtime.calls], [CPU] * 3)
        self.assertTrue(self.model.status()["calibration_pending"])

    def test_cpu_only_runtime_has_no_calibration_work(self) -> None:
        self.runtime.provider = CPU
        self.model.embed_documents(["doc"])
        self.assertFalse(self.model.status()["calibration_pending"])
        self.model.calibrate()
        self.assertEqual(len(self.runtime.calls), 1)
        self.assertIsNone(self.model.status()["fallback_reason"])

    def test_missing_cuda_runtime_keeps_cpu_and_reports_a_safe_cached_reason(self) -> None:
        active = inference.BuiltinInference(self.root, threads=1)
        active.embed_query("first")
        self.model.embed_query("warm")
        with patch.object(self.runtime, "InferenceSession", side_effect=OSError("missing /private/cuda/libcudnn.so")):
            self.model.calibrate()
        self.assertEqual(active.status()["device"], "cpu")
        self.assertEqual(active.status()["fallback_reason"], "cuda_unavailable")
        self.assertFalse(active.status()["calibration_pending"])
        self.assertNotIn("/private", str(active.status()))
        self.assertEqual(len(active.embed_query("again")), 384)

    def test_measured_mac_build_skips_blocking_coreml_but_other_builds_are_eligible(self) -> None:
        self.runtime.provider = "CoreMLExecutionProvider"
        fingerprint = self.enterContext(patch.object(inference, "asset_fingerprint", return_value=inference.BGE_SMALL_V1_FINGERPRINT))
        with patch("platform.system", return_value="Darwin"), patch("platform.machine", return_value="arm64"):
            with patch.object(self.runtime, "__version__", "1.28.0", create=True):
                with patch("platform.machine", return_value="x86_64"):
                    self.model.embed_query("warm")
                    self.model.calibrate()
                    self.assertEqual(self.model.status()["device"], "coreml")
                    self.model.unload()
                    self.runtime.options.clear()
                self.model.embed_query("first")
                self.model.calibrate()
                self.assertFalse(self.model.status()["calibration_pending"])
                self.assertEqual(self.model.status()["fallback_reason"], "coreml_session_blocks_event_loop")
                self.assertEqual(set(self.runtime.options), {CPU})
                self.model.unload()
                fingerprint.return_value = "different-pack"
                self.model.embed_query("first")
                self.assertTrue(self.model.status()["calibration_pending"])
                self.model.unload()
                fingerprint.return_value = inference.BGE_SMALL_V1_FINGERPRINT
                self.runtime.provider = CUDA
                self.model.embed_query("first")
                self.assertTrue(self.model.status()["calibration_pending"])
            with patch.object(self.runtime, "__version__", "1.29.0", create=True):
                self.model.unload()
                self.runtime.provider = "CoreMLExecutionProvider"
                self.model.embed_query("first")
                self.assertTrue(self.model.status()["calibration_pending"])

    def test_lazy_warm_selection_and_unload(self) -> None:
        for provider, device in [(CUDA, "cuda"), ("CoreMLExecutionProvider", "coreml"), ("DmlExecutionProvider", "directml")]:
            with self.subTest(provider=provider):
                self.runtime.provider = provider
                self.assertFalse(self.model.status()["loaded"])
                self.assertIsNone(self.model.status()["provider"])
                self.assertFalse(self.model.status()["calibration_pending"])
                self.model.calibrate()
                self.assertEqual(self.model.embed_documents([]), [])
                self.loader.assert_not_called()
                self.model.embed_query("hello")
                self.assertEqual(self.model.status()["provider"], CPU)
                self.model.calibrate()
                self.assertFalse(self.model.status()["calibration_pending"])
                self.assertEqual(self.model.status()["device"], device)
                self.assertEqual(self.model.status()["provider"], provider)
                self.assertEqual(self.runtime.options[provider].intra_op_num_threads, 1)
                if device == "directml":
                    self.assertFalse(self.runtime.options[provider].enable_mem_pattern)
                if device == "cuda":
                    self.assertEqual(int(self.runtime.cuda_options["gpu_mem_limit"]), 512 * 1024 * 1024)
                    self.assertEqual(self.runtime.cuda_options["arena_extend_strategy"], "kSameAsRequested")
                self.model.unload()
                self.loader.reset_mock()

    def test_rejects_slow_inaccurate_or_cpu_only_graph(self) -> None:
        for provider, attr, value in (
            (CUDA, "cost", 0.011),
            ("CoreMLExecutionProvider", "drift", True),
            ("DmlExecutionProvider", "assigned", False),
        ):
            with self.subTest(attr=attr), patch.object(self.runtime, attr, value):
                self.runtime.provider = provider
                self.assertGreater(self.model.embed_query("hello")[0], 0)
                self.assertTrue(self.model.status()["calibration_pending"])
                self.model.calibrate()
                self.assertEqual(self.model.status()["provider"], CPU)
                self.assertTrue(self.model.status()["fallback_reason"])
                self.assertFalse(self.model.status()["calibration_pending"])
                self.model.unload()
                self.runtime.options.clear()
                client = inference.BuiltinInference(self.root, threads=1)
                client.embed_documents(["warm"])
                self.assertFalse(client.status()["calibration_pending"])
                client.calibrate()
                self.assertEqual(set(self.runtime.options), {CPU})

    def test_cached_win_requires_explicit_verified_session_but_no_remeasurement(self) -> None:
        self.model.embed_documents(["warm"])
        self.model.calibrate()
        for assigned in (True, False):
            self.model.unload()
            self.runtime.assigned = assigned
            self.runtime.options.clear()
            self.runtime.calls.clear()
            self.model.embed_query("warm")
            self.assertEqual(set(self.runtime.options), {CPU})
            self.assertTrue(self.model.status()["calibration_pending"])
            self.model.calibrate()
            self.assertEqual(self.model.status()["provider"], CUDA if assigned else CPU)
            self.assertEqual(len(self.runtime.calls), 1)

    def test_failed_calibration_cached_only_for_same_thread_budget(self) -> None:
        peer = inference.BuiltinInference(self.root, threads=1)
        peer.embed_documents(["warm"])
        self.assertTrue(peer.status()["calibration_pending"])
        self.model.embed_query("warm")
        with patch.object(self.model, "_select_provider", side_effect=RuntimeError("private")):
            self.model.calibrate()
        self.assertNotIn("private", str(self.model.status()))
        self.assertFalse(peer.status()["calibration_pending"])
        self.model.unload()
        self.model.embed_query("warm")
        self.assertFalse(self.model.status()["calibration_pending"])
        client = inference.BuiltinInference(self.root, threads=2)
        client.embed_query("warm")
        self.assertTrue(client.status()["calibration_pending"])

    def test_buckets_by_length_and_restores_order_with_truncation(self) -> None:
        self.model.embed_query("warm")
        self.runtime.calls.clear()
        vectors = self.model.embed_documents(["a" * 8000, "a", "bbb"])
        self.assertEqual([round(row[0] / row[1]) for row in vectors], [512, 3, 5])
        self.assertCountEqual(self.runtime.calls, [(CPU, 2, 5), (CPU, 1, 512)])

    def test_long_sequences_have_a_smaller_padded_token_budget(self) -> None:
        self.model.embed_query("warm")
        self.runtime.calls.clear()
        self.assertEqual(len(self.model.embed_documents(["a" * 100000] * 16)), 16)
        self.assertLessEqual(max(count * width for _, count, width in self.runtime.calls), 2048)

    def test_cpu_memory_retry_exhaustion_stops_after_singleton(self) -> None:
        self.runtime.assigned = False
        self.model.embed_query("warm")
        self.runtime.calls.clear()
        self.runtime.capacity = 0
        with self.assertRaises(inference.EmbeddingError):
            self.model.embed_documents(["a"] * 4)
        self.assertEqual(self.runtime.calls, [(CPU, 4, 3), (CPU, 2, 3), (CPU, 1, 3)])

    def test_oom_shrinks_batches_then_latches_cpu_without_private_details(self) -> None:
        self.model.embed_query("warm")
        self.model.calibrate()
        self.runtime.capacity = 2
        self.assertEqual(len(self.model.embed_documents(["a"] * 8)), 8)
        self.assertEqual(self.model.status()["provider"], CUDA)
        self.runtime.calls.clear()
        self.model.embed_documents(["b"] * 4)
        self.assertEqual(self.runtime.calls, [(CUDA, 2, 3)] * 2)
        self.runtime.capacity = 0
        self.model.embed_query("private")
        self.assertEqual(self.model.status()["provider"], CPU)
        self.assertNotIn("private", str(self.model.status()))
        self.runtime.calls.clear()
        self.model.embed_query("next")
        self.assertEqual(len(self.runtime.calls), 1)
        self.model.unload()
        self.model.embed_query("warm")
        self.assertFalse(self.model.status()["calibration_pending"])
