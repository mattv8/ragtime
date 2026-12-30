"""Start cold so an already loaded embedding client cannot hide setup or network I/O."""

from __future__ import annotations

import asyncio
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_PACK = "RAGTIME_DESKTOP_EMBEDDINGS_TEST_ASSET_DIR"
_MANUAL = "Disconnect mains power before replacing a damaged electrical fuse."
_DECOY = "Store fresh vegetables in the refrigerator to keep them crisp."
_QUERY = "How can I safely change a blown circuit protector?"


class ColdSearchTests(unittest.TestCase):
    def _run(self, scenario: str) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR", "LANG") if key in os.environ}
            env.update(
                HOME=str(root),
                USERPROFILE=str(root),
                TMPDIR=str(root),
                TMP=str(root),
                TEMP=str(root),
                PYTHONPATH=str(Path(__file__).resolve().parents[3]),
                PYTHONNOUSERSITE="1",
                INDEX_DATA_PATH=str(root / "data"),
                DATABASE_URL="postgresql://fixture@127.0.0.1:1/test",
                XDG_CACHE_HOME=str(root / "cache"),
                HF_HOME=str(root / "hf"),
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                ORT_DISABLE_TELEMETRY="1",
                TOKENIZERS_PARALLELISM="false",
            )
            if scenario == "cpu":
                env[_PACK] = str(Path(os.environ[_PACK]).resolve())
            result = subprocess.run(
                [sys.executable, "-B", str(Path(__file__).resolve()), scenario], env=env, cwd=root, capture_output=True, text=True, timeout=90
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_text_settings_and_extraction_do_not_discover_models_or_read_a_pack(self) -> None:
        self._run("text")

    @unittest.skipUnless(os.getenv(_PACK), "Requires the pinned offline desktop embedding pack")
    def test_pinned_cpu_pack_ranks_unseen_query_and_releases_the_runtime(self) -> None:
        self._run("cpu")


async def _text() -> None:
    from ragtime.search import local  # inline-import: keep; cold worker only

    with (
        patch.object(local, "builtin_fingerprint", side_effect=AssertionError("text read model files")) as fingerprint,
        patch.object(local, "get_builtin_embeddings", side_effect=AssertionError("text constructed a client")) as model,
    ):
        from ragtime.indexer import vector_utils  # inline-import: keep
        from ragtime.indexer.models import AppSettings  # inline-import: keep
        from ragtime.search.indexing import records_for_text  # inline-import: keep
        from ragtime.search.policy import policy_from_settings  # inline-import: keep

        with patch.object(vector_utils, "resolve_provider_api_key", side_effect=AssertionError("provider discovery")) as credentials:
            for provider in ("builtin", "ollama"):
                settings = AppSettings(search_mode="text", embedding_provider=provider)
                policy = policy_from_settings(settings)
                assert policy.mode == "text" and not policy.config_hash and not policy.dimension
                assert await vector_utils.get_embeddings_model(settings) is None
                records = records_for_text("parts.py", "def rebuild_rotor():\n    return 'ready'\n")
                assert any("rebuild_rotor" in r.identifiers and r.start_line == 1 for r in records)
                assert all(r.embedding is None for r in records)
            credentials.assert_not_called()
        fingerprint.assert_not_called()
        model.assert_not_called()
    assert not {"onnxruntime", "tokenizers"}.intersection(sys.modules)


async def _cpu() -> None:
    from ragtime.search import local  # inline-import: keep; cold worker only
    from ragtime.search.extraction import extract_chunks  # inline-import: keep
    from ragtime.search.inference import BuiltinInference  # inline-import: keep

    directory = Path(os.environ[_PACK])
    client = local.get_builtin_embeddings(asset_dir=directory)
    assert local.builtin_embedding_status(asset_dir=directory)["state"] == "idle"
    passages = [r.content for r in extract_chunks("guide.md", f"# Electrical\n{_MANUAL}\n# Food\n{_DECOY}")]
    assert len(passages) == 2
    try:
        # Restrict discovery, not execution: the tokenizer, model, scheduler and CPU kernels are real.
        with patch.object(BuiltinInference, "_select_provider", return_value="CPUExecutionProvider"):
            documents = await client.aembed_documents(passages)
            query = await client.aembed_query(_QUERY)
        assert client.status()["device"] == "cpu"
        assert local.builtin_embedding_status(asset_dir=directory)["state"] == "ready"
        assert len(documents) == 2
        assert all(len(v) == 384 and math.isclose(math.hypot(*v), 1, rel_tol=1e-5) for v in [*documents, query])
        scores = [sum(x * y for x, y in zip(query, doc, strict=True)) for doc in documents]
        assert scores[0] > scores[1], scores
    finally:
        await local.close_builtin_embeddings()
    assert local.builtin_embedding_status(asset_dir=directory)["state"] == "idle"


if __name__ == "__main__":
    attempts: list[str] = []

    def deny_network(event: str, _args: tuple[object, ...]) -> None:
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
            attempts.append(event)
            raise OSError("Offline fixture")

    sys.addaudithook(deny_network)
    asyncio.run(_cpu() if sys.argv[1] == "cpu" else _text())
    assert not attempts, attempts
