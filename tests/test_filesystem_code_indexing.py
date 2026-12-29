"""Folder indexes must never lose a code file without saying so."""

from __future__ import annotations

import os
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from tree_sitter_language_pack import DownloadError

from ragtime.indexer import chunking, filesystem_service
from ragtime.indexer.filesystem_service import FilesystemIndexerService
from ragtime.indexer.models import FilesystemConnectionConfig, FilesystemFileMetadata, FilesystemIndexJob, FilesystemIndexStatus
from ragtime.indexer.vector_backends import PgVectorBackend

FUNCTION_COUNT = 80
EMBED_FUNCTION = "ragtime.indexer.filesystem_service.embed_documents_subbatched"


def python_source(prefix: str) -> str:
    return "import os\n\n" + "\n".join(f"def {prefix}_{number}(value):\n    return os.path.join(str(value), '{number}')\n" for number in range(FUNCTION_COUNT))


class InMemoryIndex:
    """Vector backend and file tracking for one serving index."""

    def __init__(self) -> None:
        self.chunks: dict[str, list[str]] = {}
        self.metadata: dict[str, FilesystemFileMetadata] = {}
        self.failing_file: str | None = None
        self.published = False

    async def replace_file_embeddings(self, _index_name, file_path, chunks, _embeddings, _metadata, _chunk_metadata=None) -> int:
        if file_path == self.failing_file:
            raise RuntimeError("storage unavailable")
        self.chunks[file_path] = list(chunks)
        return len(chunks)

    async def finalize_index(self, _index_name: str) -> None:
        return None

    async def publish_staged_index(self, staging_name: str, _index_name: str) -> None:
        self.published = True
        self.metadata = {path: record for path, record in self.metadata.items() if record.index_name == staging_name}

    async def discard_staged_index(self, _staging_name: str) -> None:
        return None

    async def read_metadata(self, _index_name: str, paths: list[str]) -> dict[str, FilesystemFileMetadata]:
        return {path: self.metadata[path] for path in paths if path in self.metadata}

    async def write_metadata(self, records: list[FilesystemFileMetadata]) -> int:
        self.metadata.update({record.file_path: record for record in records})
        return len(records)

    def text(self, file_path: str) -> str:
        return "".join(self.chunks.get(file_path, []))


class FilesystemCodeIndexingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.index = InMemoryIndex()

    def write(self, name: str, text: str) -> None:
        path = self.root / name
        previous = path.stat().st_mtime if path.exists() else None
        path.write_text(text)
        if previous is not None:
            os.utime(path, (previous + 60, previous + 60))

    async def run_job(self, *, embed: Any = None, use_tokens: bool = False, full_reindex: bool = False) -> FilesystemIndexJob:
        """Run a job, by default a normal incremental one, over every file in the folder."""

        @asynccontextmanager
        async def mount(*_args):
            yield self.root

        async def embed_all(_model, documents, **_kwargs):
            return [[1.0] for _ in documents]

        service = FilesystemIndexerService()
        config = FilesystemConnectionConfig(base_path=str(self.root), index_name="serving", chunk_size=400, chunk_overlap=0)
        job = FilesystemIndexJob(id="job-1", tool_config_id="tool-1", index_name="serving")
        settings = SimpleNamespace(embedding_dimension=1, embedding_config_hash="same", get_embedding_config_hash=lambda: "same")
        repository = SimpleNamespace(get_settings=AsyncMock(return_value=settings), update_embedding_tracking=AsyncMock())
        with (
            patch.object(service, "_mount_filesystem", mount),
            patch.object(service, "_collect_files", lambda *_args: sorted(self.root.iterdir())),
            patch.object(service, "_update_job", AsyncMock()),
            patch.object(service, "_get_file_metadata_batch", self.index.read_metadata),
            patch.object(service, "_upsert_file_metadata_batch", self.index.write_metadata),
            patch.object(service, "_update_tool_config_last_indexed", AsyncMock()),
            patch.object(service, "_get_embeddings", AsyncMock(return_value=object())),
            patch("ragtime.core.app_settings.get_app_settings", AsyncMock(return_value={"chunking_use_tokens": use_tokens})),
            patch("ragtime.indexer.repository.IndexerRepository", return_value=repository),
            patch("ragtime.indexer.filesystem_service.get_backend", return_value=self.index),
            patch("ragtime.core.embedding_models.get_embedding_model_context_limit", AsyncMock(return_value=2048)),
            patch(EMBED_FUNCTION, embed or embed_all),
        ):
            await service._process_index(job, config, full_reindex=full_reindex)
        return job

    def assert_complete(self, file_path: str, prefix: str) -> None:
        text = self.index.text(file_path)
        missing = [number for number in range(FUNCTION_COUNT) if f"def {prefix}_{number}(" not in text]
        self.assertEqual(missing, [], f"{file_path} lost functions")

    def grammar_unavailable(self):
        error = DownloadError("Download error: Failed to fetch manifest from https://example.invalid/parsers.json")
        return patch.object(chunking, "CodeChunker", side_effect=error)

    def chunking_broken(self):
        return patch.object(chunking, "_chunk_with_recursive", side_effect=RuntimeError("cannot split"))

    async def test_large_code_file_is_indexed_when_its_grammar_cannot_be_loaded(self) -> None:
        self.write("large.py", python_source("first"))
        with self.grammar_unavailable():
            job = await self.run_job()

        self.assertIs(job.status, FilesystemIndexStatus.COMPLETED)
        self.assert_complete("large.py", "first")
        self.assertEqual(job.warnings.count, 0)

    async def test_fallback_replaces_the_content_of_a_changed_file(self) -> None:
        self.write("large.py", python_source("first"))
        with self.grammar_unavailable():
            await self.run_job()
            self.write("large.py", python_source("second"))
            await self.run_job()

        self.assert_complete("large.py", "second")
        self.assertNotIn("def first_", self.index.text("large.py"))

    async def test_unprocessable_change_keeps_old_content_and_is_reported_until_it_succeeds(self) -> None:
        self.write("large.py", python_source("first"))
        self.write("notes.txt", "Unchanged notes")
        await self.run_job()

        self.write("large.py", python_source("second"))
        with self.grammar_unavailable(), self.chunking_broken():
            job = await self.run_job()

        self.assertIs(job.status, FilesystemIndexStatus.COMPLETED)
        self.assertEqual(job.warnings.model_dump(), {"count": 1, "items": [{"source": "large.py", "category": "processing_failed"}]})
        self.assert_complete("large.py", "first")

        retry = await self.run_job()

        self.assertEqual(retry.warnings.count, 0)
        self.assert_complete("large.py", "second")
        self.assertNotIn("def first_", self.index.text("large.py"))

    async def test_file_left_out_by_an_earlier_run_is_picked_up_by_the_next_normal_run(self) -> None:
        self.write("large.py", python_source("first"))
        self.write("notes.txt", "Notes")
        with self.grammar_unavailable(), patch.object(chunking, "_chunk_with_recursive", side_effect=self.only_notes):
            await self.run_job()
        self.assertNotIn("large.py", self.index.chunks)

        job = await self.run_job()

        self.assertEqual(job.skipped_files, 1)
        self.assert_complete("large.py", "first")

    @staticmethod
    def read_failure(name: str):
        read_bytes = Path.read_bytes

        def read(path: Path) -> bytes:
            if path.name == name:
                raise OSError("stale file handle")
            return read_bytes(path)

        return patch.object(Path, "read_bytes", read)

    @staticmethod
    def only_notes_or_memory_error(content, _chunk_size, _overlap, metadata, _use_tokens):
        if metadata["source"] != "notes.txt":
            raise MemoryError
        return [chunking.Document(page_content=content, metadata=metadata)]

    @staticmethod
    def only_notes(content, _chunk_size, _overlap, metadata, _use_tokens):
        if metadata["source"] != "notes.txt":
            raise RuntimeError("cannot split")
        return [chunking.Document(page_content=content, metadata=metadata)]

    async def test_storage_failure_is_reported_for_the_affected_file(self) -> None:
        self.write("large.py", python_source("first"))
        self.write("notes.txt", "Notes")
        self.index.failing_file = "large.py"

        job = await self.run_job()

        self.assertIs(job.status, FilesystemIndexStatus.COMPLETED)
        self.assertEqual([(item.source, item.category) for item in job.warnings.items], [("large.py", "processing_failed")])
        self.assertNotIn("large.py", self.index.metadata)

    async def test_unreadable_file_is_reported(self) -> None:
        self.write("locked.py", "value = 1\n")
        self.write("notes.txt", "Notes")
        real_hash = filesystem_service.compute_file_hash

        def hash_unless_locked(path: Path) -> str:
            if path.name == "locked.py":
                raise PermissionError("denied")
            return real_hash(path)

        with patch.object(filesystem_service, "compute_file_hash", hash_unless_locked):
            job = await self.run_job()

        self.assertEqual([(item.source, item.category) for item in job.warnings.items], [("locked.py", "processing_failed")])

    async def test_embedding_failure_keeps_old_content_and_is_reported(self) -> None:
        self.write("large.py", python_source("first"))
        self.write("notes.txt", "Notes")
        await self.run_job()
        self.write("large.py", python_source("second"))

        job = await self.run_job(embed=AsyncMock(side_effect=RuntimeError("embedding provider unavailable")))

        self.assert_complete("large.py", "first")
        self.assertEqual([(item.source, item.category) for item in job.warnings.items], [("large.py", "processing_failed")])

    async def test_token_based_chunking_uses_the_same_fallback(self) -> None:
        self.write("large.py", python_source("first") * 4)
        with self.grammar_unavailable():
            job = await self.run_job(use_tokens=True)

        self.assert_complete("large.py", "first")
        self.assertEqual(job.warnings.count, 0)

    async def test_file_that_fails_to_read_after_hashing_is_reported(self) -> None:
        self.write("large.py", python_source("first"))
        self.write("notes.txt", "Notes")
        with self.read_failure("large.py"):
            job = await self.run_job()

        self.assertEqual([item.source for item in job.warnings.items], ["large.py"])

    async def test_failure_without_a_message_is_reported(self) -> None:
        self.write("large.py", python_source("first"))
        self.write("notes.txt", "Notes")
        with self.grammar_unavailable(), patch.object(chunking, "_chunk_with_recursive", side_effect=self.only_notes_or_memory_error):
            job = await self.run_job()

        self.assertEqual([item.source for item in job.warnings.items], ["large.py"])

    async def test_full_reindex_reports_an_unprocessable_file_and_retries_it_next_run(self) -> None:
        self.write("large.py", python_source("first"))
        self.write("notes.txt", "Notes")
        await self.run_job()
        with self.grammar_unavailable(), patch.object(chunking, "_chunk_with_recursive", side_effect=self.only_notes):
            job = await self.run_job(full_reindex=True)

        self.assertIs(job.status, FilesystemIndexStatus.COMPLETED)
        self.assertTrue(self.index.published)
        self.assertEqual([item.source for item in job.warnings.items], ["large.py"])
        self.assertNotIn("large.py", self.index.metadata)

    async def test_full_reindex_keeps_the_old_index_when_a_file_cannot_be_read(self) -> None:
        self.write("large.py", python_source("first"))
        self.write("notes.txt", "Notes")
        with self.read_failure("large.py"):
            job = await self.run_job(full_reindex=True)

        self.assertIs(job.status, FilesystemIndexStatus.FAILED)
        self.assertFalse(self.index.published)

    async def test_run_that_could_not_embed_any_file_does_not_complete(self) -> None:
        self.write("large.py", python_source("first"))

        job = await self.run_job(embed=AsyncMock(side_effect=RuntimeError("embedding provider unavailable")))

        self.assertIs(job.status, FilesystemIndexStatus.FAILED)
        self.assertEqual(job.warnings.count, 1)


class PgVectorReplacementTests(unittest.IsolatedAsyncioTestCase):
    async def test_old_rows_are_removed_in_the_transaction_that_stores_the_new_ones(self) -> None:
        transaction = MagicMock(execute_raw=AsyncMock())
        database = MagicMock(execute_raw=AsyncMock())
        database.tx.return_value.__aenter__ = AsyncMock(return_value=transaction)
        database.tx.return_value.__aexit__ = AsyncMock(return_value=False)
        backend = PgVectorBackend()
        with (
            patch("ragtime.indexer.vector_backends.get_db", AsyncMock(return_value=database)),
            patch.object(backend, "_ensure_dimension", AsyncMock()),
        ):
            stored = await backend.replace_file_embeddings("serving", "it's.py", ["text"], [[0.1]], {"source": "it's.py"})

        self.assertEqual(stored, 1)
        database.execute_raw.assert_not_awaited()
        delete, insert = (call.args[0] for call in transaction.execute_raw.await_args_list)
        self.assertIn("DELETE FROM filesystem_embeddings", delete)
        self.assertIn("INSERT INTO filesystem_embeddings", insert)
        self.assertIn("it''s.py", delete)


if __name__ == "__main__":
    unittest.main()
