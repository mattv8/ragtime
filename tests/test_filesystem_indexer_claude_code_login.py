import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ragtime.indexer.filesystem_service import FilesystemIndexerService
from ragtime.indexer.models import FilesystemAnalysisJob, FilesystemConnectionConfig


class ClaudeCodeFilesystemTests(unittest.IsolatedAsyncioTestCase):
    async def test_symlink_loop_does_not_interrupt_collection_or_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            login = root / "_claude_code"
            login.mkdir()
            (login / "secret.txt").write_text("fixture", encoding="utf-8")
            (root / "keep.txt").write_text("fixture", encoding="utf-8")
            (root / "loop").symlink_to("loop")
            env = {"CLAUDE_CONFIG_DIR": str(login), "CLAUDE_SECURESTORAGE_CONFIG_DIR": str(login)}
            config = FilesystemConnectionConfig(base_path=str(root), index_name="test", exclude_patterns=[])
            service = FilesystemIndexerService()
            job = FilesystemAnalysisJob(id="loop-test", tool_config_id="tool")
            with (
                mock.patch.dict(os.environ, env),
                mock.patch("ragtime.indexer.llm_exclusions.get_smart_exclusion_suggestions", new=mock.AsyncMock(return_value=([], False))),
                mock.patch.object(service, "_append_embedding_dimension_warning", new=mock.AsyncMock()),
            ):
                self.assertEqual(service._collect_files(config), [root / "keep.txt"])
                await service._run_analysis(job, config)
                self.assertEqual(service._analysis_results[job.id].total_files, 1)

    async def test_collection_and_analysis_exclude_login_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            login = root / "_claude_code"
            secure = root / "secure"
            login.mkdir()
            secure.mkdir()
            for path in (login / ".credentials.json", login / ".claude.json", secure / ".credentials.json", root / "keep.txt"):
                path.write_text("fixture", encoding="utf-8")
            env = {"CLAUDE_CONFIG_DIR": str(login), "CLAUDE_SECURESTORAGE_CONFIG_DIR": str(secure)}
            config = FilesystemConnectionConfig(base_path=str(root), index_name="test", exclude_patterns=[])
            service = FilesystemIndexerService()
            job = FilesystemAnalysisJob(id="claude-test", tool_config_id="tool")
            with (
                mock.patch.dict(os.environ, env),
                mock.patch("ragtime.indexer.llm_exclusions.get_smart_exclusion_suggestions", new=mock.AsyncMock(return_value=([], False))),
                mock.patch.object(service, "_append_embedding_dimension_warning", new=mock.AsyncMock()),
            ):
                self.assertEqual(service._collect_files(config), [root / "keep.txt"])
                for recursive in (False, True):
                    for base in (login, login / "nested", secure):
                        base.mkdir(exist_ok=True)
                        nested_config = config.model_copy(update={"base_path": str(base), "recursive": recursive})
                        self.assertEqual(service._collect_files(nested_config), [])
                await service._run_analysis(job, config)
                self.assertEqual(service._analysis_results[job.id].total_files, 1)
