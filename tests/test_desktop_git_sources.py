"""Offline remote Git source tests: local fixture repositories, synthetic embeddings, and a mocked folder store."""

import asyncio
import json
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import httpx
from fastapi import FastAPI

from ragtime import desktop_git_sources as module
from ragtime.desktop_folder_grants import is_folder_code
from ragtime.desktop_folder_store import FileState, FolderInventory
from ragtime.desktop_folders import DesktopFolders
from ragtime.desktop_folders import router as folder_router
from ragtime.desktop_git_sources import DesktopGitSources, git_draft_router, git_router
from ragtime.desktop_git_store import DesktopGitStore, GitSourceRecord
from ragtime.search import local
from ragtime.search.contracts import SearchRecord

_VECTOR = [1.0] + [0.0] * 383
# Just under the blob limit, so each file costs 1498 estimated chunks and six files exceed 8,192.
_BIG_FILE = 2_097_151
_SHA_1 = "1" * 40
_SHA_2 = "2" * 40
_LEGACY_WARNING = "Offline estimate covers only previously downloaded files until the next fetch."


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True)
    _git(path, "-c", "init.defaultBranch=main", "init", "-q")
    return path


def _commit(repo: Path, files: dict[str, bytes | str], message: str) -> str:
    for relative, content in files.items():
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode() if isinstance(content, str) else content)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


class DesktopGitSourceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory).resolve()
        self.profile = self.root / "profile"
        self.repo = _init_repo(self.root / "repo")
        self.first = _commit(self.repo, {"notes.txt": "alpha notes", "README.md": "# Readme"}, "first")
        self.folders = DesktopFolders(self.profile, self.root, "unused")
        self.addAsyncCleanup(self.folders.close)
        self.store = self.enterContext(patch.object(self.folders, "store"))
        self.bound: dict[str, str] = {}
        self.rows: dict[str, dict[str, list[SearchRecord]]] = {}
        # The DB's committed source_revision per store key, written in the same commit as the rows.
        self.db_revisions: dict[str, str] = {}
        self.fail_publish = False
        self.store.inventory.side_effect = self.inventory
        self.store.publish.side_effect = self.publish
        self.store.touch_indexed.side_effect = self.touch
        self.store.vectors.return_value = {}
        self.store.stats.return_value = {}
        self.store.source_revisions.side_effect = lambda keys: {key: self.db_revisions[key] for key in keys if key in self.db_revisions}
        self.store.has_vectors.side_effect = lambda ids, fingerprint: any(self.bound.get(key) == fingerprint for key in ids)
        self.store.search.side_effect = self.candidates
        self.enterContext(patch.object(local, "builtin_fingerprint", return_value="pack"))
        self.model = Mock(
            aembed_documents=AsyncMock(side_effect=lambda texts: [_VECTOR for _ in texts]),
            aembed_query=AsyncMock(return_value=_VECTOR),
            aclose=AsyncMock(),
        )
        self.enterContext(patch.object(local, "get_builtin_embeddings", return_value=self.model))
        self.git = DesktopGitSources(self.profile, self.folders, allow_local_fixture=True)
        self.addAsyncCleanup(self.git.close)
        self.folders.attach_git_sources(self.git)
        self.tools = Mock()
        app = FastAPI()
        app.state.folders = self.folders
        app.state.git_sources = self.git
        app.state.desktop_tools = self.tools
        app.include_router(folder_router)
        app.include_router(git_router)
        app.include_router(git_draft_router)
        self.client = await self.enterAsyncContext(httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test"))

    # Fake FolderStore: models per-key rows, the before_commit hook, and code visibility in search.

    def inventory(self, key: str) -> FolderInventory:
        table = self.rows.get(key, {})
        files = {
            path: FileState(
                records[0].metadata["signature"],
                len(records),
                all(record.embedding is not None for record in records),
                records[0].metadata["source_hash"],
            )
            for path, records in table.items()
        }
        return FolderInventory(self.bound.get(key, ""), files)

    def _apply(self, key: str, delta: Any) -> None:
        self.bound[key] = delta.fingerprint
        table = self.rows.setdefault(key, {})
        for path in delta.removed:
            table.pop(path, None)
        table.update(delta.changed)

    def publish(self, key: str, delta: Any, *, before_commit: Any = None, source_revision: str | None = None) -> None:
        if self.fail_publish:
            raise OSError("commit failed")
        self._apply(key, delta)
        if source_revision is not None:
            self.db_revisions[key] = source_revision

    def touch(self, key: str, fingerprint: str, *, before_commit: Any = None, source_revision: str | None = None) -> None:
        self.bound[key] = fingerprint
        if source_revision is not None:
            self.db_revisions[key] = source_revision

    def candidates(
        self, store_keys: list[str], fingerprint: str, query: str, embedding: Any, limit: int = 10, *, hybrid_ids: Any = None, code_ids: Any = None
    ) -> list[dict]:
        rows = []
        for key in store_keys:
            for path, records in self.rows.get(key, {}).items():
                if is_folder_code(path) and key not in (code_ids or []):
                    continue
                for record in records:
                    rows.append(
                        {
                            "grant_id": key,
                            "path": path,
                            "ordinal": record.ordinal,
                            "content": record.content,
                            "score": 1.0,
                            "source_hash": record.metadata["source_hash"],
                            "start_line": record.start_line,
                            "end_line": record.end_line,
                        }
                    )
        return rows

    # Helpers

    def _sources_json(self) -> list[dict[str, Any]]:
        path = self.profile / "data" / "git_sources" / "sources.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    async def analyze(self, *, url: str | None = None, **options: Any) -> dict[str, Any]:
        response = await self.client.post("/desktop/indexer/git-drafts/analyze", json={"url": url or str(self.repo), **options})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    async def start(self, analysis: dict[str, Any], **options: Any) -> httpx.Response:
        return await self.client.post(
            f"/desktop/indexer/git-drafts/{analysis['draft_id']}/start",
            json={"review_token": analysis["review_token"], **options},
        )

    async def start_ready(self, *, url: str | None = None, **options: Any) -> str:
        analysis = await self.analyze(url=url, **options)
        response = await self.start(analysis, **options)
        self.assertEqual(response.status_code, 200, response.text)
        source_id = response.json()["id"]
        await self.git.wait(source_id)
        self.assertEqual((await self.row(source_id))["state"], "ready")
        return source_id

    async def row(self, source_id: str) -> dict[str, Any]:
        sources = (await self.client.get("/desktop/git")).json()["sources"]
        return next(item for item in sources if item["id"] == source_id)

    def snapshot(self, source_id: str, commit_sha: str) -> Path:
        return self.git.store.snapshot_dir(source_id, commit_sha)

    async def refresh(self, source_id: str, **body: Any) -> httpx.Response:
        return await self.client.post(f"/desktop/git/{source_id}/refresh", json=body)

    async def refresh_direct(self, source_id: str) -> str:
        return await self.git.refresh(
            source_id,
            token=None,
            branch=None,
            search_mode=None,
            include_code=None,
            file_patterns=None,
            exclude_patterns=None,
        )

    def seed_publication(self, name: str, *, db_publication: str, candidate_sha: str = _SHA_2, include_code: bool = True) -> DesktopGitStore:
        """A settled SHA_1 (include_code off) on disk, a journaled candidate "pub-2", and the DB committed at db_publication."""
        store = DesktopGitStore(self.root / name)
        settled = GitSourceRecord("src-crash", "Repo", "https://example.com/repo", "main", _SHA_1, include_code=False)
        store.save_record(settled)
        for sha in {_SHA_1, candidate_sha}:
            root = store.snapshot_dir(settled.id, sha)
            root.mkdir(parents=True, exist_ok=True)
            (root / "notes.txt").write_text("notes", encoding="utf-8")
        store.save_pending(replace(settled, commit_sha=candidate_sha, include_code=include_code), "pub-2")
        self.db_revisions["git:src-crash"] = db_publication
        return store

    # Tests

    async def test_branch_listing_uses_local_fixture_and_rejects_unsupported_urls(self) -> None:
        response = await self.client.post("/desktop/git/branches", json={"url": str(self.repo)})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"branches": ["main"], "default_branch": "main", "visibility": "public"})
        rejected = await self.client.post("/desktop/git/branches", json={"url": "http://example.invalid/a/b"})
        self.assertEqual(rejected.status_code, 422)

    async def test_reanalysis_reuses_the_fetched_draft_offline_when_only_filters_change(self) -> None:
        real_fetch = module.fetch_bare_commit
        calls: list[tuple[Any, ...]] = []

        async def counting(*args: Any, **kwargs: Any) -> tuple[str, str]:
            calls.append(args)
            return await real_fetch(*args, **kwargs)

        with patch.object(module, "fetch_bare_commit", counting):
            first = await self.analyze()
            second = await self.client.post(
                "/desktop/indexer/git-drafts/analyze",
                json={"draft_id": first["draft_id"], "url": str(self.repo), "file_patterns": ["*.md"]},
            )
        self.assertEqual(second.status_code, 200, second.text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(first["commit_sha"], self.first)
        self.assertEqual(first["total_files"], 2)
        self.assertEqual(second.json()["draft_id"], first["draft_id"])
        self.assertEqual(second.json()["total_files"], 1)
        self.assertNotEqual(second.json()["review_token"], first["review_token"])

    async def test_stale_review_token_and_changed_options_conflict(self) -> None:
        analysis = await self.analyze(include_code=True)
        wrong_token = await self.client.post(
            f"/desktop/indexer/git-drafts/{analysis['draft_id']}/start",
            json={"review_token": "not-the-token", "include_code": True},
        )
        self.assertEqual(wrong_token.status_code, 409)
        changed = await self.start(analysis, include_code=False)
        self.assertEqual(changed.status_code, 409)
        self.assertIn("Re-analyze", changed.json()["detail"])
        accepted = await self.start(analysis, include_code=True)
        self.assertEqual(accepted.status_code, 200, accepted.text)

    async def test_over_limit_analysis_is_reported_and_blocks_start(self) -> None:
        big = _init_repo(self.root / "big")
        commit = _commit(big, {f"part{index}.txt": b"x" * _BIG_FILE for index in range(6)}, "big")
        analysis = await self.analyze(url=str(big))
        self.assertTrue(analysis["over_limit"])
        self.assertEqual(analysis["commit_sha"], commit)
        response = await self.start(analysis)
        self.assertEqual(response.status_code, 422)
        self.assertIn("8,192-chunk", response.json()["detail"])
        self.assertEqual(self._sources_json(), [])

    async def test_idempotent_start_returns_the_tombstoned_source_and_discard_removes_the_draft(self) -> None:
        analysis = await self.analyze()
        first = await self.start(analysis)
        second = await self.start(analysis)
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(second.json(), first.json())
        self.assertEqual(len(self._sources_json()), 1)
        await self.git.wait(first.json()["id"])
        stale = await self.client.post(
            f"/desktop/indexer/git-drafts/{analysis['draft_id']}/start",
            json={"review_token": "bad-token"},
        )
        self.assertEqual(stale.status_code, 409)

        discard_me = await self.analyze()
        draft_dir = self.git.store.draft_dir(discard_me["draft_id"])
        self.assertTrue(draft_dir.exists())
        discarded = await self.client.delete(f"/desktop/indexer/git-drafts/{discard_me['draft_id']}")
        self.assertEqual(discarded.json(), {"ok": True})
        self.assertFalse(draft_dir.exists())
        again = await self.client.delete(f"/desktop/indexer/git-drafts/{discard_me['draft_id']}")
        self.assertEqual(again.status_code, 200)
        gone = await self.start(discard_me)
        self.assertEqual(gone.status_code, 404)

    async def test_hybrid_and_text_sources_reach_unified_search_and_preview(self) -> None:
        for mode in ("hybrid", "text"):
            with self.subTest(mode=mode):
                source_id = await self.start_ready(search_mode=mode)
                self.assertEqual((await self.row(source_id))["search_mode"], mode)
                scoped = await self.client.post(
                    "/desktop/folders/search",
                    json={"query": "alpha", "source_id": f"git:{source_id}"},
                )
                self.assertEqual(scoped.status_code, 200, scoped.text)
                hits = scoped.json()
                self.assertIn("notes.txt", [hit["path"] for hit in hits])
                self.assertTrue(all(hit["source_id"] == f"git:{source_id}" and hit["source_kind"] == "git" for hit in hits))
                merged = await self.client.post("/desktop/folders/search", json={"query": "alpha"})
                self.assertIn(f"git:{source_id}", {hit["source_id"] for hit in merged.json()})
                preview = await self.client.post(
                    "/desktop/folders/preview",
                    json={"path": "notes.txt", "source_id": f"git:{source_id}"},
                )
                self.assertEqual(preview.status_code, 200, preview.text)
                self.assertIn("alpha", preview.json()["content"])
        self.assertTrue(self.model.aembed_documents.await_count >= 1)

    async def test_code_visibility_contract_applies_to_local_and_chat_reads(self) -> None:
        _commit(self.repo, {"engine.py": "def start_engine():\n    return True\n"}, "code")
        with_code = await self.start_ready(include_code=True)
        without_code = await self.start_ready(include_code=False)
        for local_search in (True, False):
            with self.subTest(local=local_search):
                included = [hit["path"] for hit in await self.git.search("start_engine", with_code, local=local_search)]
                excluded = [hit["path"] for hit in await self.git.search("start_engine", without_code, local=local_search)]
                self.assertIn("engine.py", included)
                self.assertNotIn("engine.py", excluded)
        self.assertIn("start_engine", await self.git.preview(with_code, "engine.py"))
        with self.assertRaises(KeyError):
            await self.git.preview(without_code, "engine.py")

    async def test_new_commit_refresh_updates_the_index_and_prunes_the_previous_snapshot(self) -> None:
        source_id = await self.start_ready()
        second = _commit(self.repo, {"notes.txt": "beta notes"}, "second")
        response = await self.refresh(source_id)
        self.assertEqual(response.status_code, 200, response.text)
        await self.git.wait(source_id)
        self.assertEqual(self.git.store.get_record(source_id).commit_sha, second)
        self.assertFalse(self.snapshot(source_id, self.first).exists())
        self.assertTrue(self.snapshot(source_id, second).is_dir())
        contents = [hit["content"] for hit in await self.git.search("notes", source_id)]
        self.assertTrue(any("beta" in content for content in contents))
        self.assertFalse(any("alpha" in content for content in contents))

    async def test_same_sha_refresh_widens_code_without_exclusive_create_collisions(self) -> None:
        _commit(self.repo, {"engine.py": "def start_engine():\n    return True\n"}, "code")
        source_id = await self.start_ready(include_code=False)
        snapshot = self.snapshot(source_id, self.git.store.get_record(source_id).commit_sha or "")
        self.assertFalse((snapshot / "engine.py").exists())
        response = await self.refresh(source_id, include_code=True)
        self.assertEqual(response.status_code, 200, response.text)
        await self.git.wait(source_id)
        self.assertTrue((snapshot / "engine.py").is_file())
        self.assertTrue(self.git.store.get_record(source_id).include_code)
        self.assertEqual((await self.row(source_id))["state"], "ready")
        self.assertIn("engine.py", [hit["path"] for hit in await self.git.search("start_engine", source_id, local=False)])

    async def test_failed_publication_restores_prior_metadata_snapshot_and_results(self) -> None:
        source_id = await self.start_ready()
        second = _commit(self.repo, {"notes.txt": "beta notes"}, "second")
        self.fail_publish = True
        response = await self.refresh(source_id)
        self.assertEqual(response.status_code, 200, response.text)
        await self.git.wait(source_id)
        self.assertEqual(self.git.store.get_record(source_id).commit_sha, self.first)
        self.assertTrue(self.snapshot(source_id, self.first).is_dir())
        self.assertFalse(self.snapshot(source_id, second).exists())
        self.assertEqual(self.git.store.list_pending(), {})
        self.assertEqual((await self.row(source_id))["state"], "error")
        contents = [hit["content"] for hit in await self.git.search("notes", source_id)]
        self.assertTrue(any("alpha" in content for content in contents))

    async def test_over_limit_refresh_preserves_prior_commit_snapshot_and_results(self) -> None:
        source_id = await self.start_ready()
        _commit(self.repo, {f"part{index}.txt": b"x" * _BIG_FILE for index in range(6)}, "big")
        response = await self.refresh(source_id)
        self.assertEqual(response.status_code, 422)
        self.assertIn("8,192-chunk", response.json()["detail"])
        self.assertEqual(self.git.store.get_record(source_id).commit_sha, self.first)
        self.assertTrue(self.snapshot(source_id, self.first).is_dir())
        self.assertEqual((await self.row(source_id))["commit_sha"], self.first)
        self.assertIn("alpha", " ".join(hit["content"] for hit in await self.git.search("notes", source_id)))

    async def test_refresh_requires_a_token_for_private_sources_and_never_persists_it(self) -> None:
        real_fetch = module.fetch_bare_commit

        async def without_token(bare: Path, url: str, branch: str | None = None, token: str | None = None, **kwargs: Any) -> tuple[str, str]:
            # The local fixture rejects credentials, so the token is only carried in the request, never fetched with.
            return await real_fetch(bare, url, branch, None, **kwargs)

        with patch.object(module, "fetch_bare_commit", without_token):
            analysis = await self.analyze(git_token="ghp_secret_value_123")
            response = await self.start(analysis)
            self.assertEqual(response.status_code, 200, response.text)
            source_id = response.json()["id"]
            await self.git.wait(source_id)
        self.assertNotIn("ghp_secret_value_123", (self.profile / "data" / "git_sources" / "sources.json").read_text(encoding="utf-8"))
        self.assertTrue(self._sources_json()[0]["requires_token"])
        refused = await self.refresh(source_id)
        self.assertEqual(refused.status_code, 401)
        self.assertIn("Personal access token required", refused.json()["detail"])

    async def test_delete_revokes_tool_choice_snapshots_and_the_store_key(self) -> None:
        source_id = await self.start_ready()
        response = await self.client.delete(f"/desktop/git/{source_id}")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"ok": True})
        self.tools.remove_choice.assert_called_once_with(f"git:{source_id}")
        self.store.remove.assert_called_with(f"git:{source_id}")
        self.assertFalse((self.profile / "data" / "git_sources" / "snapshots" / source_id).exists())
        self.assertEqual((await self.client.get("/desktop/git")).json()["sources"], [])
        missing = await self.client.delete(f"/desktop/git/{source_id}")
        self.assertEqual(missing.status_code, 404)

    async def test_close_cancels_active_jobs_and_clears_draft_directories(self) -> None:
        async def blocked(store_key: str, *, is_cancelled: Any, **_: Any) -> dict[str, Any]:
            while not is_cancelled():
                await asyncio.sleep(0.01)
            return {"semantic_available": False, "processed": 0, "skipped": 0, "cancelled": True}

        with patch.object(self.folders, "index_external_source", blocked):
            await self.analyze()
            analysis = await self.analyze()
            response = await self.start(analysis)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertTrue(self.git.scanning)
            await self.git.close()
        self.assertFalse(self.git.scanning)
        self.assertFalse(self.git.store.drafts_dir.exists())

    async def test_source_analysis_reads_the_snapshot_offline_with_the_requested_filters(self) -> None:
        source_id = await self.start_ready()
        response = await self.client.post(f"/desktop/git/{source_id}/analyze", json={"file_patterns": ["*.md"]})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["total_files"], 1)
        self.assertEqual(response.json()["commit_sha"], self.first)
        missing = await self.client.post("/desktop/git/unknown-source/analyze", json={})
        self.assertEqual(missing.status_code, 404)

    async def test_corrupt_store_on_startup_leaves_database_keys_alone(self) -> None:
        profile = self.root / "corrupt"
        metadata = profile / "data" / "git_sources"
        metadata.mkdir(parents=True)
        (metadata / "sources.json").write_text("{not json", encoding="utf-8")
        with patch.object(self.folders, "prune_external_keys") as prune:
            DesktopGitSources(profile, self.folders, allow_local_fixture=True)
        prune.assert_not_called()

    async def test_same_sha_options_refresh_crashed_before_db_commit_keeps_the_settled_options(self) -> None:
        store = self.seed_publication("same-before", db_publication="pub-1", candidate_sha=_SHA_1)
        DesktopGitSources(self.root / "same-before", self.folders, allow_local_fixture=True)
        record = store.get_record("src-crash")
        self.assertEqual((record.commit_sha, record.include_code), (_SHA_1, False))
        self.assertTrue(store.has_snapshot("src-crash", _SHA_1))
        self.assertEqual(store.list_pending(), {})

    async def test_same_sha_options_refresh_crashed_after_db_commit_promotes_the_new_options(self) -> None:
        store = self.seed_publication("same-after", db_publication="pub-2", candidate_sha=_SHA_1)
        DesktopGitSources(self.root / "same-after", self.folders, allow_local_fixture=True)
        record = store.get_record("src-crash")
        self.assertEqual((record.commit_sha, record.include_code), (_SHA_1, True))
        self.assertTrue(store.has_snapshot("src-crash", _SHA_1))
        self.assertEqual(store.list_pending(), {})

    async def test_crash_before_db_commit_keeps_the_settled_sha_and_prunes_the_candidate(self) -> None:
        store = self.seed_publication("crash-before", db_publication="pub-1")
        DesktopGitSources(self.root / "crash-before", self.folders, allow_local_fixture=True)
        self.assertEqual(store.get_record("src-crash").commit_sha, _SHA_1)
        self.assertTrue(store.has_snapshot("src-crash", _SHA_1))
        self.assertFalse(store.snapshot_dir("src-crash", _SHA_2).exists())
        self.assertEqual(store.list_pending(), {})

    async def test_crash_after_db_commit_promotes_the_candidate_and_prunes_the_settled_snapshot(self) -> None:
        store = self.seed_publication("crash-after", db_publication="pub-2")
        DesktopGitSources(self.root / "crash-after", self.folders, allow_local_fixture=True)
        self.assertEqual(store.get_record("src-crash").commit_sha, _SHA_2)
        self.assertTrue(store.has_snapshot("src-crash", _SHA_2))
        self.assertFalse(store.snapshot_dir("src-crash", _SHA_1).exists())
        self.assertEqual(store.list_pending(), {})

    async def test_unreachable_database_keeps_the_journal_and_both_snapshots_until_it_answers(self) -> None:
        store = self.seed_publication("crash-down", db_publication="pub-1")
        self.store.source_revisions.side_effect = ConnectionError("database down")
        DesktopGitSources(self.root / "crash-down", self.folders, allow_local_fixture=True)
        self.assertEqual(store.get_record("src-crash").commit_sha, _SHA_1)
        self.assertEqual(set(store.list_pending()), {"src-crash"})
        self.assertTrue(store.has_snapshot("src-crash", _SHA_1))
        self.assertTrue(store.has_snapshot("src-crash", _SHA_2))
        self.store.source_revisions.side_effect = None
        self.store.source_revisions.return_value = {"git:src-crash": "pub-1"}
        DesktopGitSources(self.root / "crash-down", self.folders, allow_local_fixture=True)
        self.assertEqual(store.list_pending(), {})
        self.assertFalse(store.snapshot_dir("src-crash", _SHA_2).exists())
        self.assertEqual(store.get_record("src-crash").commit_sha, _SHA_1)

    async def test_overlapping_refresh_never_rolls_back_to_a_pruned_snapshot(self) -> None:
        source_id = await self.start_ready()
        first = self.first
        second = _commit(self.repo, {"notes.txt": "beta notes"}, "second")
        real_fetch = module.fetch_bare_commit
        real_index = self.folders.index_external_source
        held: list[asyncio.Event] = []
        fetch_held = asyncio.Event()
        release_first = asyncio.Event()
        index_calls: list[str] = []

        async def gated_fetch(*args: Any, **kwargs: Any) -> tuple[str, str]:
            result = await real_fetch(*args, **kwargs)
            if held:
                fetch_held.set()
                await held.pop().wait()
            return result

        async def gated_index(store_key: str, **kwargs: Any) -> dict[str, Any]:
            index_calls.append(store_key)
            if len(index_calls) == 1:
                await release_first.wait()
                return await real_index(store_key, **kwargs)
            raise OSError("index failed")

        with patch.object(module, "fetch_bare_commit", gated_fetch), patch.object(self.folders, "index_external_source", gated_index):
            # Refresh 1 commits `second`, but its job is held before publishing.
            await self.refresh_direct(source_id)
            third = _commit(self.repo, {"notes.txt": "gamma notes"}, "third")
            release_second = asyncio.Event()
            held.append(release_second)
            # Refresh 2 has fetched `third` and is paused before it settles against the source.
            overlapping = asyncio.create_task(self.refresh_direct(source_id))
            await asyncio.wait_for(fetch_held.wait(), 5)
            release_first.set()
            await self.git.wait(source_id)
            release_second.set()
            await overlapping
            await self.git.wait(source_id)

        self.assertEqual(self.git.store.get_record(source_id).commit_sha, second)
        # The DB records the publication id, which is unique per publication, not the commit itself.
        self.assertIn(f"git:{source_id}", self.db_revisions)
        self.assertNotEqual(self.db_revisions[f"git:{source_id}"], second)
        self.assertTrue(self.snapshot(source_id, second).is_dir())
        self.assertFalse(self.snapshot(source_id, first).exists())
        self.assertFalse(self.snapshot(source_id, third).exists())
        self.assertEqual(self.git.store.list_pending(), {})
        self.assertEqual((await self.row(source_id))["state"], "error")

    async def test_failure_after_db_commit_promotes_the_candidate_instead_of_deleting_it(self) -> None:
        source_id = await self.start_ready()
        second = _commit(self.repo, {"notes.txt": "beta notes"}, "second")
        publish = self.store.publish.side_effect

        def publish_then_fail(key: str, delta: Any, **kwargs: Any) -> None:
            publish(key, delta, **kwargs)
            raise OSError("connection lost after commit")

        self.store.publish.side_effect = publish_then_fail
        response = await self.refresh(source_id)
        self.assertEqual(response.status_code, 200, response.text)
        await self.git.wait(source_id)
        self.store.publish.side_effect = publish
        self.assertEqual(self.git.store.get_record(source_id).commit_sha, second)
        self.assertTrue(self.snapshot(source_id, second).is_dir())
        self.assertFalse(self.snapshot(source_id, self.first).exists())
        self.assertEqual(self.git.store.list_pending(), {})
        self.assertEqual((await self.row(source_id))["state"], "ready")

    async def test_unknown_database_outcome_blocks_refresh_and_reconciles_once_the_database_answers(self) -> None:
        source_id = await self.start_ready()
        second = _commit(self.repo, {"notes.txt": "beta notes"}, "second")
        publish = self.store.publish.side_effect
        answer = self.store.source_revisions.side_effect

        def publish_then_fail(key: str, delta: Any, **kwargs: Any) -> None:
            publish(key, delta, **kwargs)
            raise OSError("connection lost after commit")

        self.store.publish.side_effect = publish_then_fail
        self.store.source_revisions.side_effect = ConnectionError("database down")
        response = await self.refresh(source_id)
        self.assertEqual(response.status_code, 200, response.text)
        await self.git.wait(source_id)
        self.assertEqual((await self.row(source_id))["state"], "error")
        self.assertEqual(set(self.git.store.list_pending()), {source_id})
        self.assertEqual(self.git.store.get_record(source_id).commit_sha, self.first)
        self.assertTrue(self.snapshot(source_id, self.first).is_dir())
        self.assertTrue(self.snapshot(source_id, second).is_dir())

        blocked = await self.refresh(source_id)
        self.assertEqual(blocked.status_code, 422, blocked.text)
        self.assertIn("previous indexing state", blocked.json()["detail"])
        self.assertEqual(set(self.git.store.list_pending()), {source_id})

        self.store.publish.side_effect = publish
        self.store.source_revisions.side_effect = answer
        response = await self.refresh(source_id)
        self.assertEqual(response.status_code, 200, response.text)
        await self.git.wait(source_id)
        self.assertEqual(self.git.store.get_record(source_id).commit_sha, second)
        self.assertFalse(self.snapshot(source_id, self.first).exists())
        self.assertEqual(self.git.store.list_pending(), {})
        self.assertEqual((await self.row(source_id))["state"], "ready")

    async def test_implicit_refresh_follows_a_branch_change_published_by_an_overlapping_job(self) -> None:
        source_id = await self.start_ready()
        _git(self.repo, "checkout", "-q", "-b", "release")
        release_sha = _commit(self.repo, {"release.txt": "release notes"}, "release")
        _git(self.repo, "checkout", "-q", "main")
        real_fetch = module.fetch_bare_commit
        real_index = self.folders.index_external_source
        fetches = 0
        fetch_arrived = asyncio.Event()
        fetch_gate = asyncio.Event()
        job_gate = asyncio.Event()

        async def gated_fetch(*args: Any, **kwargs: Any) -> tuple[str, str]:
            nonlocal fetches
            fetches += 1
            result = await real_fetch(*args, **kwargs)
            if fetches == 2:
                # The implicit refresh has read `main` and is paused before it settles against the source.
                fetch_arrived.set()
                await fetch_gate.wait()
            return result

        async def held_index(store_key: str, **kwargs: Any) -> dict[str, Any]:
            await job_gate.wait()
            return await real_index(store_key, **kwargs)

        with patch.object(module, "fetch_bare_commit", gated_fetch), patch.object(self.folders, "index_external_source", held_index):
            first = await self.refresh(source_id, branch="release")
            self.assertEqual(first.status_code, 200, first.text)
            implicit = asyncio.create_task(self.refresh_direct(source_id))
            await asyncio.wait_for(fetch_arrived.wait(), 5)
            job_gate.set()
            await self.git.wait(source_id)
            fetch_gate.set()
            await implicit
            await self.git.wait(source_id)

        self.assertEqual(fetches, 3)
        record = self.git.store.get_record(source_id)
        self.assertEqual((record.branch, record.commit_sha), ("release", release_sha))
        self.assertEqual((await self.row(source_id))["state"], "ready")
        self.assertEqual(self.git.store.list_pending(), {})

    async def test_draft_analysis_stays_pinned_while_burst_drafts_arrive(self) -> None:
        real_inspect = module.inspect_commit_tree
        paused = asyncio.Event()
        release = asyncio.Event()

        async def pausing(bare: Path, *args: Any, **kwargs: Any) -> Any:
            if bare.name == "pinned-analysis" and not paused.is_set():
                paused.set()
                await release.wait()
            return await real_inspect(bare, *args, **kwargs)

        def analyze(draft_id: str) -> Any:
            return self.client.post("/desktop/indexer/git-drafts/analyze", json={"draft_id": draft_id, "url": str(self.repo)})

        with patch.object(module, "inspect_commit_tree", pausing):
            pinned = asyncio.create_task(analyze("pinned-analysis"))
            await asyncio.wait_for(paused.wait(), 5)
            burst = await asyncio.gather(*(analyze(f"burst-{index}") for index in range(16)))
            self.assertTrue(self.git.store.draft_dir("pinned-analysis").is_dir())
            release.set()
            held = await pinned
        self.assertEqual(held.status_code, 200, held.text)
        self.assertTrue(all(response.status_code in (200, 422) for response in burst))
        start = await self.client.post(
            "/desktop/indexer/git-drafts/pinned-analysis/start",
            json={"review_token": held.json()["review_token"]},
        )
        self.assertEqual(start.status_code, 200, start.text)
        await self.git.wait(start.json()["id"])

    async def test_draft_start_stays_pinned_while_burst_drafts_arrive(self) -> None:
        analysis = await self.analyze(draft_id="pinned-start")
        real_materialize = module.materialize_blobs
        paused = asyncio.Event()
        release = asyncio.Event()

        async def pausing(bare: Path, target: Path, blobs: Any, **kwargs: Any) -> None:
            if bare.name == "pinned-start" and not paused.is_set():
                paused.set()
                await release.wait()
            await real_materialize(bare, target, blobs, **kwargs)

        def analyze(draft_id: str) -> Any:
            return self.client.post("/desktop/indexer/git-drafts/analyze", json={"draft_id": draft_id, "url": str(self.repo)})

        with patch.object(module, "materialize_blobs", pausing):
            starting = asyncio.create_task(self.start(analysis))
            await asyncio.wait_for(paused.wait(), 5)
            burst = await asyncio.gather(*(analyze(f"start-burst-{index}") for index in range(16)))
            self.assertTrue(self.git.store.draft_dir("pinned-start").is_dir())
            release.set()
            response = await starting
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(all(item.status_code in (200, 422) for item in burst))
        await self.git.wait(response.json()["id"])
        self.assertEqual((await self.row(response.json()["id"]))["state"], "ready")

    async def test_failed_draft_fetch_removes_its_directory(self) -> None:
        async def failing(bare: Path, *args: Any, **kwargs: Any) -> tuple[str, str]:
            bare.mkdir(parents=True, exist_ok=True)
            (bare / "partial").write_text("partial", encoding="utf-8")
            raise module.GitTransportError("fetch failed")

        with patch.object(module, "fetch_bare_commit", failing):
            response = await self.client.post(
                "/desktop/indexer/git-drafts/analyze",
                json={"draft_id": "failed-draft", "url": str(self.repo)},
            )
        self.assertEqual(response.status_code, 422, response.text)
        self.assertFalse(self.git.store.draft_dir("failed-draft").exists())

    async def test_in_flight_draft_fetches_are_bounded_and_the_overflow_is_rejected(self) -> None:
        release = asyncio.Event()
        started = 0
        real_fetch = module.fetch_bare_commit

        async def held(*args: Any, **kwargs: Any) -> tuple[str, str]:
            nonlocal started
            started += 1
            result = await real_fetch(*args, **kwargs)
            await release.wait()
            return result

        def analyze(draft_id: str) -> Any:
            return self.client.post("/desktop/indexer/git-drafts/analyze", json={"draft_id": draft_id, "url": str(self.repo)})

        with patch.object(module, "fetch_bare_commit", held):
            tasks = [asyncio.create_task(analyze(f"held-{index}")) for index in range(16)]
            for _ in range(500):
                if started == 16:
                    break
                await asyncio.sleep(0.01)
            self.assertEqual(started, 16)
            overflow = await analyze("held-overflow")
            self.assertEqual(overflow.status_code, 422, overflow.text)
            self.assertIn("Too many repository reviews", overflow.json()["detail"])
            release.set()
            responses = await asyncio.gather(*tasks)
        for response in responses:
            self.assertEqual(response.status_code, 200, response.text)

    async def test_widening_filters_offline_counts_every_file_in_the_commit(self) -> None:
        _commit(self.repo, {"engine.py": "def start_engine():\n    return True\n"}, "code")
        source_id = await self.start_ready(include_code=False)
        response = await self.client.post(f"/desktop/git/{source_id}/analyze", json={"include_code": True})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["total_files"], 3)
        self.assertNotIn(_LEGACY_WARNING, response.json().get("warnings", []))

    async def test_legacy_snapshot_without_a_manifest_warns_that_widening_is_partial(self) -> None:
        _commit(self.repo, {"engine.py": "def start_engine():\n    return True\n"}, "code")
        source_id = await self.start_ready(include_code=False)
        commit_sha = self.git.store.get_record(source_id).commit_sha
        (self.profile / "data" / "git_sources" / "trees" / source_id / f"{commit_sha}.json").unlink()
        response = await self.client.post(f"/desktop/git/{source_id}/analyze", json={"include_code": True})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["total_files"], 2)
        self.assertIn(_LEGACY_WARNING, response.json()["warnings"])

    async def test_rejected_over_limit_refresh_keeps_the_snapshot_a_prior_job_just_published(self) -> None:
        source_id = await self.start_ready(include_code=False)
        # Code files only count toward the limit once a refresh widens the filters to include them.
        big = _commit(self.repo, {f"part{index}.py": b"x" * _BIG_FILE for index in range(6)}, "big code")
        real_fetch = module.fetch_bare_commit
        real_index = self.folders.index_external_source
        fetches = 0
        job_gate = asyncio.Event()
        fetch_arrived = asyncio.Event()
        fetch_gate = asyncio.Event()

        async def gated_fetch(*args: Any, **kwargs: Any) -> tuple[str, str]:
            nonlocal fetches
            fetches += 1
            result = await real_fetch(*args, **kwargs)
            if fetches == 2:
                # The widening refresh has read the pre-job record and is paused before it checks the limit.
                fetch_arrived.set()
                await fetch_gate.wait()
            return result

        async def held_index(store_key: str, **kwargs: Any) -> dict[str, Any]:
            await job_gate.wait()
            return await real_index(store_key, **kwargs)

        with patch.object(module, "fetch_bare_commit", gated_fetch), patch.object(self.folders, "index_external_source", held_index):
            first = await self.refresh(source_id, include_code=False)
            self.assertEqual(first.status_code, 200, first.text)
            widening = asyncio.create_task(self.refresh(source_id, include_code=True))
            await asyncio.wait_for(fetch_arrived.wait(), 5)
            job_gate.set()
            await self.git.wait(source_id)
            fetch_gate.set()
            rejected = await widening

        self.assertEqual(rejected.status_code, 422, rejected.text)
        self.assertIn("8,192-chunk", rejected.json()["detail"])
        self.assertEqual(self.git.store.get_record(source_id).commit_sha, big)
        self.assertTrue(self.snapshot(source_id, big).is_dir())
        self.assertIn("alpha", " ".join(hit["content"] for hit in await self.git.search("notes", source_id)))

    async def test_implicit_refresh_recovers_through_the_branch_an_overlapping_job_settles(self) -> None:
        _git(self.repo, "checkout", "-q", "-b", "old-branch")
        _commit(self.repo, {"old.txt": "old notes"}, "old")
        _git(self.repo, "checkout", "-q", "-b", "new-branch", "main")
        new_sha = _commit(self.repo, {"fresh.txt": "fresh notes"}, "new")
        _git(self.repo, "checkout", "-q", "main")
        analysis = await self.analyze(branch="old-branch")
        started = await self.start(analysis)
        self.assertEqual(started.status_code, 200, started.text)
        source_id = started.json()["id"]
        await self.git.wait(source_id)
        _git(self.repo, "branch", "-D", "old-branch")

        real_fetch = module.fetch_bare_commit
        real_index = self.folders.index_external_source
        fetch_arrived = asyncio.Event()
        fetch_gate = asyncio.Event()
        job_gate = asyncio.Event()

        async def gated_fetch(bare: Path, url: str, branch: str | None = None, token: str | None = None, **kwargs: Any) -> tuple[str, str]:
            if branch == "old-branch" and not fetch_arrived.is_set():
                # The implicit refresh reads the deleted old branch and is paused until the overlapping job settles.
                fetch_arrived.set()
                await fetch_gate.wait()
            return await real_fetch(bare, url, branch, token, **kwargs)

        async def held_index(store_key: str, **kwargs: Any) -> dict[str, Any]:
            await job_gate.wait()
            return await real_index(store_key, **kwargs)

        with patch.object(module, "fetch_bare_commit", gated_fetch), patch.object(self.folders, "index_external_source", held_index):
            switched = await self.refresh(source_id, branch="new-branch")
            self.assertEqual(switched.status_code, 200, switched.text)
            implicit = asyncio.create_task(self.refresh_direct(source_id))
            await asyncio.wait_for(fetch_arrived.wait(), 5)
            job_gate.set()
            await self.git.wait(source_id)
            fetch_gate.set()
            recovered = await implicit
            await self.git.wait(source_id)

        self.assertEqual(recovered, source_id)
        record = self.git.store.get_record(source_id)
        self.assertEqual((record.branch, record.commit_sha), ("new-branch", new_sha))
        self.assertEqual((await self.row(source_id))["state"], "ready")
        self.assertEqual(self.git.store.list_pending(), {})

    async def test_recovered_publication_invalidates_cached_folder_stats_for_the_source(self) -> None:
        source_id = await self.start_ready()
        key = f"git:{source_id}"
        second = _commit(self.repo, {"notes.txt": "beta notes"}, "second")
        publish = self.store.publish.side_effect

        def publish_then_fail(store_key: str, delta: Any, **kwargs: Any) -> None:
            publish(store_key, delta, **kwargs)
            # A read that lands between the DB commit and promotion caches the pre-refresh stats.
            self.folders._stats_cache[key] = {"file_count": 2, "chunk_count": 1, "size_bytes": 1, "last_indexed_at": None}
            raise OSError("connection lost after commit")

        self.store.publish.side_effect = publish_then_fail
        response = await self.refresh(source_id)
        self.assertEqual(response.status_code, 200, response.text)
        await self.git.wait(source_id)
        self.store.publish.side_effect = publish

        self.assertEqual(self.git.store.get_record(source_id).commit_sha, second)
        self.assertEqual((await self.row(source_id))["state"], "ready")
        self.assertNotIn(key, self.folders._stats_cache)
        self.store.stats.return_value = {key: {"file_count": 2, "chunk_count": 9, "size_bytes": 20, "last_indexed_at": None}}
        self.assertEqual((await self.row(source_id))["chunk_count"], 9)


if __name__ == "__main__":
    unittest.main()
