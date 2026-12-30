"""Remote Git sources for desktop search: reviewed drafts, immutable snapshots, and refresh."""

from __future__ import annotations

import asyncio
import contextlib
import math
import os
import secrets
import shutil
import time
import weakref
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, SecretStr, StrictBool

from ragtime.desktop_documents import DESKTOP_SUFFIXES
from ragtime.desktop_git_store import DesktopGitStore, GitSourceRecord
from ragtime.desktop_git_transport import (
    GitAuthError,
    GitTransportError,
    derive_repo_label,
    fetch_bare_commit,
    inspect_commit_tree,
    kill_tracked_processes,
    list_remote_branches,
    materialize_blobs,
    resolve_git_executable,
    validate_git_branch,
    validate_git_url,
)
from ragtime.desktop_indexer_utils import (
    DESKTOP_CHUNK_CHARS,
    DESKTOP_MAX_CHUNKS,
    build_analysis_result,
    is_prunable_directory,
    matches_source_filters,
    normalize_glob_patterns,
)
from ragtime.search.extraction import CODE_EXTENSIONS

if TYPE_CHECKING:
    from ragtime.desktop_folders import DesktopFolders

_CODE_SUFFIXES = CODE_EXTENSIONS - DESKTOP_SUFFIXES
_MAX_DRAFTS = 16
_DRAFT_TTL_SECONDS = 1800.0
_MAX_TOMBSTONES = 64
_STAT_FIELDS = ("file_count", "chunk_count", "size_bytes", "last_indexed_at")
_STALE_DETAIL = "Review is out of date. Re-analyze before indexing."
_OVER_LIMIT_DETAIL = "Source exceeds the 8,192-chunk limit."
_MISSING_SNAPSHOT_DETAIL = "Repository snapshot is missing. Fetch and re-index to restore search."
_TOKEN_REQUIRED_DETAIL = "Personal access token required to refresh this repository."
_AUTH_DETAIL = "Git authentication failed. Check the access token."
_INDEX_DETAIL = "Could not index this repository. Check the installed search resources."
_UNVERIFIED_DETAIL = "Cannot refresh until previous indexing state is verified."
_UNAVAILABLE_DETAIL = "Git is not available. Install Git to index repositories."
_CLOSING_DETAIL = "Git sources are closing."
_BUSY_DETAIL = "Too many repository reviews are in progress. Finish or cancel an open review."
_LEGACY_WARNING = "Offline estimate covers only previously downloaded files until the next fetch."
_SearchMode = Literal["hybrid", "text"]
_Options = tuple[_SearchMode, bool, tuple[str, ...], tuple[str, ...]]
_Entry = tuple[str, str, int]  # relative path, blob SHA, size in bytes


class DraftNotFoundError(KeyError):
    pass


class StaleReviewError(RuntimeError):
    pass


class OverLimitError(ValueError):
    pass


@dataclass
class _GitDraft:
    url: str
    branch: str
    commit_sha: str
    requires_token: bool
    created_at: float
    review_token: str | None = None
    reviewed_options: _Options | None = None
    over_limit: bool = False


def _options(
    search_mode: _SearchMode,
    include_code: bool,
    file_patterns: Sequence[str] | None,
    exclude_patterns: Sequence[str] | None,
) -> _Options:
    return (search_mode, include_code, normalize_glob_patterns(file_patterns), normalize_glob_patterns(exclude_patterns))


def _ancestors(path: str) -> list[str]:
    parts = path.split("/")
    return ["/".join(parts[:index]) for index in range(1, len(parts))]


def _eligible(entries: Sequence[_Entry], options: _Options) -> list[_Entry]:
    _, include_code, file_patterns, exclude_patterns = options
    selected: list[_Entry] = []
    for entry in entries:
        path = entry[0]
        if any(is_prunable_directory(directory, exclude_patterns) for directory in _ancestors(path)):
            continue
        if matches_source_filters(
            path,
            include_code=include_code,
            file_patterns=file_patterns,
            exclude_patterns=exclude_patterns,
            allowed_doc_suffixes=DESKTOP_SUFFIXES,
            allowed_code_suffixes=_CODE_SUFFIXES,
        ):
            selected.append(entry)
    return selected


def _estimated_chunks(selected: Sequence[_Entry]) -> int:
    return sum(max(1, math.ceil(size / DESKTOP_CHUNK_CHARS)) for _, _, size in selected)


def _files(selected: Sequence[_Entry]) -> dict[str, str]:
    return {path: sha for path, sha, _ in selected}


def _selected_within_limit(entries: Sequence[_Entry], options: _Options) -> list[_Entry]:
    selected = _eligible(entries, options)
    if _estimated_chunks(selected) > DESKTOP_MAX_CHUNKS:
        raise OverLimitError(_OVER_LIMIT_DETAIL)
    return selected


def _refresh_options(
    base: GitSourceRecord,
    search_mode: _SearchMode | None,
    include_code: bool | None,
    file_patterns: Sequence[str] | None,
    exclude_patterns: Sequence[str] | None,
) -> _Options:
    """Apply only the caller's explicit overrides on top of the source's current options."""
    return _options(
        search_mode or base.search_mode,
        base.include_code if include_code is None else include_code,
        base.file_patterns if file_patterns is None else file_patterns,
        base.exclude_patterns if exclude_patterns is None else exclude_patterns,
    )


def _same_token(expected: str, given: str) -> bool:
    return secrets.compare_digest(expected.encode(), given.encode())


def _analysis(
    *,
    label: str,
    selected: Sequence[_Entry],
    dirs: set[str],
    skipped: int,
    scanned: int,
    options: _Options,
    elapsed: float,
    review_token: str = "",
    branch: str | None = None,
    commit_sha: str | None = None,
) -> dict[str, Any]:
    return build_analysis_result(
        label=label,
        entries=[(path, size) for path, _, size in selected],
        seen_dirs=dirs,
        skipped_files=skipped,
        scanned_entries=scanned,
        location_warnings=(),
        is_network=False,
        elapsed_seconds=elapsed,
        review_token=review_token,
        branch=branch,
        commit_sha=commit_sha,
        current_excludes=options[3],
    )


class DesktopGitSources:
    def __init__(self, profile_root: Path, folders: DesktopFolders, *, allow_local_fixture: bool = False) -> None:
        self._profile_root = profile_root
        self._folders = folders
        self._allow_local_fixture = allow_local_fixture
        self.store = DesktopGitStore(profile_root)
        self._jobs: dict[str, asyncio.Task[None]] = {}
        self._statuses: dict[str, dict[str, Any]] = {}
        self._cancelled: set[str] = set()
        self._processes: set[asyncio.subprocess.Process] = set()
        self._revisions: dict[str, int] = {}
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        self._drafts: dict[str, _GitDraft] = {}
        self._draft_table_lock = asyncio.Lock()
        # Refcounted draft pins held for a whole analyze or start, guarded by _draft_table_lock.
        self._pinned_drafts: dict[str, int] = {}
        self._started: OrderedDict[str, tuple[str, str]] = OrderedDict()
        self._closing = False
        self._cleanup_on_startup()

    def _cleanup_on_startup(self) -> None:
        try:
            self._reconcile_pending()
            active_ids = self.store.cleanup_orphans()
        except (ValueError, OSError):
            # A corrupt store has no trustworthy active set, so DB keys are left alone.
            with contextlib.suppress(OSError, ValueError):
                self.store.clear_all_draft_dirs()
            return
        self._folders.prune_external_keys("git:", [f"git:{source_id}" for source_id in active_ids])

    def _reconcile_pending(self) -> None:
        """Settle journaled publications against the database before pruning snapshots."""
        for source_id in self.store.list_pending():
            self._reconcile_pending_source(source_id)

    def _reconcile_pending_source(self, source_id: str) -> str:
        """Settle one journaled publication by the publication id the DB committed. Returns the outcome.

        "unknown" keeps the journal and both snapshots: the DB has not answered, so neither outcome is known.
        """
        entry = self.store.list_pending().get(source_id)
        if entry is None:
            return "none"
        candidate, publication_id = entry
        try:
            revisions = self._folders.store.source_revisions([f"git:{source_id}"])
        except Exception:
            return "unknown"
        if not isinstance(revisions, dict):
            return "unknown"
        settled = next((record for record in self.store.list_records() if record.id == source_id), None)
        if revisions.get(f"git:{source_id}") == publication_id and settled is not None and self.store.has_snapshot(source_id, candidate.commit_sha):
            # The DB committed this publication before the failure or cancel reached Python: promote it.
            self._settle(candidate)
            return "promoted"
        # The DB never committed this publication id, so sources.json keeps the settled record.
        self.store.clear_pending(source_id)
        self._discard_snapshot(source_id, candidate.commit_sha)
        return "discarded"

    async def _verify_pending(self, source_id: str) -> None:
        """Settle an unresolved publication before another one starts, and refuse while its DB outcome is unknown."""
        if source_id not in await asyncio.to_thread(self.store.list_pending):
            return
        try:
            outcome = await asyncio.to_thread(self._reconcile_pending_source, source_id)
        except (OSError, ValueError) as exc:
            raise GitTransportError(_UNVERIFIED_DETAIL) from exc
        if outcome == "unknown":
            raise GitTransportError(_UNVERIFIED_DETAIL)

    @property
    def scanning(self) -> bool:
        return bool(self._jobs)

    def revision(self, source_id: str) -> int:
        return self._revisions.get(source_id, 0)

    def _advance_revision(self, source_id: str) -> None:
        self._revisions[source_id] = self.revision(source_id) + 1

    def _lock(self, key: str) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    def _check_open(self) -> None:
        if self._closing:
            raise ValueError(_CLOSING_DETAIL)

    def _records(self) -> list[GitSourceRecord]:
        try:
            return self.store.list_records()
        except (ValueError, OSError):
            return []

    def _row(self, record: GitSourceRecord) -> dict[str, Any]:
        status: dict[str, Any] = dict(self._statuses.get(record.id) or {"state": "idle", "processed": 0, "skipped": 0})
        row: dict[str, Any] = {
            "id": record.id,
            "source_kind": "git",
            "label": record.label,
            "url": record.url,
            "branch": record.branch,
            "commit_sha": record.commit_sha,
            "requires_token": record.requires_token,
            "search_mode": record.search_mode,
            "include_code": record.include_code,
            "file_patterns": list(record.file_patterns),
            "exclude_patterns": list(record.exclude_patterns),
            **status,
        }
        if row["state"] == "idle" and not self.store.has_snapshot(record.id, record.commit_sha):
            row.update(state="error", error=_MISSING_SNAPSHOT_DETAIL)
        return row

    @staticmethod
    def _semantic(record: GitSourceRecord, item: Mapping[str, Any], pack: str) -> bool:
        chunks = item.get("chunk_count")
        return (
            record.search_mode == "hybrid"
            and bool(pack)
            and item.get("fingerprint") == pack
            and (chunks == 0 or (chunks is not None and item.get("embedded_count") == chunks))
        )

    async def list_sources(self) -> dict[str, Any]:
        records = await asyncio.to_thread(self._records)
        keys = [f"git:{record.id}" for record in records]
        stats = await asyncio.to_thread(self._folders.cached_stats, keys)
        pack = ""
        if any(key in stats and record.search_mode == "hybrid" for key, record in zip(keys, records, strict=True)):
            pack = await self._folders._pack_identity()
        sources: list[dict[str, Any]] = []
        for key, record in zip(keys, records, strict=True):
            row = self._row(record)
            item = stats.get(key)
            if item is not None:
                row.update({name: item[name] for name in _STAT_FIELDS if name in item})
                if "semantic_available" not in row:
                    row["semantic_available"] = self._semantic(record, item, pack)
            sources.append(row)
        _, available = await asyncio.to_thread(resolve_git_executable)
        return {"git_available": available, "sources": sources}

    async def list_for_tools(self) -> list[dict[str, Any]]:
        records = await asyncio.to_thread(self._records)
        return [{"id": record.id, "label": record.label, "branch": record.branch} for record in records]

    async def _verify_file(self, store_key: str, path: str) -> str | None:
        source_id = store_key.removeprefix("git:")
        revision = self.revision(source_id)
        try:
            text = await asyncio.to_thread(self.store.read_snapshot_text, source_id, path)
        except (KeyError, OSError, ValueError):
            return None
        return text if revision == self.revision(source_id) else None

    async def search(self, query: str, source_id: str | None = None, limit: int = 10, *, local: bool = False) -> list[dict[str, Any]]:
        # Remote Git code visibility is one rule for standalone search and chat reads: the source's include_code.
        del local
        if not query.strip() or limit <= 0 or self._closing:
            return []
        records = [record for record in await asyncio.to_thread(self._records) if source_id is None or record.id == source_id]
        if not records:
            return []
        revisions = {record.id: self.revision(record.id) for record in records}
        store_keys = [f"git:{record.id}" for record in records]
        hybrid_keys = [f"git:{record.id}" for record in records if record.search_mode == "hybrid"]
        code_keys = [f"git:{record.id}" for record in records if record.include_code]
        candidates = await self._folders.search_store_keys(
            query,
            store_keys,
            hybrid_keys=hybrid_keys,
            code_keys=code_keys,
            verify_file=self._verify_file,
            limit=limit,
        )
        active = {record.id for record in await asyncio.to_thread(self._records)}
        results: list[dict[str, Any]] = []
        for row in candidates:
            hit_id = str(row["grant_id"]).removeprefix("git:")
            if hit_id not in active or hit_id not in revisions or self.revision(hit_id) != revisions[hit_id]:
                continue
            results.append(
                {
                    **{key: row[key] for key in ("path", "ordinal", "content", "start_line", "end_line") if key in row},
                    "grant_id": hit_id,
                    "source_id": f"git:{hit_id}",
                    "source_kind": "git",
                    "score": float(row["score"]),
                }
            )
        return results[:limit]

    async def preview(self, source_id: str, path: str) -> str:
        revision = self.revision(source_id)
        try:
            text = await asyncio.to_thread(self.store.read_snapshot_text, source_id, path)
        except ValueError:
            raise KeyError(path) from None
        if revision != self.revision(source_id):
            raise KeyError(path)
        return text

    async def remote_branches(self, url: str, token: str | None) -> dict[str, Any]:
        _, available = await asyncio.to_thread(resolve_git_executable)
        if not available:
            raise ValueError(_UNAVAILABLE_DETAIL)
        url = validate_git_url(url, allow_local_fixture=self._allow_local_fixture)
        try:
            branches, default = await list_remote_branches(
                url,
                token,
                allow_local_fixture=self._allow_local_fixture,
                processes=self._processes,
                scrub_paths=(self._profile_root,),
            )
        except GitAuthError:
            return {"branches": [], "default_branch": None, "visibility": "error", "message": _AUTH_DETAIL}
        except GitTransportError as exc:
            return {"branches": [], "default_branch": None, "visibility": "error", "message": str(exc)}
        return {"branches": branches, "default_branch": default, "visibility": "private" if token else "public"}

    async def _fetch(self, bare: Path, url: str, branch: str | None, token: str | None) -> tuple[str, str]:
        try:
            return await fetch_bare_commit(
                bare,
                url,
                branch,
                token,
                allow_local_fixture=self._allow_local_fixture,
                processes=self._processes,
                scrub_paths=(self._profile_root,),
            )
        except GitAuthError:
            raise GitAuthError(_AUTH_DETAIL) from None

    def _prune_drafts(self) -> None:
        now = time.monotonic()
        for draft_id, draft in list(self._drafts.items()):
            if draft_id not in self._pinned_drafts and now - draft.created_at >= _DRAFT_TTL_SECONDS:
                self._discard_draft(draft_id)

    async def _pin_draft(self, draft_id: str) -> None:
        """Reserve one of the bounded draft slots and pin the draft until its operation unpins it."""
        async with self._draft_table_lock:
            self._prune_drafts()
            while len(self._drafts.keys() | self._pinned_drafts.keys() | {draft_id}) > _MAX_DRAFTS:
                victim = next((key for key in self._drafts if key not in self._pinned_drafts and key != draft_id), None)
                if victim is None:
                    raise ValueError(_BUSY_DETAIL)
                self._discard_draft(victim)
            self._pinned_drafts[draft_id] = self._pinned_drafts.get(draft_id, 0) + 1

    def _unpin_draft(self, draft_id: str) -> None:
        # Synchronous with no await, so the event loop cannot interleave a concurrent pin.
        count = self._pinned_drafts.get(draft_id, 0) - 1
        if count > 0:
            self._pinned_drafts[draft_id] = count
        else:
            self._pinned_drafts.pop(draft_id, None)

    def _discard_draft(self, draft_id: str) -> None:
        self._drafts.pop(draft_id, None)
        with contextlib.suppress(OSError, ValueError):
            self.store.remove_draft_dir(draft_id)

    async def discard_draft(self, draft_id: str) -> None:
        # Waits for any analysis or start that holds this draft, so discard never races a fetch.
        async with self._lock(f"draft:{draft_id}"), self._draft_table_lock:
            self._discard_draft(draft_id)

    async def _fetch_draft(self, draft_id: str, url: str, branch: str | None, token: str | None) -> _GitDraft:
        # The caller holds the draft's pin, so no other draft can evict this slot while it fetches.
        async with self._draft_table_lock:
            self._discard_draft(draft_id)
        try:
            fetched_branch, commit_sha = await self._fetch(self.store.draft_dir(draft_id), url, branch, token)
        except BaseException:
            self._discard_draft(draft_id)
            raise
        draft = _GitDraft(url, fetched_branch, commit_sha, bool(token), time.monotonic())
        async with self._draft_table_lock:
            self._drafts[draft_id] = draft
        return draft

    async def analyze_draft(
        self,
        *,
        draft_id: str | None,
        url: str,
        branch: str | None,
        token: str | None,
        search_mode: _SearchMode,
        include_code: bool,
        file_patterns: Sequence[str],
        exclude_patterns: Sequence[str],
    ) -> dict[str, Any]:
        self._check_open()
        options = _options(search_mode, include_code, file_patterns, exclude_patterns)
        url = validate_git_url(url, allow_local_fixture=self._allow_local_fixture)
        branch = validate_git_branch(branch) if branch else None
        draft_id = draft_id or secrets.token_urlsafe(24)
        self.store.draft_dir(draft_id)
        async with self._lock(f"draft:{draft_id}"):
            await self._pin_draft(draft_id)
            try:
                draft = self._drafts.get(draft_id)
                if draft is None or draft.url != url or (branch is not None and branch != draft.branch):
                    draft = await self._fetch_draft(draft_id, url, branch, token)
                started = time.perf_counter()
                entries, dirs, skipped, scanned = await inspect_commit_tree(
                    self.store.draft_dir(draft_id),
                    draft.commit_sha,
                    processes=self._processes,
                )
                selected = _eligible(entries, options)
                review_token = secrets.token_urlsafe(24)
                analysis = _analysis(
                    label=derive_repo_label(url),
                    selected=selected,
                    dirs=dirs,
                    skipped=skipped,
                    scanned=scanned,
                    options=options,
                    elapsed=time.perf_counter() - started,
                    review_token=review_token,
                    branch=draft.branch,
                    commit_sha=draft.commit_sha,
                )
                draft.review_token = review_token
                draft.reviewed_options = options
                draft.over_limit = bool(analysis["over_limit"])
                return {"draft_id": draft_id, **analysis}
            finally:
                self._unpin_draft(draft_id)

    async def analyze_source(
        self,
        source_id: str,
        *,
        search_mode: _SearchMode,
        include_code: bool,
        file_patterns: Sequence[str],
        exclude_patterns: Sequence[str],
    ) -> dict[str, Any]:
        options = _options(search_mode, include_code, file_patterns, exclude_patterns)
        record = await asyncio.to_thread(self.store.get_record, source_id)
        if record.commit_sha is None or not self.store.has_snapshot(source_id, record.commit_sha):
            raise ValueError(_MISSING_SNAPSHOT_DETAIL)
        started = time.perf_counter()
        manifest = await asyncio.to_thread(self.store.load_tree_manifest, source_id, record.commit_sha)
        legacy = manifest is None
        if manifest is None:
            files = await asyncio.to_thread(self.store.list_snapshot_files, source_id)
            skipped, scanned = 0, len(files)
        else:
            files, skipped, scanned = manifest
        entries: list[_Entry] = [(path, "", size) for path, size in files]
        dirs = {directory for path, _ in files for directory in _ancestors(path)}
        selected = _eligible(entries, options)
        analysis = _analysis(
            label=record.label,
            selected=selected,
            dirs=dirs,
            skipped=skipped,
            scanned=scanned,
            options=options,
            elapsed=time.perf_counter() - started,
            branch=record.branch,
            commit_sha=record.commit_sha,
        )
        if legacy:
            analysis["warnings"] = [*analysis.get("warnings", []), _LEGACY_WARNING]
        return analysis

    def _remember_start(self, draft_id: str, review_token: str, source_id: str) -> None:
        self._started[draft_id] = (review_token, source_id)
        self._started.move_to_end(draft_id)
        while len(self._started) > _MAX_TOMBSTONES:
            self._started.popitem(last=False)

    async def start_draft(
        self,
        draft_id: str,
        review_token: str,
        *,
        search_mode: _SearchMode,
        include_code: bool,
        file_patterns: Sequence[str],
        exclude_patterns: Sequence[str],
    ) -> str:
        self._check_open()
        options = _options(search_mode, include_code, file_patterns, exclude_patterns)
        async with self._lock(f"draft:{draft_id}"):
            started = self._started.get(draft_id)
            if started is not None:
                if not _same_token(started[0], review_token):
                    raise StaleReviewError(_STALE_DETAIL)
                return started[1]
            async with self._draft_table_lock:
                self._prune_drafts()
                draft = self._drafts.get(draft_id)
                if draft is None:
                    raise DraftNotFoundError(draft_id)
                # Pin under the table lock so no burst of new drafts can evict this one while it is materialized.
                self._pinned_drafts[draft_id] = self._pinned_drafts.get(draft_id, 0) + 1
            try:
                if draft.review_token is None or not _same_token(draft.review_token, review_token) or draft.reviewed_options != options:
                    raise StaleReviewError(_STALE_DETAIL)
                if draft.over_limit:
                    raise OverLimitError(_OVER_LIMIT_DETAIL)
                bare = self.store.draft_dir(draft_id)
                entries, _, skipped, scanned = await inspect_commit_tree(bare, draft.commit_sha, processes=self._processes)
                selected = _eligible(entries, options)
                if _estimated_chunks(selected) > DESKTOP_MAX_CHUNKS:
                    raise OverLimitError(_OVER_LIMIT_DETAIL)
                source_id = secrets.token_urlsafe(18)
                publication_id = secrets.token_urlsafe(18)
                record = GitSourceRecord(
                    id=source_id,
                    label=derive_repo_label(draft.url),
                    url=draft.url,
                    branch=draft.branch,
                    commit_sha=draft.commit_sha,
                    search_mode=options[0],
                    include_code=options[1],
                    file_patterns=options[2],
                    exclude_patterns=options[3],
                    requires_token=draft.requires_token,
                )
                try:
                    await self._materialize(bare, source_id, draft.commit_sha, selected)
                    # A missing manifest only costs a warning on later widening analysis, so it never blocks the source.
                    with contextlib.suppress(OSError, ValueError):
                        self.store.save_tree_manifest(
                            source_id,
                            draft.commit_sha,
                            [(path, size) for path, _, size in entries],
                            skipped=skipped,
                            scanned=scanned,
                        )
                    self.store.save_pending(record, publication_id)
                    self.store.save_record(record)
                except BaseException:
                    with contextlib.suppress(OSError, ValueError):
                        self.store.clear_pending(source_id)
                    with contextlib.suppress(OSError, ValueError):
                        self.store.remove_source_snapshots(source_id)
                    raise
                self._remember_start(draft_id, review_token, source_id)
                self._discard_draft(draft_id)
                self._launch(record, _files(selected), publication_id)
                return source_id
            finally:
                self._unpin_draft(draft_id)

    async def _materialize(self, bare: Path, source_id: str, commit_sha: str, selected: Sequence[_Entry]) -> None:
        target = self.store.snapshot_dir(source_id, commit_sha)
        # materialize_blobs creates files exclusively, so paths already on disk are never rewritten.
        blobs = {path: sha for path, sha, _ in selected if not os.path.lexists(target / path)}
        await materialize_blobs(bare, target, blobs, processes=self._processes)

    async def refresh(
        self,
        source_id: str,
        *,
        token: str | None,
        branch: str | None,
        search_mode: _SearchMode | None,
        include_code: bool | None,
        file_patterns: Sequence[str] | None,
        exclude_patterns: Sequence[str] | None,
    ) -> str:
        self._check_open()
        overrides = (search_mode, include_code, file_patterns, exclude_patterns)
        async with self._lock(source_id):
            record = await asyncio.to_thread(self.store.get_record, source_id)
            if record.requires_token and not token:
                raise GitAuthError(_TOKEN_REQUIRED_DETAIL)
            if source_id not in self._jobs:
                # A running job settles its own journal; only an idle source can carry one from an earlier run.
                await self._verify_pending(source_id)
            target_branch = validate_git_branch(branch) if branch else (record.branch or None)
            bare = self.store.draft_dir(f"refresh-{secrets.token_urlsafe(12)}")
            commit_sha: str | None = None
            settled = record
            materialized = False
            try:
                try:
                    fetched_branch, commit_sha = await self._fetch(bare, record.url, target_branch, token)
                    entries, _, skipped, scanned = await inspect_commit_tree(bare, commit_sha, processes=self._processes)
                    # Refuse over-limit before touching the running job, so a rejected refresh changes nothing.
                    _selected_within_limit(entries, _refresh_options(record, *overrides))
                except (GitTransportError, OverLimitError):
                    # A running job may have just published a branch or filter change that made the pre-fetch record stale.
                    await self.wait(source_id)
                    await self._verify_pending(source_id)
                    latest = await asyncio.to_thread(self.store.get_record, source_id)
                    if latest == record:
                        raise
                    record = latest
                    target_branch = validate_git_branch(branch) if branch else (record.branch or None)
                    await asyncio.to_thread(shutil.rmtree, bare, ignore_errors=True)
                    fetched_branch, commit_sha = await self._fetch(bare, record.url, target_branch, token)
                    entries, _, skipped, scanned = await inspect_commit_tree(bare, commit_sha, processes=self._processes)
                    _selected_within_limit(entries, _refresh_options(record, *overrides))
                await self.cancel(source_id)
                await self._verify_pending(source_id)
                # The job just settled may have moved the source, so build against what it committed.
                settled = await asyncio.to_thread(self.store.get_record, source_id)
                if not branch and (settled.branch or None) != target_branch:
                    # An implicit refresh follows a branch change the settled job just published instead of reverting it.
                    await asyncio.to_thread(shutil.rmtree, bare, ignore_errors=True)
                    fetched_branch, commit_sha = await self._fetch(bare, settled.url, settled.branch or None, token)
                    entries, _, skipped, scanned = await inspect_commit_tree(bare, commit_sha, processes=self._processes)
                options = _refresh_options(settled, *overrides)
                selected = _selected_within_limit(entries, options)
                candidate = replace(
                    settled,
                    branch=fetched_branch or settled.branch,
                    commit_sha=commit_sha,
                    search_mode=options[0],
                    include_code=options[1],
                    file_patterns=options[2],
                    exclude_patterns=options[3],
                )
                materialized = True
                await self._materialize(bare, source_id, commit_sha, selected)
                with contextlib.suppress(OSError, ValueError):
                    self.store.save_tree_manifest(
                        source_id,
                        commit_sha,
                        [(path, size) for path, _, size in entries],
                        skipped=skipped,
                        scanned=scanned,
                    )
                # Journal the candidate under a fresh publication id; sources.json keeps the settled record until the DB commits.
                publication_id = secrets.token_urlsafe(18)
                self.store.save_pending(candidate, publication_id)
            except BaseException:
                if materialized and commit_sha is not None:
                    self._discard_snapshot(source_id, commit_sha)
                raise
            finally:
                await asyncio.to_thread(shutil.rmtree, bare, ignore_errors=True)
            self._launch(candidate, _files(selected), publication_id)
            return source_id

    def _discard_snapshot(self, source_id: str, commit_sha: str | None) -> None:
        """Delete one unpublished snapshot; never the snapshot the live metadata or an unresolved journal still references."""
        if commit_sha is None:
            return
        try:
            current = self.store.get_record(source_id)
        except KeyError:
            pass
        except (OSError, ValueError):
            return
        else:
            if current.commit_sha == commit_sha:
                return
        try:
            journal = self.store.list_pending().get(source_id)
        except (OSError, ValueError):
            return
        if journal is not None and journal[0].commit_sha == commit_sha:
            return
        target = self.store.snapshot_dir(source_id, commit_sha)
        with contextlib.suppress(OSError):
            if target.is_symlink() or target.is_file():
                target.unlink()
            elif target.is_dir():
                shutil.rmtree(target)

    def _launch(self, record: GitSourceRecord, files: Mapping[str, str], publication_id: str) -> None:
        self._cancelled.discard(record.id)
        status: dict[str, Any] = {"state": "scanning", "processed": 0, "skipped": 0, "total": len(files)}
        self._statuses[record.id] = status
        self._jobs[record.id] = asyncio.create_task(self._index(record, files, status, publication_id))

    async def _resolve_publication(self, source_id: str, status: dict[str, Any], *, state: str, error: bool = False) -> None:
        """Settle an interrupted publication by what the DB committed. Unknown outcomes keep every journal and snapshot."""
        try:
            outcome = await asyncio.to_thread(self._reconcile_pending_source, source_id)
        except (OSError, ValueError):
            outcome = "unknown"
        if outcome == "promoted":
            status.update(state="ready")
        elif outcome == "unknown":
            status.update(state="error", error=_INDEX_DETAIL)
        else:
            status.update(state=state)
            if error:
                status["error"] = _INDEX_DETAIL

    def _settle(self, record: GitSourceRecord) -> None:
        """Promote a committed candidate: metadata first, then retire the journal and older snapshots."""
        self._advance_revision(record.id)
        try:
            self.store.save_record(record)
            self.store.clear_pending(record.id)
        finally:
            # The DB has committed this publication, so cached stats for the source are stale even if a write here fails.
            self._folders._invalidate_stats(f"git:{record.id}")
        self._advance_revision(record.id)
        with contextlib.suppress(OSError, ValueError):
            self.store.prune_old_snapshots(record.id, record.commit_sha)

    async def _index(
        self,
        record: GitSourceRecord,
        files: Mapping[str, str],
        status: dict[str, Any],
        publication_id: str,
    ) -> None:
        source_id = record.id

        def read(rel_path: str) -> Any:
            return asyncio.to_thread(self.store.read_snapshot_text, source_id, rel_path, record=record)

        def progress(processed: int, total: int) -> None:
            status.update(processed=processed, total=total)

        try:
            result = await self._folders.index_external_source(
                f"git:{source_id}",
                mode=record.search_mode,
                files=files,
                read_file=read,
                is_cancelled=lambda: self._closing or source_id in self._cancelled,
                on_progress=progress,
                source_revision=publication_id,
            )
        except asyncio.CancelledError:
            await self._resolve_publication(source_id, status, state="cancelled")
            raise
        except Exception:
            # The DB may have committed before the failure, so the journal decides, not the exception.
            await self._resolve_publication(source_id, status, state="error", error=True)
        else:
            if result.get("cancelled"):
                await self._resolve_publication(source_id, status, state="cancelled")
            else:
                try:
                    self._settle(record)
                except (OSError, ValueError):
                    # The DB has committed, so the journal stays and the next start promotes the candidate.
                    status.update(state="error", error=_INDEX_DETAIL)
                else:
                    status.update(
                        state="ready",
                        processed=result.get("processed", 0),
                        skipped=result.get("skipped", 0),
                        semantic_available=bool(result.get("semantic_available")),
                    )
        finally:
            if self._jobs.get(source_id) is asyncio.current_task():
                self._jobs.pop(source_id, None)

    async def cancel(self, source_id: str) -> None:
        job = self._jobs.get(source_id)
        if job is None:
            return
        self._cancelled.add(source_id)
        await asyncio.wait({job})

    async def wait(self, source_id: str) -> None:
        job = self._jobs.get(source_id)
        if job is not None:
            await asyncio.wait({job})

    async def remove(self, source_id: str) -> None:
        async with self._lock(source_id):
            await asyncio.to_thread(self.store.get_record, source_id)
            self._advance_revision(source_id)
            await self.cancel(source_id)
            self.store.delete_record(source_id)
            self.store.remove_source_snapshots(source_id)
            await asyncio.to_thread(self._folders.remove_store_key, f"git:{source_id}")
            self._statuses.pop(source_id, None)
            self._cancelled.discard(source_id)
            self._advance_revision(source_id)

    async def close(self) -> None:
        self._closing = True
        self._cancelled.update(self._jobs)
        kill_tracked_processes(self._processes)
        await asyncio.gather(*tuple(self._jobs.values()), return_exceptions=True)
        self._drafts.clear()
        with contextlib.suppress(OSError, ValueError):
            self.store.clear_all_draft_dirs()


# ---------------------------------------------------------------- HTTP boundary


class _Closed(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GitBranchRequest(_Closed):
    url: str = Field(min_length=1, max_length=2048)
    git_token: SecretStr | None = None


class GitSourceOptions(_Closed):
    search_mode: Literal["hybrid", "text"] = "hybrid"
    include_code: bool = True
    file_patterns: list[str] = []
    exclude_patterns: list[str] = []


class GitDraftAnalyzeRequest(GitSourceOptions):
    draft_id: str | None = Field(default=None, max_length=128)
    url: str = Field(min_length=1, max_length=2048)
    branch: str | None = Field(default=None, max_length=255)
    git_token: SecretStr | None = None


class GitDraftStartRequest(GitSourceOptions):
    review_token: str = Field(min_length=1, max_length=256)


class GitRefreshRequest(_Closed):
    git_token: SecretStr | None = None
    branch: str | None = Field(default=None, max_length=255)
    search_mode: Literal["hybrid", "text"] | None = None
    include_code: StrictBool | None = None
    file_patterns: list[str] | None = None
    exclude_patterns: list[str] | None = None


git_router = APIRouter(prefix="/desktop/git")
git_draft_router = APIRouter(prefix="/desktop/indexer/git-drafts")


def _git(request: Request) -> DesktopGitSources:
    return request.app.state.git_sources


def _secret(value: SecretStr | None) -> str | None:
    if value is None:
        return None
    return value.get_secret_value() or None


@git_router.get("")
async def list_git_sources(request: Request) -> dict[str, Any]:
    return await _git(request).list_sources()


@git_router.post("/branches")
async def list_git_branches(request: Request, body: GitBranchRequest) -> dict[str, Any]:
    try:
        return await _git(request).remote_branches(body.url, _secret(body.git_token))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@git_router.post("/{source_id}/analyze")
async def analyze_git_source(request: Request, source_id: str, body: GitSourceOptions | None = None) -> dict[str, Any]:
    options = body or GitSourceOptions()
    try:
        return await _git(request).analyze_source(
            source_id,
            search_mode=options.search_mode,
            include_code=options.include_code,
            file_patterns=options.file_patterns,
            exclude_patterns=options.exclude_patterns,
        )
    except KeyError:
        raise HTTPException(404, "Source not found") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@git_router.post("/{source_id}/refresh")
async def refresh_git_source(request: Request, source_id: str, body: GitRefreshRequest | None = None) -> dict[str, str]:
    options = body or GitRefreshRequest()
    try:
        return {
            "id": await _git(request).refresh(
                source_id,
                token=_secret(options.git_token),
                branch=options.branch,
                search_mode=options.search_mode,
                include_code=options.include_code,
                file_patterns=options.file_patterns,
                exclude_patterns=options.exclude_patterns,
            )
        }
    except KeyError:
        raise HTTPException(404, "Source not found") from None
    except GitAuthError as exc:
        raise HTTPException(401, str(exc)) from None
    except (ValueError, GitTransportError) as exc:
        raise HTTPException(422, str(exc)) from None


@git_router.post("/{source_id}/cancel")
async def cancel_git_source(request: Request, source_id: str) -> dict[str, bool]:
    await _git(request).cancel(source_id)
    return {"ok": True}


@git_router.delete("/{source_id}")
async def remove_git_source(request: Request, source_id: str) -> dict[str, bool]:
    git = _git(request)
    try:
        await git.remove(source_id)
    except KeyError:
        raise HTTPException(404, "Source not found") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    if tools := getattr(request.app.state, "desktop_tools", None):
        tools.remove_choice(f"git:{source_id}")
    return {"ok": True}


@git_draft_router.post("/analyze")
async def analyze_git_draft(request: Request, body: GitDraftAnalyzeRequest) -> dict[str, Any]:
    try:
        return await _git(request).analyze_draft(
            draft_id=body.draft_id,
            url=body.url,
            branch=body.branch,
            token=_secret(body.git_token),
            search_mode=body.search_mode,
            include_code=body.include_code,
            file_patterns=body.file_patterns,
            exclude_patterns=body.exclude_patterns,
        )
    except GitAuthError as exc:
        raise HTTPException(401, str(exc)) from None
    except (ValueError, GitTransportError) as exc:
        raise HTTPException(422, str(exc)) from None


@git_draft_router.post("/{draft_id}/start")
async def start_git_draft(request: Request, draft_id: str, body: GitDraftStartRequest) -> dict[str, str]:
    try:
        return {
            "id": await _git(request).start_draft(
                draft_id,
                body.review_token,
                search_mode=body.search_mode,
                include_code=body.include_code,
                file_patterns=body.file_patterns,
                exclude_patterns=body.exclude_patterns,
            )
        }
    except DraftNotFoundError:
        raise HTTPException(404, "Draft not found") from None
    except StaleReviewError as exc:
        raise HTTPException(409, str(exc)) from None
    except (ValueError, GitTransportError) as exc:
        raise HTTPException(422, str(exc)) from None


@git_draft_router.delete("/{draft_id}")
async def discard_git_draft(request: Request, draft_id: str) -> dict[str, bool]:
    await _git(request).discard_draft(draft_id)
    return {"ok": True}
