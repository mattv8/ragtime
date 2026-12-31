"""Private metadata, publication journal, tree manifests, and immutable snapshot storage for desktop Git sources."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import stat
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from ragtime.desktop_documents import DESKTOP_SUFFIXES, document_text
from ragtime.desktop_indexer_utils import matches_source_filters, normalize_glob_patterns
from ragtime.search.extraction import CODE_EXTENSIONS, is_excluded_content, is_excluded_path

_CODE_SUFFIXES = CODE_EXTENSIONS - DESKTOP_SUFFIXES
_MAX_BYTES = 2 * 1024 * 1024
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
_SHA = re.compile(r"[0-9a-f]{40,64}\Z")


@dataclass(frozen=True)
class GitSourceRecord:
    id: str
    label: str
    url: str
    branch: str
    commit_sha: str | None
    search_mode: Literal["hybrid", "text"] = "hybrid"
    include_code: bool = True
    file_patterns: tuple[str, ...] = ()
    exclude_patterns: tuple[str, ...] = ()
    requires_token: bool = False


def _identifier(value: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("Invalid identifier")
    return value


def _sha(value: str) -> str:
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise ValueError("Invalid commit SHA")
    return value


def _validate_record(record: GitSourceRecord) -> GitSourceRecord:
    _identifier(record.id)
    if record.commit_sha is not None:
        _sha(record.commit_sha)
    if not all(isinstance(value, str) for value in (record.label, record.url, record.branch)):
        raise ValueError("Invalid source metadata")
    url = urlsplit(record.url)
    if url.username is not None or url.password is not None or url.query or url.fragment:
        raise ValueError("Credentials or parameters are not allowed in source URLs")
    if record.search_mode not in ("hybrid", "text") or type(record.include_code) is not bool or type(record.requires_token) is not bool:
        raise ValueError("Invalid source options")
    if not isinstance(record.file_patterns, tuple) or not isinstance(record.exclude_patterns, tuple):
        raise ValueError("Invalid source patterns")
    normalize_glob_patterns(record.file_patterns)
    normalize_glob_patterns(record.exclude_patterns)
    return record


def _decode_record(entry: object) -> GitSourceRecord:
    if not isinstance(entry, dict):
        raise ValueError("Invalid record")
    for key in ("file_patterns", "exclude_patterns"):
        value = entry.get(key, [])
        if not isinstance(value, list):
            raise ValueError("Invalid patterns")
        entry[key] = tuple(value)
    return _validate_record(GitSourceRecord(**entry))


def _parts(path: str) -> list[str]:
    parts = path.split("/")
    if len(parts) > 32 or any(not p or p.startswith(".") or any(c in p for c in (":", "\\", "\0")) for p in parts):
        raise ValueError("Invalid relative path")
    return parts


def _remove(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        path.unlink(missing_ok=True)
    else:
        shutil.rmtree(path)


def _prune_children(root: Path, keep: set[str]) -> None:
    if root.is_symlink():
        _remove(root)
    elif root.is_dir():
        for child in root.iterdir():
            if child.name not in keep:
                _remove(child)


def _write_private(directory: Path, target: Path, data: bytes) -> None:
    """Atomically replace target with data, readable only by this user, and fsync the directory."""
    directory.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=directory, prefix=".write-", suffix=".tmp")
    try:
        if os.name == "posix":
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, target)
        if os.name == "posix":
            directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(name)


def _read_bounded(root: Path, parts: list[str]) -> bytes:
    parts = [root.parent.name, root.name, *parts]
    root = root.parent.parent
    if os.name == "posix":
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(root, directory_flags)
        try:
            for part in parts[:-1]:
                child = os.open(part, directory_flags, dir_fd=fd)
                os.close(fd)
                fd = child
            file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
            with os.fdopen(file_fd, "rb") as handle:
                if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                    raise ValueError("Not a regular file")
                data = handle.read(_MAX_BYTES + 1)
        finally:
            os.close(fd)
    else:
        path = root
        for part in [*parts]:
            if path.is_symlink():
                raise ValueError("Symlink is not allowed")
            path = path / part
        if path.is_symlink() or not path.is_file():
            raise ValueError("Not a regular file")
        with path.open("rb") as handle:
            data = handle.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError("File exceeds size limit")
    return data


class DesktopGitStore:
    def __init__(self, profile_root: Path):
        self.base_dir = profile_root / "data" / "git_sources"
        self.sources_file = self.base_dir / "sources.json"
        self.pending_dir = self.base_dir / "pending"
        self.trees_dir = self.base_dir / "trees"
        self.snapshots_dir = self.base_dir / "snapshots"
        self.drafts_dir = profile_root / "data" / "_tmp" / "git_drafts"
        self._lock = threading.RLock()

    def list_records(self) -> list[GitSourceRecord]:
        with self._lock:
            try:
                entries = json.loads(self.sources_file.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return []
            except (ValueError, UnicodeError) as exc:
                raise ValueError("Git source store is corrupt") from exc
            try:
                if not isinstance(entries, list):
                    raise ValueError("Invalid records")
                records = [_decode_record(entry) for entry in entries]
                if len({record.id for record in records}) != len(records):
                    raise ValueError("Duplicate source")
                return records
            except (TypeError, ValueError) as exc:
                raise ValueError("Git source store is corrupt") from exc

    def get_record(self, source_id: str) -> GitSourceRecord:
        _identifier(source_id)
        for record in self.list_records():
            if record.id == source_id:
                return record
        raise KeyError(source_id)

    def _write_records(self, records: list[GitSourceRecord]) -> None:
        data = json.dumps([asdict(record) for record in records], ensure_ascii=False).encode("utf-8")
        _write_private(self.base_dir, self.sources_file, data)

    def save_record(self, record: GitSourceRecord) -> None:
        _validate_record(record)
        with self._lock:
            records = [item for item in self.list_records() if item.id != record.id]
            self._write_records([*records, record])

    def _pending_file(self, source_id: str) -> Path:
        return self.pending_dir / f"{_identifier(source_id)}.json"

    def save_pending(self, record: GitSourceRecord, publication_id: str) -> None:
        """Journal a candidate publication before indexing. The publication id, not the commit, names this publication."""
        _validate_record(record)
        if record.commit_sha is None:
            raise ValueError("Pending publication needs a commit")
        data = json.dumps({"publication_id": _identifier(publication_id), "record": asdict(record)}, ensure_ascii=False).encode("utf-8")
        with self._lock:
            _write_private(self.pending_dir, self._pending_file(record.id), data)

    def clear_pending(self, source_id: str) -> None:
        path = self._pending_file(source_id)
        with self._lock:
            path.unlink(missing_ok=True)

    def list_pending(self) -> dict[str, tuple[GitSourceRecord, str]]:
        with self._lock:
            if not self.pending_dir.is_dir():
                return {}
            pending: dict[str, tuple[GitSourceRecord, str]] = {}
            for path in sorted(self.pending_dir.glob("*.json")):
                try:
                    entry = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(entry, dict):
                        raise ValueError("Invalid journal entry")
                    publication_id = _identifier(entry["publication_id"])
                    record = _decode_record(entry["record"])
                except (KeyError, OSError, TypeError, ValueError) as exc:
                    raise ValueError("Git source pending journal is corrupt") from exc
                if record.commit_sha is None or path.stem != record.id:
                    raise ValueError("Git source pending journal is corrupt")
                pending[record.id] = (record, publication_id)
            return pending

    def delete_record(self, source_id: str) -> bool:
        _identifier(source_id)
        with self._lock:
            self.clear_pending(source_id)
            records = self.list_records()
            remaining = [item for item in records if item.id != source_id]
            if len(remaining) == len(records):
                return False
            self._write_records(remaining)
            return True

    def draft_dir(self, draft_id: str) -> Path:
        return self.drafts_dir / _identifier(draft_id)

    def remove_draft_dir(self, draft_id: str) -> None:
        with self._lock:
            _remove(self.draft_dir(draft_id))

    def clear_all_draft_dirs(self) -> None:
        with self._lock:
            _remove(self.drafts_dir)

    def snapshot_dir(self, source_id: str, commit_sha: str) -> Path:
        return self.snapshots_dir / _identifier(source_id) / _sha(commit_sha)

    def has_snapshot(self, source_id: str, commit_sha: str | None) -> bool:
        _identifier(source_id)
        if commit_sha is None:
            return False
        path = self.snapshot_dir(source_id, commit_sha)
        return not self.snapshots_dir.is_symlink() and not path.parent.is_symlink() and not path.is_symlink() and path.is_dir()

    def _manifest_file(self, source_id: str, commit_sha: str) -> Path:
        return self.trees_dir / _identifier(source_id) / f"{_sha(commit_sha)}.json"

    def save_tree_manifest(
        self,
        source_id: str,
        commit_sha: str,
        entries: Sequence[tuple[str, int]],
        *,
        skipped: int,
        scanned: int,
    ) -> None:
        """Persist the full commit tree (path and size) so offline analysis can estimate any filter."""
        payload = {"entries": [[path, int(size)] for path, size in entries], "skipped": int(skipped), "scanned": int(scanned)}
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        target = self._manifest_file(source_id, commit_sha)
        with self._lock:
            _write_private(target.parent, target, data)

    def load_tree_manifest(self, source_id: str, commit_sha: str) -> tuple[list[tuple[str, int]], int, int] | None:
        """Return the saved tree manifest, or None when it is absent or unreadable."""
        target = self._manifest_file(source_id, commit_sha)
        with self._lock:
            if target.is_symlink() or not target.is_file():
                return None
            try:
                payload = json.loads(target.read_text(encoding="utf-8"))
                raw = payload["entries"]
                skipped, scanned = payload["skipped"], payload["scanned"]
                if not isinstance(raw, list) or type(skipped) is not int or type(scanned) is not int:
                    raise ValueError("Invalid manifest")
                if not all(isinstance(item, list) and len(item) == 2 and isinstance(item[0], str) and type(item[1]) is int for item in raw):
                    raise ValueError("Invalid manifest")
            except (KeyError, TypeError, ValueError, OSError):
                return None
            return [(item[0], item[1]) for item in raw], skipped, scanned

    def _prune_source(self, source_id: str, keep_shas: set[str]) -> None:
        """Keep only the listed commits' snapshots and tree manifests for one source."""
        _identifier(source_id)
        for sha in keep_shas:
            _sha(sha)
        with self._lock:
            _prune_children(self.snapshots_dir / source_id, keep_shas)
            _prune_children(self.trees_dir / source_id, {f"{sha}.json" for sha in keep_shas})

    def prune_old_snapshots(self, source_id: str, keep_sha: str | None) -> None:
        if keep_sha is not None:
            _sha(keep_sha)
        self._prune_source(source_id, {keep_sha} if keep_sha is not None else set())

    def remove_source_snapshots(self, source_id: str) -> None:
        with self._lock:
            _remove(self.snapshots_dir / _identifier(source_id))
            _remove(self.trees_dir / _identifier(source_id))

    def cleanup_orphans(self) -> set[str]:
        with self._lock:
            records = self.list_records()
            pending = self.list_pending()
            active = {record.id for record in records}
            known = active | pending.keys()
            self.clear_all_draft_dirs()
            if self.snapshots_dir.is_symlink():
                raise ValueError("Invalid snapshot directory")
            for root in (self.snapshots_dir, self.trees_dir):
                if root.is_dir():
                    for child in root.iterdir():
                        if child.name not in known:
                            _remove(child)
            # A journaled candidate keeps its snapshot until it is promoted or rolled back.
            keep: dict[str, set[str]] = {source_id: set() for source_id in known}
            for record in records:
                if record.commit_sha is not None:
                    keep[record.id].add(record.commit_sha)
            for source_id, (candidate, _) in pending.items():
                if candidate.commit_sha is not None:
                    keep[source_id].add(candidate.commit_sha)
            for source_id, shas in keep.items():
                self._prune_source(source_id, shas)
            return active

    def list_snapshot_files(self, source_id: str) -> list[tuple[str, int]]:
        record = self.get_record(source_id)
        if not self.has_snapshot(source_id, record.commit_sha):
            return []
        assert record.commit_sha is not None
        root = self.snapshot_dir(source_id, record.commit_sha)
        result: list[tuple[str, int]] = []
        for directory, dirs, files in os.walk(root, followlinks=False):
            base = Path(directory)
            depth = len(base.relative_to(root).parts)
            dirs[:] = [name for name in dirs if not name.startswith(".") and depth < 31 and not (base / name).is_symlink()]
            for name in files:
                path = base / name
                if not name.startswith(".") and not path.is_symlink() and path.is_file():
                    result.append((path.relative_to(root).as_posix(), path.stat().st_size))
        return sorted(result)

    def read_snapshot_text(self, source_id: str, rel_path: str, *, record: GitSourceRecord | None = None) -> str:
        if record is None:
            record = self.get_record(source_id)
        elif record.id != source_id:
            raise ValueError("Record does not match source")
        if record.commit_sha is None:
            raise ValueError("Source has no snapshot")
        parts = _parts(rel_path)
        if is_excluded_path(rel_path) or not matches_source_filters(
            rel_path,
            include_code=record.include_code,
            file_patterns=record.file_patterns,
            exclude_patterns=record.exclude_patterns,
            allowed_doc_suffixes=DESKTOP_SUFFIXES,
            allowed_code_suffixes=_CODE_SUFFIXES,
        ):
            raise ValueError("File is excluded")
        data = _read_bounded(self.snapshot_dir(source_id, record.commit_sha), parts)
        if Path(parts[-1]).suffix.casefold() in _CODE_SUFFIXES:
            text = data.decode("utf-8")
        else:
            text = document_text(parts[-1], data)
        if is_excluded_content(text):
            raise ValueError("Sensitive content is excluded")
        return text
