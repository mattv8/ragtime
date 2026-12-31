"""Shared, metadata-only helpers for Desktop source analysis."""

from __future__ import annotations

import math
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import psutil

from ragtime.search.extraction import is_excluded_path

DESKTOP_CHUNK_CHARS = 1400
DESKTOP_MAX_CHUNKS = 8192
LARGE_FOLDER_FILE_WARN = 1000
LARGE_FOLDER_ENTRY_WARN = 5000
HIGH_CHUNK_WARN = 4096
SLOW_ENTRY_MS_WARN = 5.0

_NETWORK_FILESYSTEMS = {
    "smbfs",
    "nfs",
    "nfs4",
    "cifs",
    "smb3",
    "afpfs",
    "webdav",
    "davfs",
    "fuse.sshfs",
    "fuse.rclone",
    "9p",
    "ceph",
    "glusterfs",
    "afs",
    "lustre",
}
_CLOUD_SEGMENTS = {
    "cloudstorage": "Cloud storage",
    "mobile documents": "iCloud Drive",
    "onedrive": "OneDrive",
    "dropbox": "Dropbox",
    "google drive": "Google Drive",
    "iclouddrive": "iCloud Drive",
}
_SUGGESTED_DIRS = ("node_modules", "target", "dist", "build", ".venv", "venv", "vendor", "coverage", ".next", "out")
_SUGGESTED_EXTENSIONS = (".min.js", ".map", ".log")
_MIB = 1024 * 1024


def normalize_glob_patterns(patterns: Sequence[str] | None) -> tuple[str, ...]:
    if patterns is None:
        return ()
    if len(patterns) > 128:
        raise ValueError("Too many glob patterns")
    normalized: list[str] = []
    for pattern in patterns:
        if not isinstance(pattern, str) or "\0" in pattern or len(pattern) > 256:
            raise ValueError("Invalid glob pattern")
        value = pattern.strip().replace("\\", "/")
        while value.startswith(("./", "/")):
            value = value[2:] if value.startswith("./") else value[1:]
        if value and value not in normalized:
            normalized.append(value)
    return tuple(normalized)


def _matches(path: str, pattern: str) -> bool:
    path, pattern = path.casefold(), pattern.casefold()
    name = path.rsplit("/", 1)[-1]
    clean = pattern.removeprefix("**/").removeprefix("*/")
    return any(fnmatchcase(value, glob) for value in (path, name) for glob in (clean, pattern))


def is_prunable_directory(rel_dir_posix: str, exclude_patterns: Sequence[str]) -> bool:
    if is_excluded_path(rel_dir_posix):
        return True
    return any(_matches_directory_prefix(rel_dir_posix, pattern.rsplit("/", 1)[0]) for pattern in exclude_patterns if pattern.endswith(("/**", "/*")))


def _matches_directory_prefix(path: str, pattern: str) -> bool:
    path, pattern = path.casefold(), pattern.casefold()
    return fnmatchcase(path, pattern) or (pattern.startswith("**/") and fnmatchcase(path, pattern[3:]))


def matches_source_filters(
    rel_path_posix: str,
    *,
    include_code: bool,
    file_patterns: Sequence[str],
    exclude_patterns: Sequence[str],
    allowed_doc_suffixes: AbstractSet[str],
    allowed_code_suffixes: AbstractSet[str],
) -> bool:
    if is_excluded_path(rel_path_posix):
        return False
    suffix = Path(rel_path_posix).suffix.casefold()
    if suffix not in allowed_doc_suffixes and not (include_code and suffix in allowed_code_suffixes):
        return False
    if any(_matches(rel_path_posix, pattern) for pattern in exclude_patterns):
        return False
    return not file_patterns or tuple(file_patterns) in (("**/*",), ("*",)) or any(_matches(rel_path_posix, pattern) for pattern in file_patterns)


def is_dataless_or_offline_stat(st: os.stat_result) -> bool:
    return bool(getattr(st, "st_flags", 0) & 0x40000000 or getattr(st, "st_file_attributes", 0) & (0x1000 | 0x400000))


def detect_location_warnings(root: Path) -> tuple[bool, list[str]]:
    resolved = root.resolve()
    parts = tuple(part.casefold() for part in resolved.parts)
    network = len(parts) >= 5 and parts[1:3] == ("run", "user") and "gvfs" in parts[4:]
    try:
        partitions = psutil.disk_partitions(all=True)
    except (OSError, psutil.Error):
        partitions = []
    best: tuple[int, Any] | None = None
    for partition in partitions:
        mount = Path(partition.mountpoint)
        try:
            resolved.relative_to(mount)
        except ValueError:
            continue
        depth = len(mount.parts)
        if best is None or depth > best[0]:
            best = (depth, partition)
    filesystem = best[1].fstype.casefold() if best else ""
    options = best[1].opts.casefold().split(",") if best else []
    network = network or filesystem in _NETWORK_FILESYSTEMS or "remote" in options
    warnings: list[str] = []
    if network:
        protocol = (
            "SMB network share" if filesystem in {"smbfs", "cifs", "smb3"} else ("NFS network mount" if filesystem in {"nfs", "nfs4"} else "Network location")
        )
        warnings.append(f"{protocol} may be slow or unavailable during indexing.")
    for part in parts:
        provider = _CLOUD_SEGMENTS.get(part)
        warning = f"{provider} files may need to download before indexing."
        if provider and warning not in warnings:
            warnings.append(warning)
    return network, warnings


def suggest_exclusions(
    seen_dirs: AbstractSet[str],
    seen_extensions: Mapping[str, int],
    current_excludes: Sequence[str],
) -> list[str]:
    result: list[str] = []
    for name in _SUGGESTED_DIRS:
        matching = [directory for directory in seen_dirs if directory.rsplit("/", 1)[-1].casefold() == name]
        if matching and any(not is_prunable_directory(directory, current_excludes) for directory in matching):
            result.append(f"**/{name}/**")
    for extension in _SUGGESTED_EXTENSIONS:
        if seen_extensions.get(extension, 0) and not any(_matches(f"example{extension}", pattern) for pattern in current_excludes):
            result.append(f"**/*{extension}")
    return result


def build_analysis_warnings(
    *,
    total_files: int,
    scanned_entries: int,
    estimated_chunks: int,
    location_warnings: Sequence[str],
    elapsed_seconds: float,
    truncated: bool = False,
) -> list[str]:
    warnings = list(dict.fromkeys(location_warnings))
    if total_files >= LARGE_FOLDER_FILE_WARN or scanned_entries >= LARGE_FOLDER_ENTRY_WARN:
        warnings.append("This source has many files, which may affect indexing performance. Excluding folders you don't need will speed it up.")
    if truncated:
        warnings.append("This folder has too many entries to check completely and exceeds the 8,192-chunk limit. Exclude large subfolders and re-analyze.")
    elif estimated_chunks > DESKTOP_MAX_CHUNKS:
        warnings.append("This source exceeds the 8,192-chunk limit. Exclude files you don't need and re-analyze.")
    elif estimated_chunks > HIGH_CHUNK_WARN:
        warnings.append("This source uses over half of the 8,192-chunk capacity. Consider excluding folders you don't need.")
    if scanned_entries >= 100 and elapsed_seconds * 1000 / scanned_entries > SLOW_ENTRY_MS_WARN and not location_warnings:
        warnings.append("Reading this folder is slow, so indexing may take longer than usual.")
    return warnings


def build_analysis_result(
    *,
    label: str,
    entries: Sequence[tuple[str, int]],
    seen_dirs: AbstractSet[str],
    skipped_files: int,
    scanned_entries: int,
    location_warnings: Sequence[str],
    is_network: bool,
    elapsed_seconds: float,
    truncated: bool = False,
    current_excludes: Sequence[str] = (),
    review_token: str = "",
    branch: str | None = None,
    commit_sha: str | None = None,
) -> dict[str, Any]:
    stats: dict[str, dict[str, Any]] = {}
    extensions: Counter[str] = Counter()
    total_size = 0
    chunks = 0
    for path, size in entries:
        extension = Path(path).suffix.casefold()
        extensions[".min.js" if path.casefold().endswith(".min.js") else extension] += 1
        count = max(1, math.ceil(size / DESKTOP_CHUNK_CHARS))
        item = stats.setdefault(extension, {"extension": extension, "file_count": 0, "total_size_bytes": 0, "estimated_chunks": 0})
        item["file_count"] += 1
        item["total_size_bytes"] += size
        item["estimated_chunks"] += count
        total_size += size
        chunks += count
    result: dict[str, Any] = {
        "total_files": len(entries),
        "total_size_bytes": total_size,
        "total_size_mb": total_size / _MIB,
        "estimated_chunks": chunks,
        "estimated_index_size_mb": chunks * 1536 / _MIB,
        "file_type_stats": sorted(stats.values(), key=lambda item: (-item["estimated_chunks"], item["extension"])),
        "warnings": build_analysis_warnings(
            total_files=len(entries),
            scanned_entries=scanned_entries,
            estimated_chunks=chunks,
            location_warnings=location_warnings,
            elapsed_seconds=elapsed_seconds,
            truncated=truncated,
        ),
        "suggested_exclusions": suggest_exclusions(seen_dirs, extensions, current_excludes),
        "analysis_duration_seconds": elapsed_seconds,
        "directories_scanned": len(seen_dirs),
        "chunk_size": DESKTOP_CHUNK_CHARS,
        "chunk_overlap": 0,
        "matched_file_patterns": [],
        "commit_history": None,
        "review_token": review_token,
        "label": label,
        "chunk_limit": DESKTOP_MAX_CHUNKS,
        "over_limit": chunks > DESKTOP_MAX_CHUNKS or truncated,
        "truncated": truncated,
        "skipped_files": skipped_files,
        "scanned_entries": scanned_entries,
        "is_network": is_network,
    }
    if branch is not None:
        result["branch"] = branch
    if commit_sha is not None:
        result["commit_sha"] = commit_sha
    return result
