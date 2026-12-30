"""
Shared file utilities for indexing services.

This module extracts common file handling functionality used by both
IndexerService (upload/git) and FilesystemIndexerService (local/SMB/NFS).
"""

import fnmatch
import hashlib
import json
import os
import re
import tarfile
import zipfile
from pathlib import Path
from typing import Any, List, Literal, Optional, Tuple
from urllib.parse import quote, urlsplit, urlunsplit

from ragtime.core.file_constants import (
    MINIFIED_PATTERNS,
    OCR_EXTENSIONS,
    PARSEABLE_DOCUMENT_EXTENSIONS,
    UNPARSEABLE_BINARY_EXTENSIONS,
)
from ragtime.core.git_auth import git_auth_pair
from ragtime.core.logging import get_logger
from ragtime.search.contracts import SearchGeneration, SearchPolicy
from ragtime.search.extraction import is_excluded_path
from ragtime.search.policy import compatible, resolve_policy
from ragtime.search.storage import SearchStore

logger = get_logger(__name__)


def estimated_file_dimension(settings: Any) -> int | None:
    """Estimates run before admission, so never discover a model or read its assets."""
    if settings.search_mode == "text":
        return None
    if settings.embedding_provider == "builtin":
        from ragtime.search.local import BUILTIN_DIMENSION

        return BUILTIN_DIMENSION
    from ragtime.indexer.memory_utils import get_embedding_dimension  # inline-import: keep; parser-only imports must not load Ollama or the HTTP catalog.

    tracked = settings.embedding_dimension if settings.embedding_config_hash == settings.get_embedding_config_hash() else None
    return settings.embedding_dimensions or get_embedding_dimension(settings.embedding_model, {}, tracked_dim=tracked)


async def file_search_policy(
    settings: Any,
    config: Any,
    active: SearchGeneration | None,
    *,
    existing: bool,
    adopt: bool,
) -> SearchPolicy | None:
    """Preserve the serving identity across scheduled and ordinary full refreshes."""
    dimension = None
    if adopt or (not existing and not active):
        mode = config.search_mode or settings.search_mode
        if mode == "hybrid" and settings.embedding_provider != "builtin":
            from ragtime.indexer.vector_utils import get_external_embedding_dimension

            dimension = await get_external_embedding_dimension(settings, search_mode=mode)
    backend = config.vector_store_type.value
    policy = resolve_policy(
        settings,
        backend=backend,
        active=active,
        existing=existing,
        rebuild=adopt,
        search_mode=config.search_mode,
        dimension=dimension,
    )
    if policy and policy.backend != backend:
        raise ValueError("Changing the vector backend requires an explicit search rebuild")
    if policy is None:
        if settings.search_mode == "text" or settings.embedding_provider == "builtin" or settings.has_embedding_config_changed():
            raise ValueError("Restore the previous embedding settings or explicitly rebuild this legacy index")
    elif policy.provider not in ("", "builtin") and settings.search_mode != "text" and not compatible(policy, settings, dimension=dimension):
        raise ValueError("Restore the indexed embedding configuration or explicitly rebuild this index")
    return policy


def needs_vector_backend(policy: SearchPolicy, semantic_available: bool) -> bool:
    """Builtin pgvector embeddings are owned by the shared record writer."""
    return semantic_available and policy.mode == "hybrid" and (policy.backend == "faiss" or policy.provider != "builtin")


async def pending_file_embeddings(store: SearchStore, active: SearchGeneration, semantic_available: bool) -> bool:
    if not semantic_available or active.policy.provider != "builtin" or active.policy.backend != "pgvector":
        return False
    return bool(await store.missing_embeddings(active, limit=1))


async def promote_file_vectors(tx: Any, name: str, staging: str, removed: set[str], *, rebuild: bool) -> None:
    """Move only replaced paths into the legacy external pgvector table in the publication transaction."""
    await tx.execute_raw(
        """
        DELETE FROM filesystem_embeddings WHERE index_name = $1 AND
            ($2 OR file_path IN (SELECT file_path FROM filesystem_embeddings WHERE index_name = $3)
                OR file_path IN (SELECT jsonb_array_elements_text($4::jsonb)))
        """,
        name,
        rebuild,
        staging,
        json.dumps(sorted(removed)),
    )
    await tx.execute_raw("UPDATE filesystem_embeddings SET index_name = $1 WHERE index_name = $2", name, staging)


# ==============================================================================
# Hardcoded exclude patterns - directories that should never be indexed
# ==============================================================================
HARDCODED_EXCLUDES = [
    ".git/**",
    "__pycache__/**",
    "node_modules/**",
    ".venv/**",
    "venv/**",
    "**/vendor/**",  # Third-party libraries (JS/PHP/etc.)
    "**/static/vendor/**",  # Static vendor assets
]


# ==============================================================================
# Git Provider Token Authentication
# ==============================================================================
# Supported platforms and their HTTPS clone URL token formats:
#
# GitHub (github.com):
#   - Token prefixes: ghp_, gho_, ghu_, ghs_, ghr_, github_pat_
#   - Format: https://x-access-token:{token}@github.com/owner/repo.git
#
# GitLab (gitlab.com and self-hosted):
#   - Token prefixes: glpat-, glptt-, gldt-, glsoat-
#   - Format: https://oauth2:{token}@{host}/owner/repo.git
#
# Bitbucket (bitbucket.org):
#   - Format: https://x-bitbucket-api-token-auth:{token}@bitbucket.org/...
#
# Generic (Gitea, Gogs, Forgejo, etc.):
#   - Format: https://{token}@{host}/owner/repo.git
# ==============================================================================


def build_authenticated_git_url(git_url: str, token: Optional[str] = None) -> str:
    """
    Build a Git clone URL with embedded token authentication.

    Detects the Git provider from the URL hostname or token prefix and applies
    the appropriate authentication format.

    Args:
        git_url: The original HTTPS Git URL (e.g., https://github.com/owner/repo.git)
        token: Optional personal access token for authentication

    Returns:
        The URL with embedded credentials, or the original URL if no token provided
    """
    if not token:
        return git_url

    parsed = urlsplit(git_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return git_url
    username, password = git_auth_pair(git_url, token)
    userinfo = quote(username, safe="")
    if password:
        userinfo = f"{userinfo}:{quote(password, safe='')}"
    return urlunsplit((parsed.scheme, f"{userinfo}@{parsed.netloc}", parsed.path, parsed.query, parsed.fragment))


# ==============================================================================
# Git Clone Progress Parsing
# ==============================================================================
# ``git clone --progress`` emits several phases on stderr, each counting from
# 0% to 100% independently:
#
#   remote: Enumerating/Counting objects: N%
#   remote: Compressing objects: N%
#   Receiving objects: N%   <- the network download, dominates the wall time
#   Resolving deltas: N%
#   Updating files: N%      <- checkout
#
# Reporting the raw per-phase percentage makes the bar jump around and appear
# stuck (e.g. it hits 100% during "Counting objects" then sits while the real
# download runs). To produce a smooth, monotonic 0-1 fraction we weight each
# phase by its typical share of the total clone time and accumulate.

_GIT_CLONE_PROGRESS_PHASES: Tuple[Tuple[str, float], ...] = (
    ("counting", 0.05),
    ("compressing", 0.10),
    ("receiving", 0.70),
    ("resolving", 0.12),
    ("updating", 0.03),
)

_GIT_PROGRESS_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def parse_git_progress_pct(line: str) -> Optional[float]:
    """Return the first percentage (0-100) found in a git progress line."""
    match = _GIT_PROGRESS_PCT_RE.search(line)
    return float(match.group(1)) if match else None


def git_clone_progress_phase(line: str) -> Optional[str]:
    """Classify a git clone progress line into a known phase name."""
    lowered = line.lower()
    if "counting objects" in lowered or "enumerating objects" in lowered:
        return "counting"
    if "compressing objects" in lowered:
        return "compressing"
    if "receiving objects" in lowered:
        return "receiving"
    if "resolving deltas" in lowered:
        return "resolving"
    if "updating files" in lowered or "checking out files" in lowered:
        return "updating"
    return None


def git_clone_overall_fraction(phase: str, phase_pct: float) -> Optional[float]:
    """Map a git clone phase + its 0-100% into an overall 0-1 fraction.

    Earlier phases contribute their full weight once reached; the active phase
    contributes a partial slice based on *phase_pct*. Returns ``None`` for an
    unknown phase.
    """
    cumulative = 0.0
    phase_fraction = max(0.0, min(1.0, phase_pct / 100.0))
    for name, weight in _GIT_CLONE_PROGRESS_PHASES:
        if name == phase:
            return max(0.0, min(1.0, cumulative + weight * phase_fraction))
        cumulative += weight
    return None


def git_clone_fraction_from_line(line: str) -> Optional[float]:
    """Convenience: parse a git clone line into an overall 0-1 fraction.

    Falls back to the raw percentage as a fraction when the line has a percent
    but no recognized phase name. Returns ``None`` when no percentage present.
    """
    pct = parse_git_progress_pct(line)
    if pct is None:
        return None
    phase = git_clone_progress_phase(line)
    if phase is not None:
        fraction = git_clone_overall_fraction(phase, pct)
        if fraction is not None:
            return fraction
    return max(0.0, min(1.0, pct / 100.0))


def compute_file_hash(file_path: Path, hash_algorithm: str = "sha256") -> str:
    """
    Compute hash of a file for change detection.

    Args:
        file_path: Path to the file
        hash_algorithm: Hash algorithm to use (default: sha256)

    Returns:
        Hex digest of the file hash
    """
    hasher = hashlib.new(hash_algorithm)
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_directory_size_bytes(path: Path) -> int:
    """Return total size of regular files under a directory using os.scandir."""
    total = 0
    stack = [path]

    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue

    return total


def matches_pattern(path: str, patterns: List[str]) -> bool:
    """
    Check if a path matches any of the given glob patterns.

    Handles both directory-prefixed patterns (**/) and simple patterns.

    Args:
        path: Relative path to check (forward slashes)
        patterns: List of glob patterns to match against

    Returns:
        True if path matches any pattern
    """
    filename = Path(path).name
    return get_matching_pattern(path, filename, patterns) is not None


def get_matching_pattern(
    rel_path: str,
    filename: str,
    patterns: List[str],
) -> Optional[str]:
    """Return the first pattern matching either a relative path or filename."""
    for pattern in patterns:
        clean_pattern = pattern.removeprefix("**/").removeprefix("*/")
        if fnmatch.fnmatch(rel_path, clean_pattern):
            return pattern
        if fnmatch.fnmatch(filename, clean_pattern):
            return pattern
        if fnmatch.fnmatch(rel_path, pattern):
            return pattern
        if fnmatch.fnmatch(filename, pattern):
            return pattern
    return None


def get_matching_file_pattern(
    file_path: Path,
    base_path: Path,
    patterns: List[str],
) -> Optional[str]:
    """Return the first pattern matching a file relative to a base path."""
    rel_path = file_path.relative_to(base_path).as_posix()
    return get_matching_pattern(rel_path, file_path.name, patterns)


def is_excluded_by_patterns(
    file_path: Path,
    base_path: Path,
    exclude_patterns: List[str],
    *,
    skip_minified: bool = True,
    include_hardcoded: bool = True,
) -> bool:
    """Check user, hardcoded, and optional minified excludes for a file."""
    patterns = list(exclude_patterns)
    if include_hardcoded:
        patterns.extend(HARDCODED_EXCLUDES)
    if skip_minified:
        patterns.extend(MINIFIED_PATTERNS)
    return get_matching_file_pattern(file_path, base_path, patterns) is not None


def is_excluded_directory(
    dir_path: Path,
    base_path: Path,
    exclude_patterns: List[str],
    *,
    include_hardcoded: bool = True,
) -> bool:
    """Check whether a directory should be pruned before descending into it."""
    patterns = list(exclude_patterns)
    if include_hardcoded:
        patterns.extend(HARDCODED_EXCLUDES)
    rel_path = dir_path.relative_to(base_path).as_posix()
    return get_matching_pattern(rel_path, dir_path.name, patterns) is not None or get_matching_pattern(f"{rel_path}/", dir_path.name, patterns) is not None


def _looks_binary(sample: bytes, *, threshold: float = 0.30) -> bool:
    """Return True when ``sample`` bytes look like binary content.

    Reused by :func:`has_binary_content` (file path) and any caller that
    already has the bytes in memory (e.g. document_parser).
    """
    if not sample:
        return False

    for bom, encoding in (
        (b"\xef\xbb\xbf", "utf-8-sig"),
        (b"\xff\xfe", "utf-16"),
        (b"\xfe\xff", "utf-16"),
    ):
        if sample.startswith(bom):
            try:
                sample.decode(encoding)
                return False
            except UnicodeDecodeError:
                break

    if b"\0" in sample:
        return True

    try:
        sample.decode("utf-8")
        return False
    except UnicodeDecodeError:
        pass

    text_bytes = set(range(32, 127)) | {8, 9, 10, 12, 13}
    non_text_bytes = sum(byte not in text_bytes for byte in sample)
    return (non_text_bytes / len(sample)) > threshold


def has_binary_content(file_path: Path, sample_size: int = 8192, *, raise_on_error: bool = False) -> bool:
    """Check whether file content appears binary using a small byte sample."""
    try:
        with file_path.open("rb") as handle:
            sample = handle.read(sample_size)
    except OSError:
        if raise_on_error:
            raise
        return True
    return _looks_binary(sample)


def should_index_file_type(
    file_path: Path,
    *,
    matches_include_pattern: bool,
    ocr_enabled: bool,
    raise_on_error: bool = False,
) -> bool:
    """
    Decide whether a file's type/content is eligible for indexing.

    The extension taxonomy lives in file_constants.py. This helper combines that
    taxonomy with a content sniff so explicit extension lists do not hide
    text-like files such as .plist files or extensionless scripts.
    """
    suffix = file_path.suffix.lower()

    if suffix in OCR_EXTENSIONS:
        return ocr_enabled

    if suffix in UNPARSEABLE_BINARY_EXTENSIONS:
        return False

    if suffix in PARSEABLE_DOCUMENT_EXTENSIONS:
        return matches_include_pattern

    return not has_binary_content(file_path, raise_on_error=raise_on_error)


def extract_archive(
    archive_path: Path,
    extract_dir: Path,
    max_total_size: int = 5 * 1024 * 1024 * 1024,  # 5 GB
    max_file_count: int = 100000,
) -> None:
    """
    Extract a zip or tar archive to a directory.

    Supports: .zip, .tar, .tar.gz, .tgz, .tar.bz2

    Args:
        archive_path: Path to the archive file
        extract_dir: Directory to extract into
        max_total_size: Maximum total extracted size (protection against zip bombs)
        max_file_count: Maximum number of files to extract

    Raises:
        ValueError: If archive format is unsupported or extraction limits exceeded
    """
    archive_name = archive_path.name.lower()
    total_size = 0
    file_count = 0
    extract_dir_resolved = extract_dir.resolve()

    if archive_name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                file_count += 1
                total_size += info.file_size
                if file_count > max_file_count:
                    raise ValueError(f"Archive contains too many files (max: {max_file_count})")
                if total_size > max_total_size:
                    raise ValueError(f"Archive too large when extracted (max: {max_total_size // (1024 * 1024 * 1024)} GB)")
                # Zip Slip protection: reject entries that escape extract_dir
                target = (extract_dir_resolved / info.filename).resolve()
                if not target.is_relative_to(extract_dir_resolved):
                    raise ValueError(f"Archive member would escape target directory: {info.filename}")
            zf.extractall(extract_dir)

    elif archive_name.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2")):
        mode: Literal["r:*"] = "r:*"  # Auto-detect compression
        with tarfile.open(archive_path, mode) as tf:
            for member in tf.getmembers():
                file_count += 1
                total_size += member.size
                if file_count > max_file_count:
                    raise ValueError(f"Archive contains too many files (max: {max_file_count})")
                if total_size > max_total_size:
                    raise ValueError(f"Archive too large when extracted (max: {max_total_size // (1024 * 1024 * 1024)} GB)")
            # Use filter='data' to strip path traversal, absolute paths,
            # and dangerous special members (Python 3.12+).
            tf.extractall(extract_dir, filter="data")

    else:
        raise ValueError(f"Unsupported archive format: {archive_path.suffix}. Supported: .zip, .tar, .tar.gz, .tgz, .tar.bz2")

    logger.info(f"Extracted {file_count} files ({total_size // (1024 * 1024)} MB) to {extract_dir}")


def find_source_dir(extract_dir: Path) -> Path:
    """
    Find the actual source directory after archive extraction.

    Handles cases where archives contain a single top-level directory.

    Args:
        extract_dir: Directory where archive was extracted

    Returns:
        Path to the actual source directory
    """
    contents = list(extract_dir.iterdir())

    # If there's exactly one directory and no files, use that directory
    if len(contents) == 1 and contents[0].is_dir():
        nested_dir = contents[0]
        # Check if the nested directory contains the actual source
        nested_contents = list(nested_dir.iterdir())
        if nested_contents:
            logger.info(f"Using nested directory: {nested_dir.name}")
            return nested_dir

    return extract_dir


def collect_files_recursive(
    base_path: Path,
    include_patterns: List[str],
    exclude_patterns: List[str],
    max_files: int = 100000,
    skip_minified: bool = True,
    max_file_size_bytes: int = 10 * 1024 * 1024,
    follow_symlinks: bool = False,
    ocr_enabled: bool = False,
    strict: bool = False,
) -> List[Tuple[Path, int]]:
    """
    Recursively collect files matching the given patterns.

    Args:
        base_path: Base directory to scan
        include_patterns: Glob patterns files must match
        exclude_patterns: Glob patterns that exclude files
        max_files: Maximum number of files to collect
        skip_minified: Whether to skip minified files
        max_file_size_bytes: Maximum file size to include
        follow_symlinks: Whether to follow symbolic links

    Returns:
        List of (file_path, size) tuples
    """
    results: List[Tuple[Path, int]] = []

    def scan_error(error: OSError) -> None:
        if strict:
            raise error

    for dirpath, dirnames, filenames in os.walk(base_path, followlinks=follow_symlinks, onerror=scan_error):
        current_dir = Path(dirpath)
        if not follow_symlinks:
            dirnames[:] = [dirname for dirname in dirnames if not (current_dir / dirname).is_symlink()]
        dirnames[:] = [
            dirname
            for dirname in dirnames
            if not is_excluded_path((current_dir / dirname).relative_to(base_path).as_posix())
            and not is_excluded_directory(
                current_dir / dirname,
                base_path,
                exclude_patterns,
            )
        ]

        for filename in filenames:
            if len(results) >= max_files:
                if strict:
                    raise ValueError("Refusing to publish an incomplete file scan")
                logger.warning(f"Reached max file limit ({max_files})")
                return results

            file_path = current_dir / filename
            if is_excluded_path(file_path.relative_to(base_path).as_posix()):
                continue

            if not follow_symlinks and file_path.is_symlink():
                continue
            if not file_path.is_file():
                if strict:
                    file_path.stat()
                continue

            if is_excluded_by_patterns(
                file_path,
                base_path,
                exclude_patterns,
                skip_minified=skip_minified,
            ):
                continue

            try:
                size = file_path.stat().st_size
                if size == 0 or size > max_file_size_bytes:
                    continue
            except OSError:
                if strict:
                    raise
                continue

            matches_include = get_matching_file_pattern(file_path, base_path, include_patterns) is not None
            if not should_index_file_type(
                file_path,
                matches_include_pattern=matches_include,
                ocr_enabled=ocr_enabled,
                raise_on_error=strict,
            ):
                continue

            results.append((file_path, size))

    return results
