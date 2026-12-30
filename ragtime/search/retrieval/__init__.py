"""Authorized native retrieval without server or model initialization."""

from __future__ import annotations

import asyncio
import math
import re
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from importlib import import_module
from typing import TYPE_CHECKING, TypedDict

from ragtime.search.contracts import SearchGeneration, SearchHit, SearchPolicy, SearchScope
from ragtime.search.extraction import is_excluded_path

if TYPE_CHECKING:
    from ragtime.search.storage import SearchStore

_EmbedQuery = Callable[[SearchPolicy, str], Awaitable[Sequence[float] | None]]
_Semantic = Callable[[SearchGeneration, Sequence[float], int], Awaitable[Sequence[SearchHit]]]
_Legacy = Callable[[SearchScope], Awaitable[Sequence[SearchHit] | None]]
_Identity = tuple[SearchScope, str, int]
_LEXICAL = ("exact", "structure", "text")
_CHANNELS = (*_LEXICAL, "semantic")
_RRF_OFFSET = 60


class _RecordFilters(TypedDict, total=False):
    document_type: str
    record_type: str


@dataclass(frozen=True)
class SearchResult:
    hits: tuple[SearchHit, ...]
    semantic_available: bool
    missing_scopes: tuple[SearchScope, ...]
    unavailable_scopes: tuple[SearchScope, ...] = ()
    coverage: dict[SearchScope, str] = field(default_factory=dict)

    def semantic_notice(self, scope: SearchScope) -> str | None:
        """Only report coverage for scopes that survived the final access check."""
        if scope in self.unavailable_scopes:
            return "Semantic search unavailable."
        if self.coverage.get(scope) == "partial":
            return "Semantic search has partial coverage. Some results may be missing."
        return None


async def _embed(policy: SearchPolicy, query: str, embed_query: _EmbedQuery | None) -> Sequence[float] | None:
    if not (policy.config_hash and policy.provider and policy.model and policy.dimension > 0):
        return None
    if policy.provider == "builtin" and (policy.model != "bge-small-en-v1.5" or policy.dimension != 384):
        return None
    try:
        if embed_query is not None:
            vector = await embed_query(policy, query)
        elif policy.provider == "builtin":
            local = import_module("ragtime.search.local")
            if policy.config_hash != await asyncio.to_thread(local.builtin_fingerprint):
                return None
            vector = await local.get_builtin_embeddings().aembed_query(query)
        else:
            return None
        if vector is not None and len(vector) == policy.dimension and all(map(math.isfinite, vector)) and any(vector):
            return vector
    except Exception:
        # Provider errors may contain credentials; only expose unavailability.
        return None
    return None


def rank_hits(hits: Sequence[SearchHit], *, limit: int) -> tuple[SearchHit, ...]:
    """Fuse channel ranks with one vote per channel, prioritizing exact matches."""
    if limit <= 0:
        return ()
    # Scores are comparable only within one index and channel.
    channels: dict[tuple[SearchScope, str], dict[_Identity, SearchHit]] = defaultdict(dict)
    for hit in hits:
        if hit.channel not in _CHANNELS or not math.isfinite(hit.score):
            continue
        channel = channels[hit.scope, hit.channel]
        if hit.identity not in channel or hit.score > channel[hit.identity].score:
            channel[hit.identity] = hit

    scores: dict[_Identity, float] = defaultdict(float)
    representatives: dict[_Identity, SearchHit] = {}
    for key in sorted(channels, key=lambda pair: _CHANNELS.index(pair[1])):
        channel = channels[key]
        ranked = sorted(channel.values(), key=lambda h: (-h.score, h.record.path, h.record.ordinal))
        for rank, hit in enumerate(ranked, 1):
            scores[hit.identity] += 1 / (_RRF_OFFSET + rank)
            representatives.setdefault(hit.identity, hit)

    def priority(hit: SearchHit) -> tuple[int, float, str, str, str, int]:
        # Storage reserves exact score 2 for declarations, full filenames and paths.
        tier = 0
        if hit.channel == "exact":
            tier = 2 if hit.score == 2.0 else 1
        return -tier, -scores[hit.identity], hit.scope.source, hit.scope.index_id, hit.record.path, hit.record.ordinal

    ordered = sorted(representatives.values(), key=priority)
    return tuple(replace(hit, score=scores[hit.identity]) for hit in ordered[:limit])


async def search(
    query: str,
    *,
    store: SearchStore,
    scopes: Sequence[SearchScope],
    reauthorize: Callable[[SearchScope], Awaitable[bool]],
    limit: int = 10,
    mode: str = "hybrid",
    embed_query: _EmbedQuery | None = None,
    semantic: _Semantic | None = None,
    legacy: _Legacy | None = None,
    semantic_ready: Callable[[SearchGeneration], bool] | None = None,
    document_type: str | None = None,
    record_type: str | None = None,
) -> SearchResult:
    """Search current generations. A supplied embedder must verify the policy fingerprint."""
    if mode not in ("hybrid", "text", "semantic"):
        raise ValueError("Unsupported query mode")
    if document_type is not None and (not document_type.strip() or any(scope.source != "pdm" for scope in scopes)):
        raise ValueError("Document type requires a PDM scope")
    filters: _RecordFilters = {}
    if record_type is not None:
        if record_type != "git_commit" or document_type is not None or any(scope.source != "git" for scope in scopes):
            raise ValueError("Commit filtering requires Git scopes")
        filters["record_type"] = record_type
    elif document_type is not None:
        filters["document_type"] = document_type
    if not query.strip() or limit <= 0:
        return SearchResult((), False, ())

    vectors: dict[tuple[str, str, str, int], Sequence[float] | None] = {}
    pending: dict[SearchScope, tuple[SearchGeneration | None, list[SearchHit], bool]] = {}
    coverage: dict[SearchScope, str] = {}
    depth = max(50, limit)
    for scope in dict.fromkeys(scopes):
        if not await reauthorize(scope):
            continue
        generation = await store.active(scope)
        if generation is None:
            fallback = await legacy(scope) if legacy is not None and mode != "text" else None
            pending[scope] = (None, [hit for hit in fallback or () if hit.scope == scope and hit.channel == "semantic"], fallback is not None)
            continue
        if generation.scope != scope:
            continue
        policy = generation.policy
        native = policy.provider == "builtin" and policy.backend == "pgvector"
        vector = None
        ready = mode != "text" and policy.mode == "hybrid" and (native or semantic is not None) and (semantic_ready is None or semantic_ready(generation))
        if ready and native:
            state = await store.embedding_coverage(generation, **filters)
            if state is None:
                continue
            coverage[scope] = state
            if state == "empty":
                pending[scope] = (generation, [], True)
                continue
            ready = state in ("partial", "complete")
        if ready:
            key = (policy.provider, policy.model, policy.config_hash, policy.dimension)
            if key not in vectors:
                vectors[key] = await _embed(policy, query, embed_query)
            vector = vectors[key]

        candidates: list[SearchHit] = []
        available = False
        if mode != "semantic" or (native and vector is not None):
            if mode == "semantic":
                rows = await store.candidates(scope, query, limit=depth, embedding=vector, semantic_only=True, **filters)
            else:
                rows = await store.candidates(scope, query, limit=depth, embedding=vector if native else None, **filters)
            available = native and vector is not None
            allowed = () if mode == "semantic" else _LEXICAL
            candidates.extend(hit for hit in rows if hit.scope == scope and (hit.channel in allowed or (available and hit.channel == "semantic")))
        if not native and vector is not None and semantic is not None:
            try:
                matches = await semantic(generation, vector, depth)
            except Exception:
                matches = ()
            else:
                available = True
            candidates.extend(hit for hit in matches if hit.scope == scope and hit.channel == "semantic")
        if document_type is not None:
            candidates = [hit for hit in candidates if str(hit.record.metadata.get("document_type", "")).casefold() == document_type.casefold()]
        pending[scope] = (generation, candidates, available)

    # Check again after *all* provider calls: later scopes may have taken time.
    hits: list[SearchHit] = []
    missing: list[SearchScope] = []
    unavailable: list[SearchScope] = []
    semantic_available = False
    for scope, (generation, candidates, available) in pending.items():
        if not await reauthorize(scope) or await store.active(scope) != generation:
            coverage.pop(scope, None)
            continue
        if generation is None:
            missing.append(scope)
        requested = generation.policy.mode == "hybrid" if generation else legacy is not None
        if not available and (mode == "semantic" or (mode == "hybrid" and requested)):
            unavailable.append(scope)
        hits.extend(hit for hit in candidates if record_type is None or hit.record.metadata.get("type") == record_type)
        semantic_available |= available
    return SearchResult(rank_hits(hits, limit=limit), semantic_available, tuple(missing), tuple(unavailable), coverage)


def format_hit(hit: SearchHit) -> str:
    """Show a relative citation, never a grant ID, host directory or raw metadata."""
    record = hit.record
    path = record.path.replace("\\", "/").split("?", 1)[0].split("#", 1)[0]
    if "://" in path or path.startswith("//") or is_excluded_path(path):
        path = "[redacted]"
    elif path.startswith(("/", "~")) or ":" in path or ".." in path.split("/"):
        path = path.rsplit("/", 1)[-1]
    if not path or not path.isprintable() or ":" in path:
        path = "[redacted]"
    labels = [hit.scope.source, path, f"chunk {record.ordinal}"]
    if record.start_line is not None:
        labels.append(f"lines {record.start_line}-{record.end_line or record.start_line}")
    if hit.scope.source == "git":
        commit = record.metadata.get("commit_hash") or record.metadata.get("commit")
        if isinstance(commit, str) and re.fullmatch(r"[a-fA-F0-9]{7,64}", commit):
            labels.append(f"commit {commit[:12]}")
    return f"[{' | '.join(labels)}]\n{record.content}"
