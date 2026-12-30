"""Select an index identity without opening a model, a database or a credential."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ragtime.search.contracts import SearchGeneration, SearchPolicy
from ragtime.search.local import BUILTIN_DIMENSION, BUILTIN_MODEL, BUILTIN_PROVIDER


def _setting(settings: object, name: str, default: Any = None) -> Any:
    return settings.get(name, default) if isinstance(settings, Mapping) else getattr(settings, name, default)


def _external_identity(settings: object, provider: str, model: str) -> str:
    # Use the same endpoint validation and normalization as existing server indexes.
    from ragtime.indexer.models import AppSettings  # inline-import: keep - external providers are server-only

    return AppSettings(
        embedding_provider=provider,
        embedding_model=model,
        embedding_dimensions=_setting(settings, "embedding_dimensions"),
        openai_compatible_base_url=_setting(settings, "openai_compatible_base_url") or "",
    ).get_embedding_config_hash()


def policy_from_settings(
    settings: object,
    *,
    backend: str = "pgvector",
    search_mode: str | None = None,
    dimension: int | None = None,
    fingerprint: str | None = None,
) -> SearchPolicy:
    """For a new index only. An empty builtin fingerprint denotes text ready, vectors pending."""
    backend = getattr(backend, "value", backend)
    if backend not in ("faiss", "pgvector"):
        raise ValueError("Unknown vector backend")
    mode = _setting(settings, "search_mode", "hybrid") if search_mode is None else search_mode
    if mode == "text":
        return SearchPolicy("text", "", "", 0, backend)
    if mode != "hybrid":
        raise ValueError("Index search mode must be hybrid or text")
    provider = _setting(settings, "embedding_provider", BUILTIN_PROVIDER)
    if provider == BUILTIN_PROVIDER:
        return SearchPolicy("hybrid", BUILTIN_PROVIDER, BUILTIN_MODEL, BUILTIN_DIMENSION, backend, fingerprint or "")
    model = _setting(settings, "embedding_model")
    if not isinstance(provider, str) or not provider.strip() or not isinstance(model, str) or not model.strip():
        raise ValueError("An external index requires an explicit provider and model")
    if dimension is None:
        dimension = _setting(settings, "embedding_dimensions")
    if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension <= 0:
        raise ValueError("An external index requires the actual embedding dimension")
    return SearchPolicy("hybrid", provider, model, dimension, backend, _external_identity(settings, provider, model))


def resolve_policy(
    settings: object,
    *,
    backend: str = "pgvector",
    active: SearchGeneration | None = None,
    existing: bool = False,
    rebuild: bool = False,
    search_mode: str | None = None,
    dimension: int | None = None,
    fingerprint: str | None = None,
) -> SearchPolicy | None:
    """Return None for a legacy inventory until an explicit rebuild adopts native search."""
    if not rebuild:
        if active is not None:
            return active.policy
        if existing:
            return None
    return policy_from_settings(settings, backend=backend, search_mode=search_mode, dimension=dimension, fingerprint=fingerprint)


def compatible(policy: SearchPolicy, settings: object, *, dimension: int | None = None, fingerprint: str | None = None) -> bool:
    """Check the runtime identity before embedding. A provider default never opts data into a new model."""
    if policy.mode != "hybrid" or _setting(settings, "search_mode", "hybrid") != "hybrid" or not policy.config_hash:
        return False
    if dimension is not None and dimension != policy.dimension:
        return False
    if policy.provider == BUILTIN_PROVIDER:
        return policy.model == BUILTIN_MODEL and policy.dimension == BUILTIN_DIMENSION and policy.config_hash == fingerprint
    if policy.provider != _setting(settings, "embedding_provider") or policy.model != _setting(settings, "embedding_model"):
        return False
    try:
        return policy == policy_from_settings(settings, backend=policy.backend, dimension=policy.dimension)
    except ValueError:
        return False
