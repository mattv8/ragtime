"""Verify pre-native vector provenance before constructing or invoking a provider."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ragtime.indexer.faiss_refresh import embedding_config_hash, embedding_model_key

LEGACY_RECOVERY = (
    "This legacy index has no verified binding to the selected embedding model. "
    "If it was built after bindings were recorded, restore the settings used then. Otherwise explicitly rebuild it using Text or Hybrid search. "
    "External providers may charge for rebuilding."
)
_CONFIG_PLACEHOLDERS = {"text-embedding-3-small", "bge-small-en-v1.5"}


@dataclass(frozen=True)
class LegacyIdentity:
    provider: str
    model: str
    config_hash: str
    dimension: int | None
    model_key: str | None = None

    def matches(self, client: Any) -> bool:
        if (getattr(client, "provider", None), getattr(client, "model", None)) != (self.provider, self.model):
            return False
        return self.model_key is None or self.model_key == embedding_model_key(self.config_hash, client)

    @property
    def config_digest(self) -> str:
        # Some historical configuration hashes include a raw base URL.
        return hashlib.sha256(self.config_hash.encode()).hexdigest()


def _external(settings: Any, dimension: int | None) -> LegacyIdentity | None:
    def setting(name: str) -> Any:
        return settings.get(name) if isinstance(settings, Mapping) else getattr(settings, name, None)

    if setting("search_mode") not in (None, "hybrid"):
        return None
    provider = setting("embedding_provider")
    model = setting("embedding_model")
    if not isinstance(provider, str) or not provider or provider == "builtin" or not isinstance(model, str) or not model:
        return None
    configured = setting("embedding_dimensions")
    if dimension is not None and (type(dimension) is not int or dimension <= 0 or (configured and configured != dimension)):
        return None
    try:
        config_hash = embedding_config_hash(dict(settings)) if isinstance(settings, Mapping) else settings.get_embedding_config_hash()
    except (ValueError, AttributeError):
        return None
    return LegacyIdentity(provider, model, config_hash, dimension)


def legacy_embedding_identity(settings: Any, embeddings: Any, dimension: int) -> dict[str, Any] | None:
    """Attest to an observed full publication, never to a settings-only refresh."""
    identity = _external(settings, dimension)
    if not identity or not identity.matches(embeddings) or not getattr(embeddings, "endpoint", None):
        return None
    return {
        "provider": identity.provider,
        "model": identity.model,
        "dimension": dimension,
        "config_digest": identity.config_digest,
        "model_key": embedding_model_key(identity.config_hash, embeddings),
    }


def legacy_identity(settings: Any, *, snapshot: Mapping[str, Any] | None = None, dimension: int | None = None) -> LegacyIdentity | None:
    """Documents require their own evidence. Legacy folders also check their FAISS generation at the backend."""
    identity = _external(settings, dimension)
    if not identity:
        return None
    if snapshot is None:
        tracked = settings.get("embedding_config_hash") if isinstance(settings, Mapping) else getattr(settings, "embedding_config_hash", None)
        return identity if tracked == identity.config_hash else None
    if snapshot.get("search_mode"):
        return None
    if "embedding_identity" in snapshot:
        observed = snapshot["embedding_identity"]
        if not isinstance(observed, dict) or observed.get("config_digest") != identity.config_digest:
            return None
        if (observed.get("provider"), observed.get("model")) != (identity.provider, identity.model):
            return None
        width = observed.get("dimension")
        key = observed.get("model_key")
        if type(width) is not int or width <= 0 or (dimension is not None and dimension != width) or not isinstance(key, str) or len(key) != 64:
            return None
        return LegacyIdentity(identity.provider, identity.model, identity.config_hash, width, key)

    # IndexConfig historically serialized its default model even when another
    # provider created the index. Only a per-index configuration hash can bind it.
    if snapshot.get("embedding_config_hash") != identity.config_hash or snapshot.get("embedding_provider", identity.provider) != identity.provider:
        return None
    recorded = snapshot.get("embedding_model")
    if recorded and recorded not in _CONFIG_PLACEHOLDERS and recorded != identity.model:
        return None
    return identity
