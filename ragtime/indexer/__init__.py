"""Indexer module for creating FAISS indexes."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ragtime.indexer.models import IndexConfig, IndexJob, IndexStatus
    from ragtime.indexer.service import IndexerService

__all__ = ["IndexerService", "IndexJob", "IndexStatus", "IndexConfig"]


def __getattr__(name: str):
    if name in {"IndexConfig", "IndexJob", "IndexStatus"}:
        from ragtime.indexer import models  # inline-import: keep; the shared governor does not need server settings.

        return getattr(models, name)
    if name == "IndexerService":
        from ragtime.indexer.service import IndexerService

        return IndexerService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
