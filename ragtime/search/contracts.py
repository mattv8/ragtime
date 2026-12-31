"""Values shared by native search writers and readers."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SearchScope:
    source: str
    index_id: str

    def __post_init__(self) -> None:
        if not self.source.strip() or not self.index_id.strip():
            raise ValueError("Search requires both a source and an index ID")


@dataclass(frozen=True)
class SearchPolicy:
    mode: str
    provider: str
    model: str
    dimension: int
    backend: str
    config_hash: str = ""


@dataclass(frozen=True)
class SearchGeneration:
    scope: SearchScope
    generation: str
    policy: SearchPolicy


@dataclass(frozen=True)
class SearchRecord:
    path: str
    content: str
    ordinal: int = 0
    start_line: int | None = None
    end_line: int | None = None
    identifiers: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: Sequence[float] | None = None


@dataclass(frozen=True)
class SearchHit:
    scope: SearchScope
    record: SearchRecord
    score: float
    channel: str

    @property
    def identity(self) -> tuple[SearchScope, str, int]:
        return self.scope, self.record.path, self.record.ordinal
