"""Compatibility surface for Desktop's local BGE search pack."""

from pathlib import Path

from ragtime.search.inference import (
    EMBEDDING_DIMENSIONS,
    MAX_BATCH_SIZE,
    MAX_TOKENS,
    MODEL_FILE,
    PAD_TOKEN,
    PROCESSING_VERSION,
    QUERY_INSTRUCTION,
    TOKENIZER_FILE,
    BuiltinInference,
    EmbeddingError,
    asset_fingerprint,
)

INTRA_OP_THREADS = 2

__all__ = [
    "EMBEDDING_DIMENSIONS",
    "INTRA_OP_THREADS",
    "MAX_BATCH_SIZE",
    "MAX_TOKENS",
    "MODEL_FILE",
    "PAD_TOKEN",
    "PROCESSING_VERSION",
    "QUERY_INSTRUCTION",
    "TOKENIZER_FILE",
    "DesktopEmbeddings",
    "EmbeddingError",
    "asset_fingerprint",
]


class DesktopEmbeddings(BuiltinInference):
    def __init__(self, asset_dir: Path) -> None:
        super().__init__(asset_dir, threads=INTRA_OP_THREADS)
