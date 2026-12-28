"""Use the tree-sitter grammars that the server images carry."""

from importlib.metadata import version
from pathlib import Path

from tree_sitter_language_pack import configure

# Filled by docker/scripts/install_tree_sitter_grammars.py. Outside any home
# directory and outside /data, so neither the user nor a volume can hide it.
GRAMMAR_ROOT = Path("/opt/ragtime/tree-sitter-language-pack")


def use_bundled_grammars() -> None:
    """Load grammars from the image; without a matching bundle the package downloads them."""
    libraries = GRAMMAR_ROOT / f"v{version('tree-sitter-language-pack')}" / "libs"
    if libraries.is_dir():
        configure(cache_dir=str(libraries))
