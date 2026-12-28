#!/usr/bin/env python3
"""Install the checksum-pinned grammars of tree-sitter-language-pack into an image."""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from importlib.metadata import version
from pathlib import Path

import tree_sitter_language_pack

# Update both together with the pin in pyproject.toml, and docker/licenses/tree-sitter-grammars.txt.
PACKAGE_VERSION = "1.6.2"
MANIFEST_SHA256 = "39e53840bb31cd934b8829b7e0a968bb53cf3a4c0a849e5aede471e0b78e7f7f"
MANIFEST_URL = f"https://github.com/kreuzberg-dev/tree-sitter-language-pack/releases/download/v{PACKAGE_VERSION}/parsers.json"
# Read by ragtime/indexer/grammars.py.
GRAMMAR_ROOT = Path("/opt/ragtime/tree-sitter-language-pack")
MANIFEST_TIMEOUT_SECONDS = 60
# Published without a link to the C++ runtime. Ragtime never selects them.
UNLOADABLE_LANGUAGES = frozenset({"mojo", "nim", "norg"})


def install_grammars(destination: Path = GRAMMAR_ROOT, *, manifest_url: str = MANIFEST_URL) -> None:
    """Download and verify every grammar for this platform.

    The manifest holds the address and SHA-256 of each platform's bundle, and the
    package checks the bundle against it. The manifest stays next to the grammars
    because the package otherwise fetches it for every language it does not know.
    """
    installed_version = version("tree-sitter-language-pack")
    if installed_version != PACKAGE_VERSION:
        raise ValueError(f"tree-sitter-language-pack {installed_version} is installed, but the grammars are pinned to {PACKAGE_VERSION}")

    with urllib.request.urlopen(manifest_url, timeout=MANIFEST_TIMEOUT_SECONDS) as response:
        manifest = response.read()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Grammar manifest checksum verification failed")

    version_directory = destination / f"v{PACKAGE_VERSION}"
    version_directory.mkdir(parents=True, exist_ok=True)
    (version_directory / "manifest.json").write_bytes(manifest)
    tree_sitter_language_pack.configure(cache_dir=str(version_directory / "libs"))
    tree_sitter_language_pack.download_all()

    languages = set(json.loads(manifest)["languages"])
    missing = languages - set(tree_sitter_language_pack.downloaded_languages())
    if missing:
        raise ValueError(f"Grammars missing from the bundle: {', '.join(sorted(missing))}")
    for language in sorted(languages - UNLOADABLE_LANGUAGES):
        tree_sitter_language_pack.get_language(language)


def main() -> int:
    try:
        install_grammars()
    except (OSError, ValueError, RuntimeError, LookupError) as error:
        print(f"Failed to install tree-sitter grammars: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
