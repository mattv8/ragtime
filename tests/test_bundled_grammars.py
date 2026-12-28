"""The server images carry the grammars and token vocabulary, so indexing code needs no download."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import tempfile
import tomllib
import unittest
from importlib.metadata import version
from pathlib import Path
from unittest import mock

from ragtime.indexer import grammars

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("install_tree_sitter_grammars", ROOT / "docker/scripts/install_tree_sitter_grammars.py")
assert _SPEC is not None and _SPEC.loader is not None
installer = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(installer)


class BundledGrammarLookupTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def configured_directory(self) -> str | None:
        with mock.patch.object(grammars, "GRAMMAR_ROOT", self.root), mock.patch.object(grammars, "configure") as configure:
            grammars.use_bundled_grammars()
        return configure.call_args.kwargs["cache_dir"] if configure.called else None

    def test_bundle_of_the_installed_package_version_is_used(self) -> None:
        libraries = self.root / f"v{version('tree-sitter-language-pack')}" / "libs"
        libraries.mkdir(parents=True)

        self.assertEqual(self.configured_directory(), str(libraries))

    def test_bundle_of_another_package_version_is_ignored(self) -> None:
        (self.root / "v0.0.1" / "libs").mkdir(parents=True)

        self.assertIsNone(self.configured_directory())


class GrammarInstallerTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "parsers.json"
        self.manifest.write_text(json.dumps({"languages": {"python": {}, "go": {}}}))
        self.destination = self.root / "grammars"

    def install(self, *, sha256: str | None = None, downloaded: tuple[str, ...] = ("go", "python"), unloadable: str = "") -> mock.Mock:
        expected = sha256 or hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        pack = mock.Mock()
        pack.downloaded_languages.return_value = list(downloaded)

        def get_language(name: str) -> None:
            if name == unloadable:
                raise LookupError(f"Language '{name}' not found")

        pack.get_language.side_effect = get_language
        with mock.patch.object(installer, "MANIFEST_SHA256", expected), mock.patch.object(installer, "tree_sitter_language_pack", pack):
            installer.install_grammars(self.destination, manifest_url=self.manifest.as_uri())
        return pack

    def test_verified_manifest_is_kept_next_to_the_libraries(self) -> None:
        pack = self.install()

        version_directory = self.destination / f"v{installer.PACKAGE_VERSION}"
        self.assertEqual((version_directory / "manifest.json").read_bytes(), self.manifest.read_bytes())
        pack.configure.assert_called_once_with(cache_dir=str(version_directory / "libs"))
        self.assertEqual({call.args[0] for call in pack.get_language.call_args_list}, {"go", "python"})

    def test_changed_manifest_is_rejected_before_any_grammar_is_downloaded(self) -> None:
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.install(sha256="0" * 64)

        self.assertFalse(self.destination.exists())

    def test_incomplete_bundle_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "go"):
            self.install(downloaded=("python",))

    def test_grammar_that_cannot_be_loaded_is_rejected_unless_known(self) -> None:
        known = mock.patch.object(installer, "UNLOADABLE_LANGUAGES", frozenset({"go"}))
        with self.assertRaisesRegex(LookupError, "go"):
            self.install(unloadable="go")
        with known:
            self.install(unloadable="go")

    def test_pinned_version_matches_the_packages_the_images_install(self) -> None:
        groups = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
        pins = {item for group in groups.values() for item in group if item.startswith("tree-sitter-language-pack")}

        self.assertEqual(pins, {f"tree-sitter-language-pack=={installer.PACKAGE_VERSION}"})


class GrammarImageTests(unittest.TestCase):
    def test_images_install_what_code_indexing_would_otherwise_download(self) -> None:
        for name, stages in {"Dockerfile": ("python-ci-base", "production"), "Dockerfile.dev": (None,)}.items():
            path = ROOT / "docker" / name
            if not path.is_file():
                continue
            for stage in stages:
                with self.subTest(dockerfile=name, stage=stage):
                    text = path.read_text(encoding="utf-8")
                    if stage:
                        text = re.split(rf"^FROM \S+ AS {stage}$", text, flags=re.MULTILINE)[1].split("\nFROM ")[0]
                    self.assertIn("python /tmp/install_tree_sitter_grammars.py", text)
                    self.assertIn("ENV TIKTOKEN_CACHE_DIR=/opt/ragtime/tiktoken\n", text)
                    self.assertIn("RUN python -c \"import tiktoken; tiktoken.get_encoding('cl100k_base')\"", text)
                    self.assertIn("COPY docker/licenses/tree-sitter-grammars.txt /opt/ragtime/tree-sitter-language-pack/LICENSES.txt", text)

    def test_every_bundled_grammar_has_a_licence_entry(self) -> None:
        manifest = grammars.GRAMMAR_ROOT / f"v{installer.PACKAGE_VERSION}" / "manifest.json"
        if not manifest.is_file():
            self.skipTest("the grammars are installed only in the images")
        notices = (ROOT / "docker/licenses/tree-sitter-grammars.txt").read_text(encoding="utf-8")
        listed = set(re.findall(r"^- (\S+): https://", notices, flags=re.MULTILINE))

        self.assertEqual(set(json.loads(manifest.read_text(encoding="utf-8"))["languages"]) - listed, set())


if __name__ == "__main__":
    unittest.main()
