import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ragtime.search import extraction
from ragtime.search.extraction import extract_chunks, is_excluded_path


class ExtractionTests(unittest.TestCase):
    def test_desktop_extensions_and_record_metadata(self) -> None:
        self.assertIsInstance(extraction.CODE_EXTENSIONS, frozenset)
        self.assertTrue({".py", ".ts", ".tsx", ".js", ".go", ".rs"} <= extraction.CODE_EXTENSIONS)
        for suffix in extraction.CODE_EXTENSIONS:
            self.assertTrue(suffix.startswith(".") and suffix == suffix.lower())
            self.assertFalse(is_excluded_path(suffix))
        for path in ("readme.md", "main.py"):
            chunk = extract_chunks(path, "run()")[0]
            self.assertEqual(chunk.metadata["start_line"], 1)
            self.assertEqual(chunk.metadata["end_line"], 1)
            self.assertEqual(chunk.metadata["identifiers"], ["run"])

    def test_without_optional_dependencies_desktop_can_search_code_as_text(self) -> None:
        with patch.dict("sys.modules", {"tree_sitter_language_pack": None}):
            chunk = extract_chunks("src/main.ts", "function loadItem() {}")[0]
        self.assertEqual(chunk.metadata["fallback"], "grammar_unavailable")
        self.assertIn("loadItem", chunk.identifiers)

    def test_python_structure_keeps_multiline_signatures_and_local_targets(self) -> None:
        source = (
            "from util import scale as factor\n"
            "__all__ = ['Service']\n"
            "def café(\n    value: int,\n) -> int:\n    return factor(value)\n"
            "class Service:\n    def run(self):\n        return café(4)\n"
        )
        chunks = extract_chunks("src/sample.py", source)
        structures = [chunk.metadata["structure"] for chunk in chunks]
        json.dumps(structures)
        symbols = {item["name"]: item for structure in structures for item in structure["definitions"]}
        self.assertEqual((symbols["café"]["start_line"], symbols["café"]["end_line"]), (3, 6))
        self.assertIn("value: int", symbols["café"]["signature"])
        self.assertTrue(symbols["café"]["signature"].endswith("-> int:"))
        self.assertEqual(symbols["run"]["qualified_name"], "Service.run")
        self.assertEqual([item["name"] for structure in structures for item in structure["exports"]], ["Service"])
        self.assertEqual(structures[0]["imports"][0]["module"], "util")
        self.assertIn("factor", chunks[0].identifiers)
        references = [item for structure in structures for item in structure["references"]]
        self.assertEqual([(ref["name"], ref["start_line"], ref["target_line"]) for ref in references], [("café", 9, 3)])

    def test_shadowed_duplicate_and_attribute_calls_have_no_speculative_targets(self) -> None:
        source = "def f(): pass\ndef g(): pass\ndef g(): pass\ndef caller(f): return f(), g(), obj.g()\n"
        for chunk in extract_chunks("main.py", source):
            self.assertEqual(chunk.metadata["structure"]["references"], [])

    def test_pattern_capture_and_exception_handler_shadow_function_targets(self) -> None:
        source = "def f(): pass\ndef g(): pass\ntry: pass\nexcept Exception as f: f()\nmatch x:\n    case {'value': g}: g()\n"
        for chunk in extract_chunks("main.py", source):
            self.assertEqual(chunk.metadata["structure"]["references"], [])

    def test_variable_symbols_have_spans_and_carriage_return_lines_are_searchable(self) -> None:
        chunks = extract_chunks("main.py", "WIDTH: int = 8\rdef width():\r    return WIDTH\r")
        symbol = chunks[0].metadata["structure"]["symbols"][0]
        self.assertEqual((symbol["name"], symbol["start_line"], symbol["end_line"]), ("WIDTH", 1, 1))
        self.assertEqual((chunks[1].start_line, chunks[1].end_line), (2, 3))

    def test_code_boundaries_and_spans_are_local(self) -> None:
        source = "def first():\n    return 1\n\ndef second():\n    return 2\n"
        chunks = extract_chunks("main.py", source, chunk_size=38, chunk_overlap=0)
        self.assertEqual([(chunk.start_line, chunk.end_line) for chunk in chunks], [(1, 2), (4, 5)])
        self.assertEqual([chunk.metadata["structure"]["definitions"][0]["name"] for chunk in chunks], ["first", "second"])

    def test_unavailable_grammar_does_not_invoke_download_capable_parser(self) -> None:
        with patch("tree_sitter_language_pack.downloaded_languages", return_value=[]), patch("tree_sitter_language_pack.process") as process:
            chunk = extract_chunks("main.ts", "export function run() {}")[0]
        process.assert_not_called()
        self.assertEqual(chunk.metadata["fallback"], "grammar_unavailable")
        self.assertIn("run", chunk.identifiers)

    def test_incomplete_bundle_cannot_trigger_manifest_download(self) -> None:
        with (
            TemporaryDirectory() as directory,
            patch("tree_sitter_language_pack.cache_dir", return_value=str(Path(directory) / "libs")),
            patch("tree_sitter_language_pack.downloaded_languages", return_value=["typescript"]),
            patch("tree_sitter_language_pack.process", side_effect=RuntimeError) as process,
        ):
            chunk = extract_chunks("main.ts", "function read() {}")[0]
        process.assert_not_called()
        self.assertEqual(chunk.metadata["fallback"], "grammar_unavailable")

    def test_tree_sitter_byte_spans_preserve_unicode_and_export_context(self) -> None:
        source = "// é\nexport function run() { return 1; }"
        span = {"start_byte": 13, "end_byte": len(source.encode()), "start_line": 1, "end_line": 1}
        result = {
            "metrics": {"error_count": 0},
            "structure": [{"name": "run", "kind": "Function", "span": span, "body_span": {**span, "start_byte": 28}}],
            "exports": [{"name": "export function run() { return 1; }", "kind": "Named", "span": {**span, "start_byte": 6}}],
        }
        with (
            TemporaryDirectory() as directory,
            patch("tree_sitter_language_pack.cache_dir", return_value=str(Path(directory) / "libs")),
            patch("tree_sitter_language_pack.downloaded_languages", return_value=["typescript"]),
            patch("tree_sitter_language_pack.process", return_value=result),
        ):
            (Path(directory) / "manifest.json").write_text("{}")
            comment, chunk = extract_chunks("main.ts", source)
        self.assertEqual(comment.content, "// é")
        structure = chunk.metadata["structure"]
        self.assertEqual(structure["definitions"][0]["signature"], "function run()")
        self.assertEqual(structure["exports"][0]["start_line"], 2)
        self.assertIn("run", chunk.identifiers)

    def test_empty_pack_categories_and_nameless_declarations_preserve_spans_without_fake_identifiers(self) -> None:
        source = "const fn = (x: number) => x + 1;"
        span = {"start_byte": 11, "end_byte": 31, "start_line": 0, "end_line": 0}
        result = {"metrics": {"error_count": 0}, "structure": [{"kind": "Function", "span": span, "body_span": {**span, "start_byte": 26}}]}
        with (
            TemporaryDirectory() as directory,
            patch("tree_sitter_language_pack.cache_dir", return_value=str(Path(directory) / "libs")),
            patch("tree_sitter_language_pack.downloaded_languages", return_value=["typescript"]),
            patch("tree_sitter_language_pack.process", return_value=result),
        ):
            (Path(directory) / "manifest.json").write_text("{}")
            chunk = extract_chunks("fn.ts", source)[0]
        definition = chunk.metadata["structure"]["definitions"][0]
        self.assertEqual(definition["signature"], "(x: number) =>")
        self.assertFalse(definition.get("qualified_name"))
        self.assertEqual((definition["start_line"], definition["end_line"]), (1, 1))
        self.assertEqual(chunk.identifiers, ("const", "fn", "x", "number"))

    def test_structural_text_keeps_headings_paragraphs_and_exact_line_numbers(self) -> None:
        source = "# Intro\r\nHello\r\n\r\n## Next\r\nWorld\r\n"
        chunks = extract_chunks("guide.md", source)
        self.assertEqual([(chunk.content, chunk.start_line, chunk.end_line) for chunk in chunks], [("# Intro\r\nHello", 1, 2), ("## Next\r\nWorld", 4, 5)])
        self.assertEqual(chunks[1].metadata["structure"]["heading"], "Next")

    def test_long_lines_are_bounded_and_overlap_without_losing_the_tail(self) -> None:
        chunks = extract_chunks("unknown.xyz", "abcdefghijklm", chunk_size=6, chunk_overlap=2)
        self.assertEqual([chunk.content for chunk in chunks], ["abcdef", "efghij", "ijklm"])
        self.assertEqual([(chunk.start_line, chunk.end_line) for chunk in chunks], [(1, 1)] * 3)
        self.assertEqual(extract_chunks("empty.txt", " \n"), [])

    def test_invalid_syntax_reverts_to_searchable_plaintext(self) -> None:
        chunk = extract_chunks("broken.py", "def broken(")[0]
        self.assertEqual(chunk.metadata["fallback"], "parse_error")
        self.assertEqual(chunk.content, "def broken(")

    def test_excluded_content_never_enters_chunks_or_metadata(self) -> None:
        for path in (r"a\.env.local", "src/API-keys.txt", ".git/config", "id_ed25519", ".ssh/config", "keys/server.PEM", "private/secrets/config.ini"):
            with self.subTest(path=path):
                self.assertTrue(is_excluded_path(path))
                self.assertEqual(extract_chunks(path, "example"), [])
        self.assertFalse(is_excluded_path("src/environment.py"))
        for source in (
            "hello\x00world",
            "password: synthetic",
            'api_key = "fixture"',
            "-----BEGIN OPENSSH PRIVATE KEY-----",
            '{"token":"fixture"}',
            "secret=example",
        ):
            with self.subTest(source=source):
                self.assertEqual(extract_chunks("config.txt", source), [])
