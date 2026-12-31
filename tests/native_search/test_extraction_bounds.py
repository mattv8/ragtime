import json
import unittest
from unittest.mock import patch

from ragtime.search.extraction import extract_chunks


def _serialized_bytes(path: str, source: str) -> int:
    chunks = extract_chunks(path, source, chunk_size=128, chunk_overlap=0)
    return sum(len(json.dumps((chunk.content, chunk.metadata), ensure_ascii=False).encode()) for chunk in chunks)


class ExtractionBoundsTests(unittest.TestCase):
    def test_size_and_complexity_limits_keep_searchable_text_without_parsing(self) -> None:
        for path in ("dense.py", "dense.ts"):
            for source, reason in (("#" + "界" * 180_000, "size_limit"), ("(" * 512 + "value" + ")" * 512, "complexity_limit")):
                with (
                    self.subTest(path=path, reason=reason),
                    patch("ast.parse", side_effect=AssertionError("unexpected AST parse")),
                    patch("ragtime.search.extraction.code.import_module", side_effect=AssertionError("unexpected grammar import")),
                ):
                    chunks = extract_chunks(path, source, chunk_overlap=0)
                    self.assertEqual({chunk.metadata.get("fallback") for chunk in chunks}, {reason})
                    self.assertEqual("".join(chunk.content for chunk in chunks), source)

    def test_overlap_includes_only_symbols_starting_in_the_cited_bytes(self) -> None:
        source = "甲乙=1;foo=2;bar=3;baz=4;"
        chunks = extract_chunks("shared.py", source, chunk_size=12, chunk_overlap=4)
        self.assertEqual(len(chunks), 3)
        data = source.encode()
        for chunk in chunks:
            start, end = chunk.metadata["start_byte"], chunk.metadata["end_byte"]
            self.assertEqual(data[start:end].decode(), chunk.content)
            expected = [name for name in ("甲乙", "foo", "bar", "baz") if start <= data.index(name.encode()) < end]
            self.assertEqual([symbol["name"] for symbol in chunk.metadata["structure"]["symbols"]], expected)

    def test_metadata_budget_keeps_primary_declaration_before_incidental_symbols(self) -> None:
        source = "def main(): " + "".join(f"x{i:04}=1;" for i in range(1024))
        chunk = extract_chunks("dense.py", source, chunk_size=len(source))[0]
        self.assertEqual(chunk.content, source)
        self.assertEqual(chunk.metadata["structure"]["definitions"][0]["name"], "main")
        self.assertIn("main", chunk.identifiers)
        self.assertLess(len(json.dumps(chunk.metadata).encode()), 64 * 1024)
        self.assertTrue(chunk.metadata.get("truncated"))

    def test_call_and_definition_keep_exact_byte_spans_across_crlf(self) -> None:
        source = "# café\r\ndef ping(): pass\r\n甲乙丙丁=10;ping();"
        chunks = extract_chunks("calls.py", source, chunk_size=8, chunk_overlap=0)
        data = source.encode()
        definitions = [item for chunk in chunks for item in chunk.metadata["structure"]["definitions"]]
        calls = [(chunk, item) for chunk in chunks for item in chunk.metadata["structure"]["references"]]
        self.assertEqual(len(definitions), 1)
        self.assertEqual(len(calls), 1)
        declaration = definitions[0]
        self.assertEqual(data[declaration["start_byte"] : declaration["end_byte"]], b"def ping(): pass")
        chunk, call = calls[0]
        self.assertEqual((chunk.start_line, call["target_line"]), (3, 2))
        self.assertIn("ping", chunk.content)
        self.assertEqual(data[call["start_byte"] : call["end_byte"]], b"ping")
        for chunk in chunks:
            self.assertEqual(data[chunk.metadata["start_byte"] : chunk.metadata["end_byte"]].decode(), chunk.content)

    def test_semicolon_line_assignments_appear_once_in_their_own_windows(self) -> None:
        source = "".join(f"x{i:04}=1;" for i in range(256))
        chunks = extract_chunks("dense.py", source, chunk_size=128, chunk_overlap=0)
        self.assertEqual(sum(len(chunk.metadata["structure"]["symbols"]) for chunk in chunks), 256)
        for chunk in chunks:
            self.assertEqual((chunk.start_line, chunk.end_line), (1, 1))
            for symbol in chunk.metadata["structure"]["symbols"]:
                self.assertIn(symbol["name"], chunk.content)

    def test_utf8_byte_columns_map_to_character_windows_after_crlf(self) -> None:
        source = "# café\r\n甲乙丙丁=10;name=10;tail=10;"
        chunks = extract_chunks("unicode.py", source, chunk_size=8, chunk_overlap=0)
        names = [[symbol["name"] for symbol in chunk.metadata["structure"]["symbols"]] for chunk in chunks]
        self.assertEqual(names, [[], ["甲乙丙丁"], ["name"], ["tail"]])
        self.assertEqual([(chunk.start_line, chunk.end_line) for chunk in chunks], [(1, 1), (2, 2), (2, 2), (2, 2)])

    def test_long_heading_is_searchable_without_repeating_the_whole_title(self) -> None:
        source = "# " + "界" * 4096 + "\nbody_marker"
        chunks = extract_chunks("guide.md", source, chunk_size=128, chunk_overlap=0)
        self.assertEqual(sum(chunk.content.count("界") for chunk in chunks), 4096)
        self.assertIn("body_marker", chunks[-1].content)
        self.assertLessEqual(max(len(chunk.metadata["structure"].get("heading", "")) for chunk in chunks), 512)

    def test_doubling_dense_source_does_not_quadruple_serialized_output(self) -> None:
        for path, source in (("dense.py", "x=1;" * 256), ("guide.md", "# " + "界" * 2048)):
            with self.subTest(path=path):
                small = _serialized_bytes(path, source)
                large = _serialized_bytes(path, source + source)
                self.assertGreater(small, 0)
                # Allow some variation at the last chunk boundary.
                self.assertLessEqual(large, 2.5 * small)
