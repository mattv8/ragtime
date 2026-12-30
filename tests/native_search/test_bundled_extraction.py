"""Exercise the real grammar interface installed in server images."""

import json
import subprocess
import sys
import unittest
from importlib.metadata import version

from ragtime.indexer.grammars import GRAMMAR_ROOT

_SOURCE = (
    "// café\n"
    'import { adjust } from "./rates";\n'
    "export function coût(valeur: number): number {\n"
    "  const total = adjust(valeur);\n"
    "  return missing(total);\n"
    "}\n"
    "export class Service {\n"
    "  run(): number { return coût(1); }\n"
    "}\n"
)

# The native grammar registry is process-wide. Start cold, including when another
# test has already imported a parser or configured a non-product cache.
_EXTRACT = """
import json
import sys
from dataclasses import asdict

import tree_sitter_language_pack as pack

from ragtime.search.extraction import extract_chunks

results = [[asdict(chunk) for chunk in extract_chunks("ledger.ts", source)] for source in json.load(sys.stdin)]
assert not {"ragtime.search.local", "ragtime.search.inference", "onnxruntime", "tokenizers"}.intersection(sys.modules)
print(json.dumps([pack.cache_dir(), pack.downloaded_languages(), results]))
"""


@unittest.skipUnless(GRAMMAR_ROOT.exists(), "The tree-sitter grammar bundle is installed in server images")
class BundledExtractionTests(unittest.TestCase):
    def test_typescript_facts_and_fallback_from_the_installed_pack(self) -> None:
        bundle = GRAMMAR_ROOT / f"v{version('tree-sitter-language-pack')}"
        self.assertTrue((bundle / "manifest.json").is_file())
        self.assertTrue((bundle / "libs").is_dir())
        malformed = "export function missing( {"
        process = subprocess.run(
            [sys.executable, "-B", "-c", _EXTRACT],
            input=json.dumps([_SOURCE, "function simple() { return 1; }", "const fn = (n: number) => n + 1;", malformed]),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        cache, languages, (chunks, simple, arrow, broken) = json.loads(process.stdout)
        self.assertEqual(cache, str(bundle / "libs"))
        self.assertIn("typescript", languages)
        self.assertEqual({chunk["metadata"]["parser"] for chunk in chunks}, {"tree-sitter"})
        self.assertEqual([(chunk["start_line"], chunk["end_line"]) for chunk in chunks], [(1, 2), (3, 6), (7, 7), (8, 9)])
        facts = [chunk["metadata"]["structure"] for chunk in chunks]
        definitions = {item["qualified_name"]: item for group in facts for item in group["definitions"]}
        self.assertEqual(set(definitions), {"coût", "Service", "Service.run"})
        self.assertEqual(definitions["coût"]["signature"], "function coût(valeur: number): number")
        self.assertEqual(definitions["Service.run"]["signature"], "run(): number")
        self.assertEqual((definitions["coût"]["start_line"], definitions["coût"]["end_line"]), (3, 6))
        self.assertEqual(definitions["coût"]["start_byte"], _SOURCE.encode().index(b"function"))
        self.assertEqual(definitions["coût"]["end_byte"], _SOURCE.encode().index(b"\nexport class"))
        self.assertEqual(facts[0]["imports"][0]["source"], 'import { adjust } from "./rates";')
        self.assertEqual(facts[0]["imports"][0]["start_line"], 2)
        self.assertIn("export function coût", facts[1]["exports"][0]["name"])
        self.assertEqual(facts[1]["symbols"][0]["name"], "coût")
        self.assertFalse(any(group["references"] for group in facts))
        self.assertIn("missing", chunks[1]["identifiers"])
        self.assertEqual(simple[0]["metadata"]["structure"]["definitions"][0]["name"], "simple")
        anonymous = arrow[0]["metadata"]["structure"]["definitions"][0]
        self.assertFalse(anonymous.get("qualified_name"))
        self.assertIn("(n: number)", anonymous["signature"])
        self.assertNotIn("", arrow[0]["identifiers"])
        self.assertEqual((broken[0]["content"], broken[0]["metadata"]["fallback"]), (malformed, "parse_error"))
