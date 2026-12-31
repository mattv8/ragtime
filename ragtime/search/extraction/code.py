"""Static source facts. No source execution, import resolution or grammar downloads.

Python uses the host AST. Only bare calls to uniquely bound top-level functions
and classes get targets; dynamic dispatch and cross-file links are not inferred.
Other languages use the installed language pack's structure, imports and exports
when a local grammar exists. Their signatures are bounded UTF-8 previews.
"""

import ast
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any

_LANGUAGES = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".cpp": "cpp",
    ".cs": "csharp",
    ".php": "php",
    ".rb": "ruby",
}
CODE_EXTENSIONS: frozenset[str] = frozenset(_LANGUAGES)
_MAX_SIGNATURE = 512
_MAX_PARSE_BYTES = 512 * 1024
_MAX_PUNCTUATION = 32_768
_MAX_NESTING = 128
_MAX_FACTS = 16_384
_Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


class _ComplexityLimit(Exception):
    pass


@dataclass
class SourceFacts:
    language: str
    parser: str = "text"
    fallback: str = ""
    by_category: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    count: int = 0

    def add(self, category: str, start: int, end: int | None, **details: Any) -> None:
        if self.count >= _MAX_FACTS or any(isinstance(value, str) and len(value) > _MAX_SIGNATURE for value in details.values()):
            raise _ComplexityLimit
        self.by_category[category].append({"start_line": start, "end_line": end or start, **details})
        self.count += 1


class _PythonFacts(ast.NodeVisitor):
    def __init__(self, source: bytes):
        self.source = source
        self.line_starts = [0, *(match.end() for match in re.finditer(b"\n", source))]
        self.facts = SourceFacts("python", "ast")
        self.parents: list[str] = []
        self.bindings: Counter[str] = Counter()
        self.calls: list[ast.Name] = []

    def _span(self, node: ast.stmt | ast.expr | ast.alias) -> dict[str, int]:
        end = node.end_lineno or node.lineno
        return {
            "start": node.lineno,
            "end": end,
            "start_byte": self.line_starts[node.lineno - 1] + node.col_offset,
            "end_byte": self.line_starts[end - 1] + (node.end_col_offset or 0),
        }

    def _signature(self, node: _Definition) -> str:
        first: ast.stmt | ast.expr = node.body[0]
        if isinstance(first, _Definition) and first.decorator_list:
            first = first.decorator_list[0]
        start = self._span(node)["start_byte"]
        stop = self._span(first)["start_byte"]
        return self.source[start : min(stop, start + _MAX_SIGNATURE)].decode(errors="ignore").rstrip(" \r\n\t@")

    def _definition(self, node: _Definition) -> None:
        self.bindings[node.name] += 1
        self.parents.append(node.name)
        self.facts.add(
            "definitions",
            **self._span(node),
            name=node.name,
            qualified_name=".".join(self.parents),
            kind="class" if isinstance(node, ast.ClassDef) else "function",
            signature=self._signature(node),
        )
        self.generic_visit(node)
        self.parents.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _definition

    def visit_Import(self, node: ast.Import | ast.ImportFrom) -> None:
        for alias in node.names:
            module = "." * node.level + (node.module or "") if isinstance(node, ast.ImportFrom) else alias.name
            name = alias.asname or alias.name.split(".")[0]
            self.bindings[name] += 1
            self.facts.add("imports", **self._span(alias), module=module, name=name, imported=alias.name)

    visit_ImportFrom = visit_Import

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.bindings[node.id] += 1
        if isinstance(node.ctx, ast.Store):
            self.facts.add("symbols", **self._span(node), name=node.id, kind="variable")

    def visit_ExceptHandler(self, node: ast.ExceptHandler | ast.MatchAs | ast.MatchStar | ast.MatchMapping) -> None:
        name = node.rest if isinstance(node, ast.MatchMapping) else node.name
        if name:
            self.bindings[name] += 1
        self.generic_visit(node)

    visit_MatchAs = visit_MatchStar = visit_MatchMapping = visit_ExceptHandler

    def visit_arg(self, node: ast.arg) -> None:
        self.bindings[node.arg] += 1

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            self.calls.append(node.func)
        self.generic_visit(node)

    def extract(self, tree: ast.Module) -> SourceFacts:
        self.visit(tree)
        targets = {node.name: node.lineno for node in tree.body if isinstance(node, _Definition) and self.bindings[node.name] == 1}
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets):
                if isinstance(node.value, (ast.List, ast.Tuple)):
                    for item in node.value.elts:
                        if isinstance(item, ast.Constant) and isinstance(item.value, str):
                            self.facts.add("exports", **self._span(item), name=item.value)
        if "*" not in self.bindings:
            for call in self.calls:
                if call.id in targets:
                    self.facts.add("references", **self._span(call), name=call.id, target_line=targets[call.id])
        return self.facts


def _pack_span(item: dict[str, Any]) -> dict[str, int]:
    # The 1.6.2 extension serializes zero-based *_line, unlike its *_row type stubs.
    span = item["span"]
    first = span["start_line"] + 1
    last = span["end_line"] + (span.get("end_column") != 0)
    return {"start": first, "end": max(first, last), "start_byte": span["start_byte"], "end_byte": span["end_byte"]}


def _declarations(facts: SourceFacts, source: bytes, items: list[dict[str, Any]], parent: str = "") -> None:
    for item in items:
        span = _pack_span(item)
        start = span["start_byte"]
        body = item.get("body_span", {}).get("start_byte", span["end_byte"])
        signature = source[start : min(body, start + _MAX_SIGNATURE)].decode(errors="ignore").strip()
        details = {"kind": item["kind"], "signature": signature}
        name = item.get("name")
        if name:
            details["name"] = name
            details["qualified_name"] = f"{parent}.{name}" if parent else name
        facts.add("definitions", **span, **details)
        if children := item.get("children"):
            _declarations(facts, source, children, details.get("qualified_name", ""))


def _tree_sitter(language: str, text: str, source: bytes) -> SourceFacts:
    try:
        pack = import_module("tree_sitter_language_pack")
        # Match the image bundle without importing ragtime.indexer (server models).
        bundle = Path("/opt/ragtime/tree-sitter-language-pack") / f"v{version('tree-sitter-language-pack')}"
        if (bundle / "manifest.json").is_file() and (bundle / "libs").is_dir():
            pack.configure(cache_dir=str(bundle / "libs"))
        manifest = Path(pack.cache_dir()).parent / "manifest.json"
        if not manifest.is_file() or language not in pack.downloaded_languages():
            return SourceFacts(language, fallback="grammar_unavailable")
        config = pack.ProcessConfig(language, comments=False, docstrings=False, diagnostics=False)
        result = pack.process(text, config)
    except (ImportError, OSError, RuntimeError, ValueError):
        return SourceFacts(language, fallback="grammar_unavailable")
    if result.get("metrics", {}).get("error_count"):
        return SourceFacts(language, fallback="parse_error")
    facts = SourceFacts(language, "tree-sitter")
    try:
        # The native pack omits empty categories and returns source clauses, not resolved bindings.
        _declarations(facts, source, result.get("structure", []))
        for item in result.get("imports", ()):
            facts.add("imports", **_pack_span(item), source=item["source"][:_MAX_SIGNATURE], is_wildcard=item.get("is_wildcard", False))
        for category in ("exports", "symbols"):
            for item in result.get(category, ()):
                facts.add(category, **_pack_span(item), name=item["name"][:_MAX_SIGNATURE], kind=item["kind"])
    except (KeyError, TypeError, RecursionError):
        return SourceFacts(language, fallback="parse_error")
    return facts


def _check_complexity(source: bytes) -> None:
    # Conservative lexical preflight, including punctuation in strings and comments.
    depth = 0
    for count, match in enumerate(re.finditer(rb"[^\w\s\x80-\xff]", source), 1):
        if match[0] in b"([{":
            depth += 1
        elif match[0] in b")]}":
            depth = max(0, depth - 1)
        if count > _MAX_PUNCTUATION or depth > _MAX_NESTING:
            raise _ComplexityLimit


def source_facts(path: str, text: str) -> SourceFacts:
    language = _LANGUAGES.get(Path(path).suffix.lower())
    if not language:
        return SourceFacts("text")
    if len(text) > _MAX_PARSE_BYTES or len(source := text.encode()) > _MAX_PARSE_BYTES:
        return SourceFacts(language, fallback="size_limit")
    try:
        _check_complexity(source)
        if language == "python":
            facts = _PythonFacts(source).extract(ast.parse(text))
        else:
            facts = _tree_sitter(language, text, source)
        for entries in facts.by_category.values():
            entries.sort(key=lambda item: item["start_byte"])
        return facts
    except _ComplexityLimit:
        return SourceFacts(language, fallback="complexity_limit")
    except (SyntaxError, ValueError, RecursionError):
        return SourceFacts(language, fallback="parse_error")
