"""Offline native extraction. Chunk sizes and overlap are measured in characters.

Prefer declaration and Markdown ATX heading boundaries; split larger sections
at paragraphs, lines, then character windows. Overlap stays within a section.
Line spans are inclusive and one-based; UTF-8 byte spans are zero-based and
end-exclusive. Facts belong to windows containing their start byte. If limits
are exceeded, metadata reports truncation or a lexical fallback reason.
Filename and plaintext checks are heuristic exclusions, not a substitute for
the caller's file access policy.
"""

import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from operator import itemgetter
from typing import Any

from ragtime.search.extraction.code import CODE_EXTENSIONS, SourceFacts, source_facts

__all__ = ["CODE_EXTENSIONS", "ExtractedChunk", "extract_chunks", "is_excluded_path", "is_excluded_content"]

_SENSITIVE_NAME = re.compile(r"(?:^|[._ -])(?:credentials?|passwords?|secrets?|id_(?:rsa|dsa|ed25519|ecdsa)|tokens?|api[_-]?keys?)(?:[._ -]|$)", re.I)
_SENSITIVE_CONTENT = re.compile(
    r"""-----BEGIN (?:\w+ )*PRIVATE KEY-----|(?:password|api[_-]?key|token|secret|private[_-]?key)["']?\s*[:=]\s*\S""",
    re.I,
)
_EXCLUDED = {".git", ".ssh", ".aws", ".gnupg", ".kube", ".netrc", ".npmrc", ".pypirc", ".encryption_key", ".git-credentials", ".data"}
_KEY_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".keystore", ".jks", ".ppk")
_HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+([^\r\n]+)", re.MULTILINE)
_IDENTIFIER = re.compile(r"[^\W\d]\w*")
_MAX_HEADING = 256
_MAX_WINDOW_FACTS = 128
_MAX_FACT_TEXT = 4096
_MAX_IDENTIFIERS = 256
_MAX_IDENTIFIER_LENGTH = 512
_MAX_IDENTIFIER_TEXT = 4096


def is_excluded_path(path: str) -> bool:
    for part in path.replace("\\", "/").casefold().split("/"):
        if part in _EXCLUDED or part.startswith(".env") or part.endswith(_KEY_SUFFIXES) or _SENSITIVE_NAME.search(part):
            return True
    return False


def is_excluded_content(text: str) -> bool:
    return "\x00" in text or bool(_SENSITIVE_CONTENT.search(text))


@dataclass(frozen=True)
class ExtractedChunk:
    content: str
    start_line: int
    end_line: int
    identifiers: tuple[str, ...]
    metadata: dict[str, Any]


def _windows(section: str, size: int, overlap: int) -> Iterator[tuple[int, int]]:
    start = 0
    while start < len(section):
        end = min(start + size, len(section))
        if end < len(section):
            floor = start + max(overlap + size // 4, size // 2)
            boundary = section.rfind("\n\n", floor, end)
            if boundary < 0:
                boundary = section.rfind("\n", floor, end)
            if boundary >= 0:
                end = boundary + 1
        yield start, end
        if end == len(section):
            break
        start = end - overlap


def _structure(facts: SourceFacts, start_byte: int, end_byte: int) -> tuple[dict[str, Any], bool]:
    # Keep declarations and resolved references ahead of incidental names.
    structure: dict[str, Any] = {"definitions": [], "references": [], "imports": [], "exports": [], "symbols": []}
    remaining = _MAX_WINDOW_FACTS
    text_budget = _MAX_FACT_TEXT
    for category in structure:
        entries = facts.by_category.get(category)
        if not entries:
            continue
        first = bisect_left(entries, start_byte, key=itemgetter("start_byte"))
        for index in range(first, len(entries)):
            item = entries[index]
            if item["start_byte"] >= end_byte:
                break
            text_budget -= sum(len(value) for value in item.values() if isinstance(value, str))
            if not remaining or text_budget < 0:
                return structure, True
            structure[category].append(item)
            remaining -= 1
    return structure, False


def _identifiers(content: str, definitions: list[dict[str, Any]]) -> tuple[tuple[str, ...], bool]:
    identifiers: dict[str, None] = {}
    remaining = _MAX_IDENTIFIER_TEXT
    for definition in definitions:
        for key in ("name", "qualified_name"):
            if (name := definition.get(key)) and name not in identifiers:
                identifiers[name] = None
                remaining -= len(name)
    truncated = False
    for match in _IDENTIFIER.finditer(content):
        if len(identifiers) >= _MAX_IDENTIFIERS or remaining <= 0:
            return tuple(identifiers), True
        name = match[0]
        if name in identifiers:
            continue
        if len(name) > min(remaining, _MAX_IDENTIFIER_LENGTH):
            truncated = True
            continue
        identifiers[name] = None
        remaining -= len(name)
    return tuple(identifiers), truncated


def extract_chunks(path: str, text: str, *, chunk_size: int = 1200, chunk_overlap: int = 100) -> list[ExtractedChunk]:
    """Return searchable plaintext and local structure, without loading a model."""
    if is_excluded_path(path) or is_excluded_content(text) or not text.strip():
        return []
    if chunk_size < 1 or chunk_overlap < 0:
        raise ValueError("chunk_size must be positive and chunk_overlap nonnegative")
    overlap = min(chunk_overlap, chunk_size // 2)
    text = re.sub(r"\r(?!\n)", "\n", text)
    facts = source_facts(path, text)
    starts = [0, *(match.end() for match in re.finditer("\n", text))]
    headings: dict[int, str] = {}
    boundaries = {0, len(text)}
    if facts.parser == "text":
        for match in _HEADING.finditer(text):
            start, end = match.span(1)
            headings[match.start()] = text[start : min(end, start + _MAX_HEADING + 1)].strip()
        boundaries.update(headings)
    else:
        boundaries.update(starts[item["start_line"] - 1] for item in facts.by_category.get("definitions", []))
    offsets = sorted(boundaries)
    chunks = []
    cursor = byte_offset = 0
    for offset, stop in zip(offsets, offsets[1:]):
        section = text[offset:stop].rstrip()
        for start, end in _windows(section, chunk_size, overlap):
            content = section[start:end].rstrip()
            if not content:
                continue
            first = bisect_right(starts, offset + start)
            last = bisect_right(starts, offset + start + len(content) - 1)
            # Advance only over new characters, not the entire prefix of a long line.
            byte_offset += len(text[cursor : offset + start].encode())
            cursor = offset + start
            end_byte = byte_offset + len(content.encode())
            structure, limited = _structure(facts, byte_offset, end_byte)
            heading = headings.get(offset, "")
            if heading:
                structure["heading"] = heading[:_MAX_HEADING]
            identifiers, clipped = _identifiers(content, structure["definitions"])
            metadata = {
                "language": facts.language,
                "parser": facts.parser,
                "structure": structure,
                "start_line": first,
                "end_line": last,
                "start_byte": byte_offset,
                "end_byte": end_byte,
                "identifiers": list(identifiers),
            }
            if limited or clipped or len(heading) > _MAX_HEADING:
                metadata["truncated"] = True
            if facts.fallback:
                metadata["fallback"] = facts.fallback
            chunks.append(ExtractedChunk(content, first, last, identifiers, metadata))
    return chunks
