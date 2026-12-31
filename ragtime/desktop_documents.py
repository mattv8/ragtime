"""Offline desktop extraction from already-authorized bytes, never from a path."""

from __future__ import annotations

import stat
from collections.abc import Iterable, Iterator
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from lxml import etree

DESKTOP_SUFFIXES = frozenset({".txt", ".md", ".csv", ".json", ".log", ".pdf", ".docx", ".xlsx"})
_MAX_TEXT_BYTES = 2 * 1024 * 1024
_MAX_PARTS = 5000
_MAX_EXPANDED_BYTES = 32 * 1024 * 1024
_MAX_PAGES = 100
_MAX_CELLS = 250_000
_MAX_COLUMNS = 4096
_MACRO_MARKERS = ("vbaproject", "vbadata", "macroenabled", "macrosheet")


def _check_relationships(root: etree._Element, name: str, parts: set[str]) -> None:
    ids: set[str] = set()
    for link in root:
        target = link.get("Target", "")
        link_id = link.get("Id", "")
        kind = link.get("Type", "").lower()
        if (
            not link_id
            or link_id in ids
            or not kind
            or any(marker in kind for marker in _MACRO_MARKERS)
            or link.get("TargetMode", "Internal") != "Internal"
            or not target
            or target.startswith("//")
            or target.strip() != target
            or any(char in target for char in "\\:%?#")
        ):
            raise ValueError("Unsafe Office relationship")
        ids.add(link_id)
        # OPC permits package-root targets and parent references within the package.
        base = [] if target.startswith("/") else list(PurePosixPath(name).parent.parent.parts)
        for component in target.removeprefix("/").split("/"):
            if component == ".." and base:
                base.pop()
            elif component in {"", ".", ".."}:
                raise ValueError("Invalid Office relationship target")
            else:
                base.append(component)
        if "/".join(base) not in parts:
            raise ValueError("Missing Office relationship target")


def _preflight_office(data: bytes) -> None:
    with ZipFile(BytesIO(data)) as archive:
        entries = archive.infolist()
        if len(entries) > _MAX_PARTS or sum(entry.file_size for entry in entries) > _MAX_EXPANDED_BYTES:
            raise ValueError("Office archive exceeds extraction limits")
        parts = set(archive.namelist())
        seen: set[str] = set()
        for entry in entries:
            name = entry.filename
            key = name.removesuffix("/").casefold()
            if (
                key in seen
                or entry.orig_filename != name
                or any(component in {"", ".", ".."} for component in key.split("/"))
                or any(char in key for char in "\\:%?#")
                or any(marker in key for marker in _MACRO_MARKERS)
                or key.startswith("xl/externallinks/")
                or stat.S_ISLNK(entry.external_attr >> 16)
                or entry.flag_bits & 1
                or entry.compress_type not in {ZIP_STORED, ZIP_DEFLATED}
            ):
                raise ValueError("Unsafe Office archive part")
            seen.add(key)
        for name in parts:
            key = name.casefold()
            if not key.endswith((".rels", ".xml")):
                continue
            payload = archive.read(name)
            if b"<!DOCTYPE" in payload.replace(b"\x00", b""):
                raise ValueError("Office document types are not allowed")
            if key.endswith(".rels") or key == "[content_types].xml":
                root = etree.fromstring(payload, parser=etree.XMLParser(resolve_entities=False, no_network=True, remove_comments=True))
                if key.endswith(".rels"):
                    _check_relationships(root, name, parts)
                elif any(marker in child.get("ContentType", "").lower() for child in root for marker in _MACRO_MARKERS):
                    raise ValueError("Office macros are not allowed")


def _word_lines(data: bytes) -> Iterator[Iterable[str]]:
    from docx import Document  # inline-import: keep
    from docx.table import _Cell  # inline-import: keep
    from docx.text.paragraph import Paragraph  # inline-import: keep

    document = Document(BytesIO(data))
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            yield (block.text,)
        else:
            for row in block.rows:
                # Visit physical cells once; row.cells expands untrusted merge spans.
                yield (_Cell(cell, block).text for cell in row._tr.tc_lst)


def _sheet_lines(data: bytes) -> Iterator[Iterable[str]]:
    from openpyxl import load_workbook  # inline-import: keep

    workbook = load_workbook(BytesIO(data), read_only=True, data_only=True, keep_links=False)
    remaining = _MAX_CELLS
    try:
        for sheet in workbook.worksheets:
            rows, columns = sheet.max_row, sheet.max_column
            if not rows or not columns or columns > _MAX_COLUMNS or rows * columns > remaining:
                raise ValueError("Spreadsheet dimensions exceed extraction limits")
            remaining -= rows * columns
            for row in sheet.iter_rows(max_row=rows, max_col=columns, values_only=True):
                yield ("" if value is None else str(value) for value in row)
    finally:
        workbook.close()


def _pdf_lines(data: bytes) -> Iterator[Iterable[str]]:
    from pypdf import PdfReader  # inline-import: keep

    reader = PdfReader(BytesIO(data), strict=True)
    if reader.is_encrypted or not 1 <= len(reader.pages) <= _MAX_PAGES:
        raise ValueError("Encrypted or oversized PDF")
    for page in reader.pages:
        yield (page.extract_text(),)


def _bounded_text(lines: Iterator[Iterable[str]]) -> str:
    output = bytearray()
    for line in lines:
        separator = b"\n" if output else b""
        for cell in line:
            encoded = cell.encode("utf-8")
            if len(output) + len(separator) + len(encoded) > _MAX_TEXT_BYTES:
                raise ValueError("Document text exceeds extraction limit")
            output.extend(separator)
            output.extend(encoded)
            separator = b"\t"
    return output.decode("utf-8")


def document_text(filename: str, data: bytes) -> str:
    """Extract bounded text without resolving links, invoking OCR or evaluating formulas."""
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix not in DESKTOP_SUFFIXES:
        raise ValueError("Unsupported desktop document")
    try:
        if suffix == ".pdf":
            return _bounded_text(_pdf_lines(data))
        if suffix in {".docx", ".xlsx"}:
            _preflight_office(data)
            return _bounded_text(_word_lines(data) if suffix == ".docx" else _sheet_lines(data))
        if len(data) > _MAX_TEXT_BYTES or b"\x00" in data:
            raise ValueError("Invalid or oversized text")
        return data.decode("utf-8")
    except Exception as exc:
        # Parser libraries expose different exceptions for corrupt input.
        raise ValueError("Cannot extract desktop document") from exc
