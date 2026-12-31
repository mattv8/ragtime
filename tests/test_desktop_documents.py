from __future__ import annotations

import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest import mock
from zipfile import ZIP_DEFLATED, ZipFile

from docx import Document
from fastapi import HTTPException
from openpyxl import Workbook
from pypdf import PdfWriter
from pypdf.generic import ContentStream, DictionaryObject, NameObject

from ragtime.desktop_documents import document_text
from ragtime.desktop_folder_grants import FolderGrants, GrantError
from ragtime.indexer import chat_attachments


def _docx() -> bytes:
    output = BytesIO()
    document = Document()
    document.add_paragraph("Inventory")
    document.add_table(rows=1, cols=1).cell(0, 0).text = "Part 123"
    document.save(output)
    return output.getvalue()


def _pdf(pages: int = 1) -> bytes:
    writer = PdfWriter()
    font = DictionaryObject(
        {NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")}
    )
    for _ in range(pages):
        page = writer.add_blank_page(width=200, height=200)
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = ContentStream(None, writer)
        stream.set_data(b"BT /F1 12 Tf 10 100 Td (Part 456) Tj ET")
        page.replace_contents(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


class DesktopDocumentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.folder = self.root / "documents"
        self.folder.mkdir()
        self.grants = FolderGrants(self.root / "profile")
        self.grant = self.grants.grant(self.folder)

    def test_grant_extracts_word_paragraphs_and_tables(self) -> None:
        (self.folder / "inventory.DOCX").write_bytes(_docx())
        self.assertIn("inventory.DOCX", list(self.grants.paths(self.grant)))
        text = self.grants.read_text(self.grant, "inventory.DOCX")
        self.assertIn("Inventory", text)
        self.assertIn("Part 123", text)

    def test_utf8_preserves_whitespace_and_limits_output_by_bytes(self) -> None:
        for suffix in ("txt", "md", "csv", "json", "log"):
            self.assertEqual(document_text(f"sample.{suffix}", "  café\r\n".encode()), "  café\r\n")
        for invalid in (b"\xff", b"a\x00b", "é".encode() * (1024 * 1024 + 1)):
            with self.assertRaises(ValueError):
                document_text("invalid.txt", invalid)

    def test_spreadsheet_rejects_sparse_oversized_ranges(self) -> None:
        workbook = Workbook()
        workbook.worksheets[0]["A1048576"] = "end"
        output = BytesIO()
        workbook.save(output)
        with self.assertRaises(ValueError):
            document_text("large.xlsx", output.getvalue())

    def test_word_rejects_oversized_extracted_text(self) -> None:
        output = BytesIO()
        document = Document()
        document.add_paragraph("é" * 1024 * 1024)
        document.add_paragraph("extra")
        document.save(output)
        with self.assertRaises(ValueError):
            document_text("large.docx", output.getvalue())

    def test_spreadsheet_values_not_formulas(self) -> None:
        workbook = Workbook()
        workbook.worksheets[0].append(["Part", 123, "=123+456"])
        output = BytesIO()
        workbook.save(output)
        (self.folder / "parts.xlsx").write_bytes(output.getvalue())
        text = self.grants.read_text(self.grant, "parts.xlsx")
        self.assertIn("Part", text)
        self.assertIn("123", text)
        self.assertNotIn("456", text)

    def test_pdf_page_limit_and_malformed_documents(self) -> None:
        path = self.folder / "parts.pdf"
        path.write_bytes(_pdf())
        self.assertIn("Part 456", self.grants.read_text(self.grant, path.name))
        path.write_bytes(_pdf(101))
        with self.assertRaises(GrantError):
            self.grants.read_text(self.grant, path.name)
        for suffix in ("docx", "xlsx", "pdf"):
            path = self.folder / f"invalid.{suffix}"
            path.write_bytes(b"not a document")
            with self.assertRaises(GrantError):
                self.grants.read_text(self.grant, path.name)

    def test_unsafe_office_parts_rejected_even_when_unreferenced(self) -> None:
        for name, content in (
            (
                "word/_rels/other.xml.rels",
                b'<Relationships><Relationship TargetMode="External" Target="https://example.invalid" Id="rId1" Type="hyperlink"/></Relationships>',
            ),
            ("word/vbaProject.bin", b"macro"),
            ("../outside", b"invalid"),
            ("/absolute", b"invalid"),
            ("WORD/document.xml", b"duplicate"),
            ("word/media/large.bin", b"x" * (32 * 1024 * 1024)),
        ):
            with self.subTest(name=name):
                data = BytesIO(_docx())
                with ZipFile(data, "a", compression=ZIP_DEFLATED) as archive:
                    archive.writestr(name, content)
                (self.folder / "unsafe.docx").write_bytes(data.getvalue())
                with self.assertRaises(GrantError):
                    self.grants.read_text(self.grant, "unsafe.docx")

    async def test_chat_extracts_desktop_documents_and_limits_input(self) -> None:
        path = self.folder / "source.docx"
        path.write_bytes(_docx())
        with (
            mock.patch.object(chat_attachments, "desktop_launch", return_value=object()),
            mock.patch.object(chat_attachments, "CHAT_ATTACHMENT_DIR", self.folder),
        ):
            self.assertTrue(chat_attachments.is_supported_chat_attachment(path.name))
            self.assertFalse(chat_attachments.is_supported_chat_attachment("script.py"))
            chunks = await chat_attachments._extract_attachment_chunks({"attachment_id": "word"}, path)
            self.assertIn("Part 123", "".join(chunks))
            with mock.patch.object(chat_attachments, "CHAT_ATTACHMENT_MAX_FILE_SIZE", 10):
                with self.assertRaises(HTTPException) as error:
                    await chat_attachments._extract_attachment_chunks({"attachment_id": "large"}, path)
                self.assertEqual(error.exception.status_code, 413)
