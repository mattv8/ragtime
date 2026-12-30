"""The CUDA image only changes the distribution providing Magika's Python ORT API."""

import csv
import hashlib
import tempfile
import unittest
import zipfile
from base64 import urlsafe_b64encode
from importlib import import_module
from pathlib import Path
from unittest.mock import patch


class CudaMagikaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.builder = import_module("docker.scripts.build_cuda_magika")
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.original = self.directory / "magika-0.6.3-py3-none-any.whl"
        self.requirement = b"Requires-Dist: onnxruntime>=1.17.0; python_version > '3.9'\n"

    def fixture(self, requirement: bytes) -> None:
        metadata = b"Name: magika\nVersion: 0.6.3\nRequires-Dist: click>=8\n" + requirement + b"\nDescription\n"
        with zipfile.ZipFile(self.original, "w") as wheel:
            wheel.writestr("magika/model.onnx", b"unchanged model")
            wheel.writestr("magika/module.py", b"unchanged code")
            wheel.writestr("magika-0.6.3.dist-info/METADATA", metadata)
            wheel.writestr("magika-0.6.3.dist-info/LICENSE", b"fixture notice")
            wheel.writestr("magika-0.6.3.dist-info/RECORD", b"old")
        self.enterContext(patch.object(self.builder, "SOURCE_SHA256", hashlib.sha256(self.original.read_bytes()).hexdigest()))
        self.enterContext(patch.object(self.builder, "METADATA_SHA256", hashlib.sha256(metadata).hexdigest()))

    def test_only_linux_ort_requirement_and_local_version_change(self) -> None:
        self.fixture(self.requirement)
        first = self.builder.rebuild(self.original, self.directory / "one")
        second = self.builder.rebuild(self.original, self.directory / "two")
        self.assertEqual(first.read_bytes(), second.read_bytes())
        with zipfile.ZipFile(first) as wheel:
            dist = "magika-0.6.3+ragtime.cuda.dist-info"
            metadata = wheel.read(f"{dist}/METADATA")
            self.assertIn(b"Version: 0.6.3+ragtime.cuda\n", metadata)
            self.assertIn(b"Requires-Dist: onnxruntime-gpu==1.28.0;", metadata)
            self.assertIn(b"Requires-Dist: click>=8\n", metadata)
            self.assertNotIn(self.requirement, metadata)
            self.assertEqual(wheel.read("magika/model.onnx"), b"unchanged model")
            self.assertEqual(wheel.read("magika/module.py"), b"unchanged code")
            self.assertEqual(wheel.read(f"{dist}/LICENSE"), b"fixture notice")
            record = f"{dist}/RECORD"
            rows = list(csv.reader(wheel.read(record).decode().splitlines()))
            self.assertEqual({row[0] for row in rows}, set(wheel.namelist()))
            for name, digest, length in rows:
                if name == record:
                    self.assertEqual((digest, length), ("", ""))
                else:
                    data = wheel.read(name)
                    self.assertEqual(length, str(len(data)))
                    self.assertEqual(digest, "sha256=" + urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("="))

    def test_rejects_substituted_wheel_or_metadata(self) -> None:
        self.fixture(self.requirement)
        with patch.object(self.builder, "METADATA_SHA256", "a" * 64), self.assertRaises(ValueError):
            self.builder.rebuild(self.original, self.directory / "bad")
        self.original.write_bytes(self.original.read_bytes() + b"changed")
        with self.assertRaises(ValueError):
            self.builder.rebuild(self.original, self.directory / "bad")

    def test_refuses_missing_or_duplicate_upstream_requirement(self) -> None:
        for bad in (b"", self.requirement * 2):
            self.fixture(bad)
            with self.subTest(requirement=bad), self.assertRaises(ValueError):
                self.builder.rebuild(self.original, self.directory / "bad")
