"""Offline desktop packaging input tests."""

import hashlib
import io
import json
import tempfile
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from desktop.packaging import inputs


class DesktopInputTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = root / "inputs"
        self.lock = root / "sources.json"
        self.source = {
            "url": "https://example.org/python.tar.gz",
            "sha256": hashlib.sha256(b"verified").hexdigest(),
        }
        self.write_lock()
        self.enterContext(patch.object(inputs, "SOURCES", self.lock))
        self.download = self.enterContext(patch.object(inputs, "urlopen"))
        self.download.return_value = io.BytesIO(b"verified")
        self.pause = self.enterContext(patch.object(inputs.time, "sleep"))

    def write_lock(self) -> None:
        lock = {"common": {}, "macos-arm64": {"python": self.source}}
        self.lock.write_text(json.dumps(lock), encoding="utf-8")

    def test_verified_cache_is_reused_but_corruption_is_repaired(self) -> None:
        files = inputs.acquire_inputs("macos-arm64", self.output)
        self.assertEqual(files["python"].read_bytes(), b"verified")
        self.assertEqual(inputs.acquire_inputs("macos-arm64", self.output), files)
        self.download.assert_called_once()
        files["python"].write_bytes(b"corrupt")
        self.download.return_value = io.BytesIO(b"verified")
        repaired = inputs.acquire_inputs("macos-arm64", self.output)
        self.assertEqual(repaired["python"].read_bytes(), b"verified")

    def test_bad_download_never_replaces_previous_file_or_leaves_partials(self) -> None:
        cached = inputs.acquire_inputs("macos-arm64", self.output)["python"]
        cached.write_bytes(b"previous")
        self.download.return_value = io.BytesIO(b"wrong")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            inputs.acquire_inputs("macos-arm64", self.output)
        self.assertEqual(cached.read_bytes(), b"previous")
        self.assertEqual(list(self.output.iterdir()), [cached])

    def refusal(self, status: int) -> HTTPError:
        error = HTTPError(self.source["url"], status, "refused", Message(), io.BytesIO())
        self.addCleanup(error.close)
        return error

    def test_busy_server_and_broken_connection_are_retried_a_limited_number_of_times(self) -> None:
        self.download.side_effect = [self.refusal(503), URLError("reset"), self.refusal(429), io.BytesIO(b"verified")]
        self.assertEqual(inputs.acquire_inputs("macos-arm64", self.output)["python"].read_bytes(), b"verified")
        self.assertEqual([call.args[0] for call in self.pause.call_args_list], [5, 10, 15])
        self.download.reset_mock()
        (self.output / "python.tar.gz").unlink()
        self.download.side_effect = [self.refusal(503) for _ in range(9)]
        with self.assertRaises(HTTPError):
            inputs.acquire_inputs("macos-arm64", self.output)
        self.assertEqual(self.download.call_count, 4)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_missing_or_wrong_files_fail_without_a_retry(self) -> None:
        for answer, error in ((self.refusal(404), HTTPError), (io.BytesIO(b"wrong"), ValueError)):
            self.download.reset_mock()
            self.download.side_effect = [answer]
            with self.subTest(error=error), self.assertRaises(error):
                inputs.acquire_inputs("macos-arm64", self.output)
            self.download.assert_called_once()

    def test_invalid_pin_rejected_before_download(self) -> None:
        self.source["sha256"] = "bad"
        self.write_lock()
        with self.assertRaises(ValueError):
            inputs.acquire_inputs("macos-arm64", self.output)
        self.download.assert_not_called()

    def test_common_is_not_a_target(self) -> None:
        with self.assertRaises(ValueError):
            inputs.acquire_inputs("common", self.output)
        self.download.assert_not_called()

    def test_identifies_anonymous_packager_to_upstream(self) -> None:
        inputs.acquire_inputs("macos-arm64", self.output)
        request = self.download.call_args.args[0]
        self.assertEqual(request.full_url, self.source["url"])
        self.assertIn("Ragtime", request.get_header("User-agent", ""))
        self.assertIsNone(request.get_header("Authorization"))


class DesktopLockTests(unittest.TestCase):
    def test_all_platforms_have_complete_pins(self) -> None:
        lock = json.loads(inputs.SOURCES.read_text(encoding="utf-8"))
        common = lock["common"]
        self.assertEqual(set(common), {"pgvector", "model", "tokenizer", "model_license", "cl100k_base"})
        self.assertEqual(common["model"]["version"], common["tokenizer"]["version"])
        for target in ("macos-arm64", "linux-x64", "windows-x64"):
            self.assertEqual(set(lock[target]), {"python", "postgres", "schema_engine"})
            for source in (common | lock[target]).values():
                self.assertRegex(source["sha256"], r"^[a-f0-9]{64}$")
                self.assertTrue(source["version"])
                self.assertTrue(source["url"].startswith("https://"))
                self.assertTrue(source["license"].startswith("https://"))
