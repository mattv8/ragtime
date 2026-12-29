"""The desktop counts tokens from its bundled word list only and leaves nothing in the shared temporary folder."""

import base64
import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from ragtime.core import tokenization


def _word_list(*pairs: bytes) -> bytes:
    """Every single byte, then the given byte pairs as further tokens."""
    tokens = [bytes([value]) for value in range(256)] + list(pairs)
    return b"".join(base64.b64encode(token) + b" %d\n" % rank for rank, token in enumerate(tokens))


class DesktopTokenizationTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.payload = Path(folder.name) / "payload"
        self.shared = Path(folder.name) / "shared"
        self.shared.mkdir()
        self.bundled = self.payload / "models" / "cl100k_base.tiktoken"
        self.bundled.parent.mkdir(parents=True)
        self.bundled.write_bytes(_word_list(b"ab"))
        environment = {key: value for key, value in os.environ.items() if key not in ("TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR")}
        for patcher in (
            mock.patch.dict(os.environ, environment, clear=True),
            mock.patch.object(tempfile, "tempdir", str(self.shared)),
            mock.patch.dict(tokenization._encoder_cache, clear=True),
            mock.patch.object(tokenization, "desktop_launch", return_value=SimpleNamespace(payload_root=self.payload)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_nothing_is_written_to_the_shared_folder(self) -> None:
        self.assertEqual(tokenization.count_tokens("abab"), 2)
        self.assertEqual(list(self.shared.iterdir()), [])

    def test_a_planted_copy_is_neither_used_nor_removed(self) -> None:
        for name in (None, "TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR"):
            with self.subTest(inherited=name):
                tokenization._encoder_cache.clear()
                os.environ.pop("TIKTOKEN_CACHE_DIR", None)
                cache = self.shared / (name or "data-gym-cache")
                cache.mkdir()
                if name:
                    os.environ[name] = str(cache)
                planted = cache / hashlib.sha1(str(self.bundled).encode()).hexdigest()
                planted.write_bytes(_word_list())
                self.assertEqual(tokenization.count_tokens("abab"), 2)
                self.assertEqual(list(cache.iterdir()), [planted])
                self.assertEqual(planted.read_bytes(), _word_list())

    def test_the_server_keeps_its_own_cache_setting(self) -> None:
        import tiktoken

        os.environ["TIKTOKEN_CACHE_DIR"] = "/server/cache"
        with mock.patch.object(tokenization, "desktop_launch", return_value=None), mock.patch.object(tiktoken, "get_encoding") as load:
            tokenization._get_tiktoken_encoder()
        load.assert_called_once_with("cl100k_base")
        self.assertEqual(os.environ["TIKTOKEN_CACHE_DIR"], "/server/cache")


if __name__ == "__main__":
    unittest.main()
