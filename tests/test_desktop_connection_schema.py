"""The recovery validator is usable before settings, routing or database imports."""

import base64
import hashlib
import json
import os
import secrets
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cryptography.fernet import Fernet


def _envelope(key: str, fields: dict) -> str:
    cipher = Fernet(base64.urlsafe_b64encode(hashlib.sha256(key.encode()).digest()))
    return "enc::" + cipher.encrypt(json.dumps(fields).encode()).decode()


class ConnectionSchemaTests(unittest.TestCase):
    def test_early_import_and_validation_have_no_profile_or_settings_side_effects(self) -> None:
        script = Path(__file__).resolve()
        flags = ["-I"] if sys.flags.isolated else []
        env = None if sys.flags.isolated else {**os.environ, "PYTHONPATH": str(script.parents[1])}
        result = subprocess.run([sys.executable, *flags, "-B", str(script)], env=env, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_corrupt_plaintext_unknown_or_wrong_key_store_is_never_accepted_or_modified(self) -> None:
        from ragtime.desktop_connection_schema import validate_connection_store

        key = secrets.token_urlsafe(32)
        row = {"name": "fixture", "kind": "http", "host": "fixture.invalid", "port": 443, "password": "fixture-secret"}
        good = _envelope(key, row)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "connections.json"
            for data in (
                b"",
                b"{",
                b"[]",
                b"null",
                b'{"a":"fixture-secret"}',
                b'{"a":"enc::corrupted"}',
                json.dumps({"a": _envelope(key, row | {"kind": "write"})}).encode(),
                json.dumps({"a": _envelope(secrets.token_urlsafe(32), row)}).encode(),
                f'{{"a":"{good}","a":"{good}"}}'.encode(),
            ):
                path.write_bytes(data)
                with self.assertRaises(ValueError) as error:
                    validate_connection_store(path, key)
                self.assertNotIn("fixture-secret", str(error.exception))
                self.assertEqual(path.read_bytes(), data)
            path.write_text(json.dumps({"fixture": good}))
            with self.assertRaises(ValueError):
                validate_connection_store(path, None)
            validate_connection_store(path, key)
            path.write_text("{}")
            validate_connection_store(path, key)


if __name__ == "__main__":
    from ragtime.desktop_connection_schema import validate_connection_store

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "connections.json"
        key = secrets.token_urlsafe(32)
        path.write_text(json.dumps({"fixture": _envelope(key, {"name": "fixture", "kind": "http", "host": "fixture.invalid", "port": 443})}))
        validate_connection_store(path, key)
        assert list(root.iterdir()) == [path]
        assert not {"ragtime.config.settings", "ragtime.application", "ragtime.core.database", "ragtime.core.encryption", "prisma"} & sys.modules.keys()
