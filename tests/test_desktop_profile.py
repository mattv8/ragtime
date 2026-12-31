import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def launch_fields(root: Path) -> dict[str, str | int]:
    return {
        "version": 1,
        "profile_root": str(root / "profile"),
        "payload_root": str(root / "payload"),
        "launch_token": "a" * 43,
        "encryption_key": "b" * 43,
        "database_secret": "c" * 43,
        "tls_cert": str(root / "profile" / "launch.crt"),
        "tls_key": str(root / "profile" / "launch.key"),
    }


class DesktopProfileTests(unittest.TestCase):
    def test_app_mounts_only_admitted_shared_routes_without_loading_workspace_service(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            code = """
import sys
from ragtime.core.profiles import read_launch_context, select_desktop_profile, set_desktop_database_url
context = read_launch_context(sys.stdin.buffer)
select_desktop_profile(context)
set_desktop_database_url("postgresql://fixture@127.0.0.1:8754/ragtime")
from ragtime.application import create_desktop_app
app = create_desktop_app(context, 8755)
routes = {(method.upper(), path) for path, methods in app.openapi()["paths"].items() for method in methods}
assert ("GET", "/desktop/profile") in routes
assert ("POST", "/indexes/conversations/{conversation_id}/messages/background") in routes
assert ("GET", "/indexes/tasks/{task_id}/stream") in routes
assert ("POST", "/indexes/tasks/{task_id}/cancel") in routes
for _, path in routes:
    assert not any(segment in path.removeprefix("/desktop/mcp/servers") for segment in ("share-links", "/v1", "/mcp", "/userspace", "/members", "/login", "/mfa", "/workspaces")), path
for module in (
    "ragtime.userspace.service",
    "ragtime.userspace.runtime_service",
    "ragtime.main",
    "ragtime.mcp.server",
    "ragtime.remote_client.routes",
    "ragtime.indexer.chunking",
    "ragtime.indexer.code_extraction",
    "tree_sitter_language_pack",
    "chonkie",
):
    assert module not in sys.modules, module
"""
            result = subprocess.run(
                [sys.executable, "-B", "-c", code],
                cwd=root,
                env={**os.environ, "PYTHONPATH": str(ROOT)},
                input=json.dumps(launch_fields(root)) + "\n",
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_launch_requires_a_complete_supported_private_frame(self) -> None:
        from ragtime.core.profiles import read_launch_context

        with tempfile.TemporaryDirectory() as directory:
            fields = launch_fields(Path(directory))
            self.assertEqual(read_launch_context(io.BytesIO(json.dumps(fields).encode() + b"\n")).profile_root, Path(directory) / "profile")
            for change in (
                {"version": True},
                {"version": 2},
                {"launch_token": "weak"},
                {"payload_root": "relative"},
                {"database_secret": fields["encryption_key"]},
                {"tls_cert": str(Path(directory) / "outside.crt")},
                {"unexpected": "value"},
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    read_launch_context(io.BytesIO(json.dumps(fields | change).encode() + b"\n"))
            with self.assertRaises(ValueError):
                read_launch_context(io.BytesIO(json.dumps(fields).encode()))

    def test_desktop_settings_do_not_read_environment_or_persist_the_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".env").write_text("DEBUG_MODE=true\nAPI_KEY=fixture-dotenv\n", encoding="utf-8")
            code = """
import io
import sys
from ragtime.core.profiles import read_launch_context, select_desktop_profile, set_desktop_database_url
select_desktop_profile(read_launch_context(io.BytesIO(sys.stdin.buffer.readline())))
set_desktop_database_url("postgresql://fixture@127.0.0.1:8754/ragtime")
from ragtime.config import settings
from ragtime.core.encryption import encrypt_secret, decrypt_secret
assert settings.encryption_key == "b" * 43
assert not settings.api_key and not settings.debug_mode
assert settings.userspace_runtime_manager_url == ""
assert settings.database_url == "postgresql://fixture@127.0.0.1:8754/ragtime"
assert decrypt_secret(encrypt_secret("fixture-secret")) == "fixture-secret"
assert "ragtime.userspace.service" not in sys.modules
"""
            result = subprocess.run(
                [sys.executable, "-B", "-c", code],
                cwd=root,
                env={
                    **os.environ,
                    "PYTHONPATH": str(ROOT),
                    "INDEX_DATA_PATH": str(root / "untrusted"),
                    "OBJECT_STORAGE_KEY_EXPORT_PATH": str(root / "export"),
                    "DATABASE_URL": "postgresql://untrusted/",
                },
                input=json.dumps(launch_fields(root)) + "\n",
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((root / "untrusted").exists())
            self.assertFalse((root / "export").exists())
            self.assertFalse((root / "profile" / ".encryption_key").exists())

    def test_backup_module_does_not_load_settings_or_database_before_a_profile_is_selected(self) -> None:
        code = """
import sys
import ragtime.desktop_data
for module in ("ragtime.config.settings", "ragtime.core.database", "prisma"):
    assert module not in sys.modules, module
"""
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_launch_stops_before_settings_import(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = subprocess.run(
                [sys.executable, "-B", "-m", "ragtime.desktop"],
                cwd=root,
                env={**os.environ, "PYTHONPATH": str(ROOT), "INDEX_DATA_PATH": str(root / "untrusted")},
                input="",
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(json.loads(result.stdout), {"event": "error", "code": "launch_context"})
            self.assertFalse((root / "untrusted").exists())

    def test_desktop_identifier_parent_is_protected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            code = """
import sys
from pathlib import Path
from ragtime.core.profiles import read_launch_context, select_desktop_profile, set_desktop_database_url
context = read_launch_context(sys.stdin.buffer)
select_desktop_profile(context)
set_desktop_database_url("postgresql://fixture@127.0.0.1:8754/ragtime")
from ragtime.application import create_desktop_app
for name, protected in (("com.ragtime.desktop", True), ("com.ragtime.desktop.dev", True), ("unrelated-parent", False)):
    parent = Path(sys.argv[1]) / name
    app = create_desktop_app(context, 8755, original_root=parent / "profile")
    assert (parent.resolve() in app.state.protected_roots) is protected, name
"""
            result = subprocess.run(
                [sys.executable, "-B", "-c", code, str(root)],
                cwd=root,
                env={**os.environ, "PYTHONPATH": str(ROOT)},
                input=json.dumps(launch_fields(root)) + "\n",
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
