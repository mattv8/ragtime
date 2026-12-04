import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.test_development_changesets import FakeWorkspace, _apply

SCRIPT = Path(__file__).resolve().parents[1] / "ragtime/userspace/templates/ragtime_mirror.py"


def sha(data):
    return hashlib.sha256(data).hexdigest()


class MirrorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.mirror = self.root / "mirror"
        self.export = self.root / "export.json"

    def run_cli(self, *args, success=True):
        result = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stderr)
        return result

    def unpack(self, files, complete=True, excluded=None, skipped=None, success=True):
        self.export.write_text(
            json.dumps(
                {
                    "workspace_id": "w",
                    "files": [{"path": p, "content": c, "sha256": sha(c.encode())} for p, c in files],
                    "complete": complete,
                    "excluded_prefixes": excluded or [],
                    "skipped": skipped or [],
                }
            )
        )
        self.run_cli("unpack", self.export, "--dir", self.mirror, success=success)

    def test_roundtrip_and_diff(self):
        self.unpack([("a.txt", "a\r\nb\r")])
        self.assertEqual((self.mirror / "a.txt").read_bytes(), b"a\r\nb\r")
        (self.mirror / "a.txt").write_bytes(b"new\r\n")
        (self.mirror / "new.py").write_text("x")
        out = self.root / "changes.json"
        result = self.run_cli("diff", "--dir", self.mirror, "--out", out, "--add", "new.py")
        changes = json.loads(out.read_bytes())["changes"]
        self.assertEqual([x["path"] for x in changes], ["a.txt", "new.py"])
        self.assertEqual(changes[0]["base_hash"], sha(b"a\r\nb\r"))
        self.assertIn(sha(out.read_bytes()), result.stdout)

    def test_bad_export_is_not_written(self):
        self.export.write_text(
            json.dumps(
                {"workspace_id": "w", "files": [{"path": "a", "content": "x", "sha256": "0" * 64}], "complete": True, "excluded_prefixes": [], "skipped": []}
            )
        )
        self.run_cli("unpack", self.export, "--dir", self.mirror, success=False)
        self.assertFalse(self.mirror.exists())

    def test_incomplete_does_not_infer_delete(self):
        self.unpack([("a.txt", "x")], complete=False)
        (self.mirror / "a.txt").unlink()
        out = self.root / "after.json"
        self.run_cli("diff", "--dir", self.mirror, "--out", out)
        self.assertEqual(json.loads(out.read_bytes())["changes"], [])

    def test_reconcile_preserves_edits(self):
        self.unpack([("a.txt", "x")])
        (self.mirror / "a.txt").write_text("y")
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "changes.json")
        result = self.root / "result.json"
        result.write_text(
            json.dumps(
                {
                    "workspace_id": "w",
                    "results": [{"path": "a.txt", "op": "write", "status": "applied", "content_hash": sha(b"y")}],
                    "touched": [{"path": "a.txt", "content_hash": sha(b"y")}],
                }
            )
        )
        self.run_cli("reconcile", "--dir", self.mirror, result)
        out = self.root / "after.json"
        self.run_cli("diff", "--dir", self.mirror, "--out", out)
        self.assertEqual(json.loads(out.read_bytes())["changes"], [])

    def test_reconcile_accepts_one_final_entrypoint_for_two_modules(self):
        self.unpack([("dashboard/main.ts", "old"), ("dashboard/a.tsx", "a"), ("dashboard/b.tsx", "b")])
        for name in ("a", "b"):
            (self.mirror / f"dashboard/{name}.tsx").write_text(name + "2")
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "changes.json")
        (self.mirror / "dashboard/main.ts").write_text("rewired")

        class RewiringWorkspace(FakeWorkspace):
            async def upsert_workspace_file(self, workspace_id, path, request, user_id, **kwargs):
                await super().upsert_workspace_file(workspace_id, path, request, user_id, **kwargs)
                self.files["dashboard/main.ts"] = "rewired"

        fake = RewiringWorkspace({"dashboard/main.ts": "old", "dashboard/a.tsx": "a", "dashboard/b.tsx": "b"})
        payload = json.loads((self.root / "changes.json").read_bytes())
        for change in payload["changes"]:
            change["artifact_type"] = "module_ts"
        result, _ = _apply(payload, fake, workspace_id="w")
        receipt = self.root / "result.json"
        receipt.write_text(json.dumps(result))
        self.run_cli("reconcile", "--dir", self.mirror, receipt)
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "after.json")
        self.assertEqual(json.loads((self.root / "after.json").read_bytes())["changes"], [])

    def test_aliases_and_symlinks_rejected(self):
        self.unpack([("A.txt", "x"), ("a.txt", "y")], success=False)
        self.assertFalse(self.mirror.exists())
        self.unpack([("a.txt", "x")])
        (self.mirror / "link").symlink_to(self.mirror / "a.txt")
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "changes.json", success=False)

    def test_exclusions_and_binary(self):
        self.unpack([("a.txt", "x"), (".ragtime/runtime-entrypoint.json", "{}")], excluded=["excluded"], skipped=[{"path": "skipped", "reason": "policy"}])
        for name in [".env", "excluded/a.txt", "skipped", "blob.bin"]:
            path = self.mirror / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x\x00")
        (self.mirror / "control.bin").write_bytes(b"\x01")
        (self.mirror / ".ragtime/runtime-entrypoint.json").write_text('{"x":1}')
        out = self.root / "changes.json"
        self.run_cli("diff", "--dir", self.mirror, "--out", out)
        self.assertEqual([c["path"] for c in json.loads(out.read_bytes())["changes"]], [".ragtime/runtime-entrypoint.json"])

    def test_unmatched_result_requires_refresh(self):
        self.unpack([("a.txt", "x")])
        (self.mirror / "a.txt").write_text("y")
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "changes.json")
        result = self.root / "result.json"
        result.write_text(json.dumps({"workspace_id": "w", "results": [], "touched": []}))
        self.run_cli("reconcile", "--dir", self.mirror, result, success=False)
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "changes.json", success=False)
        self.assertEqual((self.mirror / "a.txt").read_text(), "y")

    def test_diff_cannot_overwrite_mirror_file(self):
        self.unpack([("a.txt", "x")])
        self.run_cli("diff", "--dir", self.mirror, "--out", self.mirror / "a.txt", success=False)
        self.assertEqual((self.mirror / "a.txt").read_text(), "x")

    def test_delete_result_requires_explicit_null_touch_hash(self):
        self.unpack([("a.txt", "x")])
        (self.mirror / "a.txt").unlink()
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "changes.json")
        result = self.root / "result.json"
        result.write_text(
            json.dumps({"workspace_id": "w", "results": [{"path": "a.txt", "op": "delete", "status": "applied"}], "touched": [{"path": "a.txt"}]})
        )
        self.run_cli("reconcile", "--dir", self.mirror, result, success=False)

    def test_portable_paths_are_rejected(self):
        for path in ["C:/x", "CON.txt", "aux", "folder./x", "a ", "x:stream"]:
            with self.subTest(path=path):
                self.unpack([(path, "x")], success=False)
                self.assertFalse(self.mirror.exists())

    def test_new_files_need_explicit_add_and_complete_baseline(self):
        self.unpack([])
        (self.mirror / "new.txt").write_text("secret contents")
        out = self.root / "out"
        result = self.run_cli("diff", "--dir", self.mirror, "--out", out)
        self.assertIn("new.txt", result.stdout)
        self.assertNotIn("secret contents", out.read_text())
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "other", "--add", "new.txt")

    def test_existing_output_never_overwritten(self):
        self.unpack([])
        out = self.root / "out"
        out.write_text("important")
        self.run_cli("diff", "--dir", self.mirror, "--out", out, success=False)
        self.assertEqual(out.read_text(), "important")

    def test_incomplete_export_refuses_explicit_add(self):
        self.unpack([], complete=False)
        (self.mirror / "a.txt").write_text("x")
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "out", "--add", "a.txt", success=False)

    def test_tracked_non_utf8_fails(self):
        self.unpack([("a.txt", "x")])
        (self.mirror / "a.txt").write_bytes(b"\xff")
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "out", success=False)

    def test_managed_migration_text(self):
        self.unpack([(".ragtime/db/migrations/1.sql", "select 1;\r\n")])
        (self.mirror / ".ragtime/db/migrations/1.sql").write_bytes(b"select 2;\r\n")
        out = self.root / "out"
        self.run_cli("diff", "--dir", self.mirror, "--out", out)
        self.assertEqual(json.loads(out.read_bytes())["changes"][0]["content"], "select 2;\r\n")

    def test_hardlink_output_is_not_overwritten(self):
        self.unpack([("a.txt", "x")])
        out = self.root / "out"
        os.link(self.mirror / "a.txt", out)
        self.run_cli("diff", "--dir", self.mirror, "--out", out, success=False)
        self.assertEqual((self.mirror / "a.txt").read_text(), "x")

    def test_extra_touched_matching_local_and_later_edits(self):
        self.unpack([("a.txt", "x"), ("b.txt", "old")])
        (self.mirror / "a.txt").write_text("submitted")
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "out")
        (self.mirror / "a.txt").write_text("later edit")
        (self.mirror / "b.txt").write_text("generated")
        result = self.root / "result"
        result.write_text(
            json.dumps(
                {
                    "workspace_id": "w",
                    "results": [{"path": p, "op": "write", "status": "applied", "content_hash": sha(v.encode())} for p, v in [("a.txt", "submitted")]],
                    "touched": [{"path": p, "content_hash": sha(v.encode())} for p, v in [("a.txt", "submitted"), ("b.txt", "generated")]],
                }
            )
        )
        self.run_cli("reconcile", "--dir", self.mirror, result)
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "next")
        changes = json.loads((self.root / "next").read_bytes())["changes"]
        self.assertEqual(changes[0]["content"], "later edit")
        self.assertEqual(changes[0]["base_hash"], sha(b"submitted"))

    def test_scan_errors_abort_diff(self):
        self.unpack([("a.txt", "x")])
        spec = importlib.util.spec_from_file_location("mirror_test", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with mock.patch.object(module.os, "walk", side_effect=PermissionError("unreadable")):
            with self.assertRaises(PermissionError):
                module.diff(self.mirror, self.root / "out", [])
        self.assertFalse((self.root / "out").exists())

    def test_unpack_will_not_replace_changed_destination(self):
        spec = importlib.util.spec_from_file_location("mirror_test", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.export.write_text(
            json.dumps(
                {
                    "workspace_id": "w",
                    "files": [{"path": "a.txt", "content": "remote", "sha256": sha(b"remote")}],
                    "complete": True,
                    "excluded_prefixes": [],
                    "skipped": [],
                }
            )
        )
        create = module.create_file

        def race(path, data):
            path.write_text("local")
            return create(path, data)

        with mock.patch.object(module, "create_file", side_effect=race):
            with self.assertRaises(FileExistsError):
                module.unpack(self.export, self.mirror)
        self.assertEqual((self.mirror / "a.txt").read_text(), "local")

    def test_concurrent_diff_has_one_pending(self):
        self.unpack([("a.txt", "x")])
        (self.mirror / "a.txt").write_text("y")
        commands = [[sys.executable, str(SCRIPT), "diff", "--dir", str(self.mirror), "--out", str(self.root / f"out{n}")] for n in range(2)]
        processes = [subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for command in commands]
        outcomes = [process.communicate() for process in processes]
        self.assertEqual(sorted(p.returncode for p in processes), [0, 1], outcomes)
        state = json.loads((self.mirror / ".ragtime-mirror/manifest.json").read_text())
        self.assertEqual(state["pending"][0]["content_hash"], sha(b"y"))

    def test_invalid_reconcile_preserves_pending(self):
        self.unpack([("a.txt", "x")])
        (self.mirror / "a.txt").write_text("y")
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "out")
        result = self.root / "result"
        result.write_text('{"workspace_id":"wrong","results":[],"touched":[]}')
        self.run_cli("reconcile", "--dir", self.mirror, result, success=False)
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "next", success=False)
        state = json.loads((self.mirror / ".ragtime-mirror/manifest.json").read_text())
        self.assertEqual(state["pending"][0]["content_hash"], sha(b"y"))
        self.assertTrue(state["needs_refresh"])
        result.write_text(
            json.dumps(
                {
                    "workspace_id": "w",
                    "results": [{"path": "a.txt", "op": "write", "status": "applied", "content_hash": sha(b"y")}],
                    "touched": [{"path": "a.txt", "content_hash": sha(b"y")}],
                }
            )
        )
        self.run_cli("reconcile", "--dir", self.mirror, result, success=False)

    def test_non_nul_controls_are_preserved(self):
        self.unpack([("a.txt", "x")])
        (self.mirror / "a.txt").write_bytes(b"x\x01y\r\n")
        out = self.root / "out"
        self.run_cli("diff", "--dir", self.mirror, "--out", out)
        self.assertEqual(json.loads(out.read_bytes())["changes"][0]["content"], "x\x01y\r\n")

    def test_new_service_side_effect_matching_local_bytes(self):
        self.unpack([("a.txt", "x")])
        (self.mirror / "a.txt").write_text("y")
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "out")
        (self.mirror / "generated.txt").write_text("generated")
        result = self.root / "result"
        result.write_text(
            json.dumps(
                {
                    "workspace_id": "w",
                    "results": [{"path": "a.txt", "op": "write", "status": "applied", "content_hash": sha(b"y")}],
                    "touched": [{"path": "a.txt", "content_hash": sha(b"y")}, {"path": "generated.txt", "content_hash": sha(b"generated")}],
                }
            )
        )
        self.run_cli("reconcile", "--dir", self.mirror, result)
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "next")
        self.assertEqual(json.loads((self.root / "next").read_bytes())["changes"], [])

    def test_silently_skipped_directory_aborts(self):
        self.unpack([("dir/a.txt", "x")])
        spec = importlib.util.spec_from_file_location("mirror_test", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        def incomplete_walk(root, **kwargs):
            yield str(root), ["dir", ".ragtime-mirror"], []

        with mock.patch.object(module.os, "walk", side_effect=incomplete_walk):
            with self.assertRaises(ValueError):
                module.diff(self.mirror, self.root / "out", [])

    def test_malformed_result_requires_refresh(self):
        self.unpack([("a.txt", "x")])
        (self.mirror / "a.txt").write_text("y")
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "out")
        result = self.root / "result"
        result.write_text("{")
        self.run_cli("reconcile", "--dir", self.mirror, result, success=False)
        state = json.loads((self.mirror / ".ragtime-mirror/manifest.json").read_text())
        self.assertTrue(state["needs_refresh"])

    def test_directory_replaced_during_scan_aborts(self):
        self.unpack([("dir/a.txt", "x")])
        spec = importlib.util.spec_from_file_location("mirror_test", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        def replaced_walk(root, **kwargs):
            yield str(root), ["dir", ".ragtime-mirror"], []
            (self.mirror / "dir").rename(self.root / "moved")
            (self.mirror / "dir").symlink_to(self.root / "moved", target_is_directory=True)

        with mock.patch.object(module.os, "walk", side_effect=replaced_walk):
            with self.assertRaises(ValueError):
                module.diff(self.mirror, self.root / "out", [])

    def test_excluded_new_service_side_effect_requires_refresh(self):
        self.unpack([("a.txt", "x")])
        (self.mirror / "a.txt").write_text("y")
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "out")
        (self.mirror / ".env").write_text("secret")
        result = self.root / "result"
        result.write_text(
            json.dumps(
                {
                    "workspace_id": "w",
                    "results": [{"path": "a.txt", "op": "write", "status": "applied", "content_hash": sha(b"y")}],
                    "touched": [{"path": "a.txt", "content_hash": sha(b"y")}, {"path": ".env", "content_hash": sha(b"secret")}],
                }
            )
        )
        self.run_cli("reconcile", "--dir", self.mirror, result, success=False)
        self.assertTrue(json.loads((self.mirror / ".ragtime-mirror/manifest.json").read_text())["needs_refresh"])

    def test_unhashable_result_requires_refresh(self):
        self.unpack([("a.txt", "x")])
        (self.mirror / "a.txt").write_text("y")
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "out")
        result = self.root / "result"
        result.write_text(json.dumps({"workspace_id": "w", "results": [{"path": [], "op": "write", "status": "applied"}], "touched": []}))
        self.run_cli("reconcile", "--dir", self.mirror, result, success=False)
        self.assertTrue(json.loads((self.mirror / ".ragtime-mirror/manifest.json").read_text())["needs_refresh"])

    def test_unreadable_result_requires_refresh(self):
        self.unpack([("a.txt", "x")])
        (self.mirror / "a.txt").write_text("y")
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "out")
        self.run_cli("reconcile", "--dir", self.mirror, self.root / "missing", success=False)
        self.assertTrue(json.loads((self.mirror / ".ragtime-mirror/manifest.json").read_text())["needs_refresh"])

    def test_refresh_required_result_does_not_advance_baseline(self):
        self.unpack([("a.txt", "x")])
        (self.mirror / "a.txt").write_text("y")
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "out")
        result = self.root / "result"
        result.write_text(
            json.dumps(
                {
                    "workspace_id": "w",
                    "requires_manifest_refresh": True,
                    "results": [{"path": "a.txt", "op": "write", "status": "applied", "content_hash": sha(b"y")}],
                    "touched": [{"path": "a.txt", "content_hash": sha(b"y")}],
                }
            )
        )
        self.run_cli("reconcile", "--dir", self.mirror, result, success=False)
        state = json.loads((self.mirror / ".ragtime-mirror/manifest.json").read_text())
        self.assertTrue(state["needs_refresh"])
        self.assertEqual(state["files"]["a.txt"], sha(b"x"))
        self.assertEqual((self.mirror / "a.txt").read_text(), "y")
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "next", success=False)

    def load_module(self):
        spec = importlib.util.spec_from_file_location("mirror_test", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_failed_output_creation_leaves_no_pending(self):
        self.unpack([("a.txt", "x")])
        (self.mirror / "a.txt").write_text("y")
        existing = self.root / "existing"
        existing.write_text("keep me")
        self.run_cli("diff", "--dir", self.mirror, "--out", existing, success=False)
        self.assertEqual(existing.read_text(), "keep me")
        self.assertNotIn("pending", json.loads((self.mirror / ".ragtime-mirror/manifest.json").read_text()))
        self.run_cli("diff", "--dir", self.mirror, "--out", self.root / "clean")
        self.assertEqual(json.loads((self.root / "clean").read_bytes())["changes"][0]["content"], "y")

    def test_pending_failure_rolls_back_created_output(self):
        self.unpack([("a.txt", "x")])
        (self.mirror / "a.txt").write_text("y")
        module = self.load_module()
        out = self.root / "out"
        with mock.patch.object(module, "write_state", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                module.diff(self.mirror, out, [])
        self.assertFalse(out.exists())
        self.assertNotIn("pending", json.loads((self.mirror / ".ragtime-mirror/manifest.json").read_text()))

    def test_denylisted_skipped_metadata_is_not_materialized_or_addable(self):
        self.unpack([("a.txt", "x")], skipped=[{"path": ".env.example", "reason": "policy"}])
        self.assertFalse((self.mirror / ".env.example").exists())
        (self.mirror / ".env.example").write_text("KEY=")
        out = self.root / "out"
        self.run_cli("diff", "--dir", self.mirror, "--out", out, "--add", ".env.example", success=False)
        self.run_cli("diff", "--dir", self.mirror, "--out", out)
        self.assertEqual(json.loads(out.read_bytes())["changes"], [])

    def test_denylisted_file_entry_is_still_rejected(self):
        self.unpack([(".env.example", "KEY=")], success=False)
        self.assertFalse(self.mirror.exists())


if __name__ == "__main__":
    unittest.main()
