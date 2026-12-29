"""Every shipped graph package needs its original licence text, copied once into the payload."""

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from desktop.packaging import graph_notices

REGISTRY = "index.crates.io-1949cf8c6b5b557f"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class GraphNoticesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.payload = self.root / "payload"
        self.payload.mkdir()
        self.checkout = self.root / "checkout"
        self.frontend = self.checkout / "ragtime/frontend"
        self.frontend.mkdir(parents=True)
        self.cargo_home = self.root / "cargo"
        self.packaging = self.root / "packaging"
        self.enterContext(patch.dict(os.environ, {"CARGO_HOME": str(self.cargo_home)}))
        self.enterContext(patch.object(graph_notices, "MAPPING", self.packaging / "graph_licenses.json"))
        self.enterContext(patch.object(graph_notices, "TEXT_DIR", self.packaging / "license_texts"))
        self.cargo = self.enterContext(patch.object(subprocess, "run", side_effect=self.run_tool))
        self.compiler = "rustc 1.99.1 (0123abcd 2026-12-01)"
        self.rust_texts = [b"Rust copyright\n", b"Rust Apache\n", b"Rust MIT\n"]
        self.enterContext(patch.object(graph_notices, "_RUST_TEXTS", tuple(digest(data) for data in self.rust_texts)))
        (self.packaging / "license_texts").mkdir(parents=True)
        for data in self.rust_texts:
            (self.packaging / f"license_texts/{digest(data)}.txt").write_bytes(data)
        self.set_cargo_tree([])

    def run_tool(self, command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        output = f"{self.compiler}\n" if command[0] == "rustc" else self.cargo_tree
        return subprocess.CompletedProcess(args=command, returncode=0, stdout=output, stderr="")

    def write_lock(self, packages: dict[str, dict]) -> None:
        lock = {"lockfileVersion": 3, "packages": {"": {"name": "ragtime-indexer-ui"}, **packages}}
        (self.frontend / "package-lock.json").write_text(json.dumps(lock))

    def install(self, key: str, manifest: dict, files: dict[str, bytes] | None = None) -> None:
        directory = self.frontend / key
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "package.json").write_text(json.dumps(manifest))
        for name, data in (files or {}).items():
            (directory / name).write_bytes(data)

    def crate(self, name: str, version: str, files: dict[str, bytes] | None = None) -> None:
        directory = self.cargo_home / "registry/src" / REGISTRY / f"{name}-{version}"
        directory.mkdir(parents=True, exist_ok=True)
        for file_name, data in (files or {}).items():
            (directory / file_name).write_bytes(data)

    def set_cargo_tree(self, lines: list[str]) -> None:
        self.cargo_tree = "".join(f"{line}\n" for line in lines)

    def run_notices(self, target: str = "linux-x64") -> list[tuple[str, str, str, list[str]]]:
        return graph_notices.graph_notices(self.payload, target, self.checkout)

    def stored(self, data: bytes) -> str:
        return f"licenses/{digest(data)}.txt"

    def test_collects_frontend_and_runtime_texts_for_the_target(self) -> None:
        alpha, beta, serde = b"Alpha licence\n", b"Beta licence\n", b"Serde MIT\n"
        self.write_lock(
            {
                "node_modules/alpha": {"version": "1.0.0"},
                "node_modules/dev-tool": {"version": "2.0.0", "dev": True},
                "node_modules/@scope/beta": {"version": "3.0.0"},
            }
        )
        self.install("node_modules/alpha", {"name": "alpha", "version": "1.0.0", "license": "MIT"}, {"LICENSE": alpha})
        self.install("node_modules/@scope/beta", {"name": "@scope/beta", "version": "3.0.0", "license": "Apache-2.0"}, {"LICENSE.md": beta})
        self.crate("serde", "1.0.0", {"LICENSE-MIT": serde})
        self.set_cargo_tree(
            [
                "ragtime-desktop v0.1.0 (/checkout/desktop/src-tauri)|MIT",
                "localcrate v0.1.0 (/checkout/crates/local)|MIT",
                "serde v1.0.0|MIT OR Apache-2.0",
                "serde v1.0.0|MIT OR Apache-2.0 (*)",
            ]
        )

        rows = self.run_notices("windows-x64")
        rows.remove(self.rust_row())

        self.assertEqual(
            rows,
            [
                ("@scope/beta", "3.0.0", "Apache-2.0", [self.stored(beta)]),
                ("alpha", "1.0.0", "MIT", [self.stored(alpha)]),
                ("serde", "1.0.0", "MIT OR Apache-2.0", [self.stored(serde)]),
            ],
        )
        for data in (alpha, beta, serde):
            self.assertEqual((self.payload / self.stored(data)).read_bytes(), data)
        args = self.cargo.call_args.args[0]
        self.assertEqual(
            args,
            [
                "cargo",
                "tree",
                "--locked",
                "--prefix",
                "none",
                "--edges",
                "normal,no-proc-macro",
                "--target",
                "x86_64-pc-windows-msvc",
                "--manifest-path",
                "desktop/src-tauri/Cargo.toml",
                "--format",
                "{p}|{l}",
            ],
        )
        self.assertEqual(self.cargo.call_args.kwargs["cwd"], self.checkout)

    def rust_row(self) -> tuple[str, str, str, list[str]]:
        return ("Rust standard library in Ragtime Desktop", "1.99.1", "MIT OR Apache-2.0", [self.stored(data) for data in self.rust_texts])

    def test_lists_the_standard_library_of_the_compiler_in_use(self) -> None:
        self.write_lock({})
        self.assertEqual(self.run_notices(), [self.rust_row()])
        self.compiler = "rustc unknown"
        with self.assertRaisesRegex(ValueError, "rustc"):
            self.run_notices()

    def test_each_target_maps_to_its_rust_triple(self) -> None:
        self.write_lock({})
        for target, triple in (
            ("linux-x64", "x86_64-unknown-linux-gnu"),
            ("windows-x64", "x86_64-pc-windows-msvc"),
            ("macos-arm64", "aarch64-apple-darwin"),
        ):
            with self.subTest(target=target):
                self.run_notices(target)
                self.assertEqual(self.cargo.call_args.args[0][self.cargo.call_args.args[0].index("--target") + 1], triple)

    def test_unknown_target_is_rejected(self) -> None:
        self.write_lock({})
        with self.assertRaisesRegex(ValueError, "unknown target"):
            self.run_notices("linux-arm64")

    def test_identical_texts_are_stored_once(self) -> None:
        text = b"Shared MIT text\n"
        self.write_lock({"node_modules/alpha": {"version": "1.0.0"}, "node_modules/beta": {"version": "1.0.0"}})
        self.install("node_modules/alpha", {"name": "alpha", "version": "1.0.0", "license": "MIT"}, {"LICENSE": text})
        self.install("node_modules/beta", {"name": "beta", "version": "1.0.0", "license": "MIT"}, {"LICENSE": text})

        rows = self.run_notices()

        self.assertEqual([row[3] for row in rows if row != self.rust_row()], [[self.stored(text)], [self.stored(text)]])
        self.assertCountEqual([path.name for path in (self.payload / "licenses").iterdir()], [f"{digest(data)}.txt" for data in (text, *self.rust_texts)])

    def test_missing_text_names_the_package_without_build_paths(self) -> None:
        self.write_lock({"node_modules/alpha": {"version": "1.0.0"}})
        self.install("node_modules/alpha", {"name": "alpha", "version": "1.0.0", "license": "MIT"})

        with self.assertRaisesRegex(ValueError, "alpha@1.0.0") as caught:
            self.run_notices()
        self.assertNotIn(str(self.root), str(caught.exception))

    def test_empty_licence_file_does_not_count_as_text(self) -> None:
        self.write_lock({"node_modules/alpha": {"version": "1.0.0"}})
        self.install("node_modules/alpha", {"name": "alpha", "version": "1.0.0", "license": "MIT"}, {"LICENSE": b""})

        with self.assertRaisesRegex(ValueError, "alpha@1.0.0"):
            self.run_notices()

    def test_pinned_fallback_is_used_only_when_nothing_is_installed(self) -> None:
        pinned = b"Pinned licence\n"
        (self.packaging / "license_texts" / f"{digest(pinned)}.txt").write_bytes(pinned)
        (self.packaging / "graph_licenses.json").write_text(json.dumps({"alpha@1.0.0": [digest(pinned)]}))
        self.write_lock({"node_modules/alpha": {"version": "1.0.0"}})
        self.install("node_modules/alpha", {"name": "alpha", "version": "1.0.0", "license": "MIT"})

        rows = self.run_notices()
        rows.remove(self.rust_row())

        self.assertEqual(rows, [("alpha", "1.0.0", "MIT", [self.stored(pinned)])])
        self.assertEqual((self.payload / self.stored(pinned)).read_bytes(), pinned)

    def test_changed_pinned_text_is_rejected(self) -> None:
        pinned = b"Pinned licence\n"
        (self.packaging / "license_texts" / f"{digest(pinned)}.txt").write_bytes(b"Edited licence\n")
        (self.packaging / "graph_licenses.json").write_text(json.dumps({"alpha@1.0.0": [digest(pinned)]}))
        self.write_lock({"node_modules/alpha": {"version": "1.0.0"}})
        self.install("node_modules/alpha", {"name": "alpha", "version": "1.0.0", "license": "MIT"})

        with self.assertRaisesRegex(ValueError, "changed"):
            self.run_notices()

    def test_missing_pinned_text_is_rejected(self) -> None:
        (self.packaging / "graph_licenses.json").write_text(json.dumps({"alpha@1.0.0": ["0" * 64]}))
        self.write_lock({"node_modules/alpha": {"version": "1.0.0"}})
        self.install("node_modules/alpha", {"name": "alpha", "version": "1.0.0", "license": "MIT"})

        with self.assertRaisesRegex(ValueError, "missing"):
            self.run_notices()

    def test_installed_version_must_match_the_lock(self) -> None:
        self.write_lock({"node_modules/alpha": {"version": "1.0.0"}})
        self.install("node_modules/alpha", {"name": "alpha", "version": "1.0.1", "license": "MIT"}, {"LICENSE": b"text\n"})

        with self.assertRaisesRegex(ValueError, "alpha"):
            self.run_notices()

    def test_required_package_must_be_installed(self) -> None:
        self.write_lock({"node_modules/alpha": {"version": "1.0.0"}})

        with self.assertRaisesRegex(ValueError, "alpha"):
            self.run_notices()

    def test_optional_package_absent_from_this_install_is_skipped(self) -> None:
        self.write_lock({"node_modules/native-linux": {"version": "1.0.0", "optional": True}})

        self.assertEqual(self.run_notices(), [self.rust_row()])

    def test_frontend_package_without_licence_field_is_rejected(self) -> None:
        self.write_lock({"node_modules/alpha": {"version": "1.0.0"}})
        self.install("node_modules/alpha", {"name": "alpha", "version": "1.0.0"}, {"LICENSE": b"text\n"})

        with self.assertRaisesRegex(ValueError, "alpha@1.0.0"):
            self.run_notices()

    def test_git_sourced_crate_is_rejected(self) -> None:
        self.write_lock({})
        self.set_cargo_tree(["gitcrate v0.1.0 (https://example.invalid/gitcrate?rev=abc#abc)|MIT"])

        with self.assertRaisesRegex(ValueError, "gitcrate"):
            self.run_notices()

    def test_crate_without_licence_expression_is_rejected(self) -> None:
        self.write_lock({})
        self.crate("serde", "1.0.0", {"LICENSE": b"text\n"})
        self.set_cargo_tree(["serde v1.0.0|"])

        with self.assertRaisesRegex(ValueError, "serde@1.0.0"):
            self.run_notices()

    def test_crate_text_comes_from_the_registry_source(self) -> None:
        text = b"Serde licence\n"
        self.write_lock({})
        self.crate("serde", "1.0.0", {"COPYING": text, "README.md": b"not a licence\n"})
        self.set_cargo_tree(["serde v1.0.0 (*)|MIT"])

        self.assertEqual(self.run_notices(), [self.rust_row(), ("serde", "1.0.0", "MIT", [self.stored(text)])])


if __name__ == "__main__":
    unittest.main()
