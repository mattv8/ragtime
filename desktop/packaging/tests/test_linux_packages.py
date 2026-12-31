"""The Linux build host and AppImage must match the pinned Debian snapshot."""

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from desktop.packaging import linux_packages, third_party_sources

ELF = b"\x7fELF fixture"


class LinuxPackagesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.appdir = self.root / "Ragtime.AppDir"
        self.payload = self.root / "payload"
        self.payload.mkdir()
        self.docs = self.root / "doc"
        pins = {
            "components": [],
            "debian": {
                "snapshot": "20261220T000000Z",
                "sources": {
                    "glib2.0": {"version": "2.74.6-2", "licence": "LGPL-2.1-or-later", "gpl": {"status": "exception", "terms": "t", "basis": "b"}},
                    "zlib": {"version": "1:1.2", "licence": "Zlib", "gpl": {"status": "none"}},
                },
                "packages": {
                    "libglib2.0-0": {
                        "version": "2.74.6-2+b1",
                        "source": "glib2.0",
                        "files": ["usr/lib/libglib-2.0.so.0", "usr/lib/gtk-3.0/im-xim.so", "usr/lib/girepository-1.0/GLib-2.0.typelib"],
                    },
                    "zlib1g": {"version": "1:1.2", "source": "zlib", "files": ["usr/lib/libz.so.1"]},
                },
                "application": ["usr/bin/ragtime-desktop", "usr/share/glib-2.0/schemas/gschemas.compiled"],
                "system_libraries": ["libc.so.6", "libmount.so.1"],
                "payload": [
                    {"part": "PostgreSQL", "files": ["pg/lib/libpq.so*"], "gpl": {"status": "none"}},
                    {"part": "GCC runtime", "files": ["pg/lib/libgcc_s.so.1"], "gpl": {"status": "exception", "terms": "t", "basis": "b"}},
                    {"part": "readline", "files": ["pg/lib/libreadline.so.8"], "gpl": {"status": "refused", "terms": "GPL-3+", "basis": "none"}},
                ],
            },
        }
        self.pins = pins
        self.enterContext(patch.object(third_party_sources, "PINS", self.root / "pins.json"))
        third_party_sources.PINS.write_text(json.dumps(pins))
        self.enterContext(patch.object(linux_packages, "_DOCS", self.docs))
        self.needed: dict[str, set[str]] = {}
        self.enterContext(patch.object(linux_packages, "_needed", lambda path: self.needed.get(path.name, {"libc.so.6"})))
        self.dpkg = self.enterContext(patch.object(subprocess, "run"))
        self.installed("libglib2.0-0\t2.74.6-2+b1\tinstalled", "zlib1g\t1:1.2\tinstalled")

    def installed(self, *lines: str) -> None:
        self.dpkg.return_value = subprocess.CompletedProcess([], 0, "".join(f"{line}\n" for line in lines), "")

    def deploy(self, path: str, data: bytes = ELF) -> Path:
        file = self.appdir / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
        return file

    def copyright(self, package: str, text: str) -> None:
        directory = self.docs / package
        directory.mkdir(parents=True)
        (directory / "copyright").write_text(text)

    def test_sources_pin_the_snapshot_and_relax_only_the_date_check(self) -> None:
        text = linux_packages.apt_sources()
        stanzas = [dict(line.split(": ", 1) for line in stanza.splitlines()) for stanza in text.strip().split("\n\n")]
        self.assertEqual(
            [(stanza["URIs"], stanza["Suites"]) for stanza in stanzas],
            [
                ("https://snapshot.debian.org/archive/debian/20261220T000000Z/", "bookworm bookworm-updates"),
                ("https://snapshot.debian.org/archive/debian-security/20261220T000000Z/", "bookworm-security"),
            ],
        )
        for stanza in stanzas:
            self.assertEqual(stanza["Check-Valid-Until"], "no")
            self.assertEqual(stanza["Signed-By"], "/usr/share/keyrings/debian-archive-keyring.gpg")
            self.assertEqual(set(stanza), {"Types", "URIs", "Suites", "Components", "Signed-By", "Check-Valid-Until"})
        self.assertIn('Acquire::Retries "', linux_packages.apt_settings())
        self.assertIn('APT::Update::Error-Mode "any";', linux_packages.apt_settings())
        self.assertNotIn("Insecure", text + linux_packages.apt_settings())

    def test_accepts_exactly_the_pinned_versions(self) -> None:
        linux_packages.check_installed()
        command = self.dpkg.call_args.args[0]
        self.assertEqual(command[0], "dpkg-query")
        self.assertEqual(command[-2:], ["libglib2.0-0", "zlib1g"])

    def test_rejects_different_missing_or_unconfigured_packages(self) -> None:
        cases = {
            "newer": ("libglib2.0-0\t2.74.6-3\tinstalled", "zlib1g\t1:1.2\tinstalled"),
            "missing": ("zlib1g\t1:1.2\tinstalled",),
            "removed": ("libglib2.0-0\t2.74.6-2+b1\tconfig-files", "zlib1g\t1:1.2\tinstalled"),
            "two architectures": (
                "libglib2.0-0\t2.74.6-2+b1\tinstalled",
                "libglib2.0-0\t2.74.6-3\tinstalled",
                "zlib1g\t1:1.2\tinstalled",
            ),
        }
        for case, lines in cases.items():
            with self.subTest(case):
                self.installed(*lines)
                with self.assertRaisesRegex(ValueError, "libglib2.0-0"):
                    linux_packages.check_installed()

    def test_accepts_pinned_files_their_aliases_and_the_application(self) -> None:
        self.deploy("usr/bin/ragtime-desktop")
        module = self.deploy("usr/lib/gtk-3.0/im-xim.so")
        self.deploy("usr/lib/libglib-2.0.so.0")
        self.deploy("usr/lib/girepository-1.0/GLib-2.0.typelib", b"typelib")
        self.deploy("usr/share/glib-2.0/schemas/gschemas.compiled", b"compiled")
        self.deploy("usr/share/doc/libglib2.0-0/copyright", b"text")
        self.deploy("usr/lib/Ragtime/payload/pg/lib/libpq.so.5")
        (self.appdir / "usr/lib/im-xim.so").symlink_to(module.relative_to(self.appdir / "usr/lib"))
        linux_packages.check_appdir(self.appdir)

    def test_rejects_every_unlisted_library_or_data_file(self) -> None:
        for path, data in (
            ("usr/lib/libnew.so.1", ELF),
            ("usr/bin/helper", ELF),
            ("usr/lib/girepository-1.0/New-1.0.typelib", b"typelib"),
            ("usr/share/glib-2.0/schemas/new.gschema.xml", b"schema"),
        ):
            with self.subTest(path):
                file = self.deploy(path, data)
                with self.assertRaisesRegex(ValueError, file.name):
                    linux_packages.check_appdir(self.appdir)
                file.unlink()

    def test_rejects_a_library_link_that_leaves_the_appdir(self) -> None:
        outside = self.root / "libglib-2.0.so.0"
        outside.write_bytes(ELF)
        (self.appdir / "usr/lib").mkdir(parents=True)
        (self.appdir / "usr/lib/libglib-2.0.so.0").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "libglib"):
            linux_packages.check_appdir(self.appdir)

    def write_pins(self) -> None:
        third_party_sources.PINS.write_text(json.dumps(self.pins))

    def test_rejects_a_needed_library_that_neither_the_appdir_nor_the_system_list_provides(self) -> None:
        self.deploy("usr/lib/libglib-2.0.so.0")
        self.needed["libglib-2.0.so.0"] = {"libc.so.6", "libmount.so.1", "libz.so.1"}
        with self.assertRaisesRegex(ValueError, "libz.so.1"):
            linux_packages.check_appdir(self.appdir)
        self.deploy("usr/lib/libz.so.1")
        linux_packages.check_appdir(self.appdir)

    def test_rejects_appdir_files_from_a_package_without_an_accepted_gpl_review(self) -> None:
        self.deploy("usr/lib/libz.so.1")
        linux_packages.check_appdir(self.appdir)
        for review in (
            {"status": "refused", "terms": "GPL-2+", "basis": ""},
            {"status": "unclear"},
            {"status": "choice", "terms": " ", "basis": "b"},
            {},
            None,
        ):
            with self.subTest(review):
                self.pins["debian"]["sources"]["zlib"]["gpl"] = review
                self.write_pins()
                with self.assertRaisesRegex(ValueError, "zlib1g"):
                    linux_packages.check_appdir(self.appdir)

    def test_checks_the_payload_for_refused_or_unreviewed_parts(self) -> None:
        payload = "usr/lib/Ragtime/payload/"
        self.deploy(payload + "pg/lib/libpq.so.5")
        self.deploy(payload + "pg/lib/libgcc_s.so.1")
        self.deploy(payload + "pg/share/readme", b"text")
        linux_packages.check_appdir(self.appdir)
        for name in ("libreadline.so.8", "libunknown.so.1"):
            with self.subTest(name):
                file = self.deploy(payload + "pg/lib/" + name)
                with self.assertRaisesRegex(ValueError, name):
                    linux_packages.check_appdir(self.appdir)
                file.unlink()

    def test_rejects_a_gpl_python_package_in_the_payload(self) -> None:
        metadata = "usr/lib/Ragtime/payload/python/lib/python3.12/site-packages/{}-1.dist-info/METADATA"
        lesser = b"Name: a\nLicense: LGPL v3\nClassifier: License :: OSI Approved :: GNU Library or Lesser General Public License (LGPL)\n\nGPL in the text"
        self.deploy(metadata.format("lesser"), lesser)
        linux_packages.check_appdir(self.appdir)
        for value in (
            b"License: GPL-3.0",
            b"License-Expression: AGPL-3.0-only",
            b"Classifier: License :: OSI Approved :: GNU General Public License v2 (GPLv2)",
        ):
            with self.subTest(value):
                file = self.deploy(metadata.format("strict"), b"Name: strict\n" + value + b"\n")
                with self.assertRaisesRegex(ValueError, "strict"):
                    linux_packages.check_appdir(self.appdir)
                file.unlink()

    def test_rejects_a_missing_appdir(self) -> None:
        with self.assertRaises(ValueError):
            linux_packages.check_appdir(self.appdir)

    def test_notices_copy_each_debian_copyright_file(self) -> None:
        self.copyright("libglib2.0-0", "GLib terms\n")
        self.copyright("zlib1g", "zlib terms\n")
        rows = linux_packages.linux_notices(self.payload)
        glib = f"licenses/{hashlib.sha256(b'GLib terms\n').hexdigest()}.txt"
        self.assertEqual(rows[0], ("libglib2.0-0", "2.74.6-2+b1", "LGPL-2.1-or-later", [glib]))
        self.assertEqual([row[0] for row in rows], ["libglib2.0-0", "zlib1g"])
        self.assertEqual((self.payload / glib).read_bytes(), b"GLib terms\n")

    def test_notices_need_an_original_text_and_the_pinned_version(self) -> None:
        self.copyright("libglib2.0-0", "GLib terms\n")
        self.copyright("zlib1g", " \n")
        with self.assertRaisesRegex(ValueError, "zlib1g"):
            linux_packages.linux_notices(self.payload)
        self.installed()
        with self.assertRaisesRegex(ValueError, "libglib2.0-0"):
            linux_packages.linux_notices(self.payload)


class TrimAppdirTests(unittest.TestCase):
    LOADERS = "usr/lib/gdk-pixbuf-2.0/2.10.0/loaders"
    CACHE = "usr/lib/gdk-pixbuf-2.0/2.10.0/loaders.cache"
    MODULES = "usr/lib/gio/modules"
    MODULE_CACHE = "libgiognutls.so: gio-tls-backend\n"
    PNG = '"libpixbufloader-png.so"\n"png" 5 "gdk-pixbuf" "PNG" "LGPL"\n"image/png" ""\n"png" ""\n"\\211PNG" "" 100\n'
    TIFF = '"libpixbufloader-tiff.so"\n"tiff" 1 "gdk-pixbuf" "TIFF" "LGPL"\n"image/tiff" ""\n"tiff" ""\n"II" "" 100\n'
    HEADER = "# GdkPixbuf Image Loader Modules file\n#\n"

    def setUp(self) -> None:
        self.appdir = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / "Ragtime.AppDir"
        self.needed: dict[str, list[str]] = {}
        self.enterContext(patch.object(linux_packages, "_needed", lambda path: set(self.needed[path.relative_to(self.appdir).as_posix()])))
        self.enterContext(patch.object(third_party_sources, "PINS", self.appdir.parent / "pins.json"))
        self.trimmed = {
            "seeds": [
                f"{self.LOADERS}/libpixbufloader-tiff.so",
                f"{self.MODULES}/libgiolibproxy.so",
                "usr/lib/libblkid.so.1",
                "usr/lib/libidn2.so.0",
                "usr/lib/libmount.so.1",
            ],
            "files": [
                f"{self.MODULES}/libgiolibproxy.so",
                "usr/lib/libproxy.so.1",
                "usr/lib/libblkid.so.1",
                "usr/lib/libidn2.so.0",
                "usr/lib/libmount.so.1",
                f"{self.LOADERS}/libpixbufloader-tiff.so",
                "usr/lib/libpixbufloader-tiff.so",
                "usr/lib/libtiff.so.6",
                "usr/lib/libjbig.so.0",
            ],
            "packages": ["libjbig0", "libtiff6"],
        }
        self.write_pins()
        self.library("usr/bin/ragtime-desktop", ["libgdk_pixbuf-2.0.so.0", "libz.so.1"])
        self.library("usr/lib/libgdk_pixbuf-2.0.so.0", ["libz.so.1"])
        self.library("usr/lib/libz.so.1", ["libc.so.6"])
        self.library("usr/lib/libunused.so.1", [])
        self.library("usr/lib/libgio-2.0.so.0", ["libmount.so.1", "libz.so.1"])
        self.library("usr/lib/libmount.so.1", ["libblkid.so.1"])
        self.library("usr/lib/libblkid.so.1", ["libc.so.6"])
        self.library("usr/lib/libgnutls.so.30", ["libidn2.so.0"])
        self.library("usr/lib/libidn2.so.0", ["libc.so.6"])
        self.library("usr/lib/libproxy.so.1", ["libstdc++.so.6"])
        self.library(f"{self.MODULES}/libgiognutls.so", ["libgio-2.0.so.0", "libgnutls.so.30"])
        self.library(f"{self.MODULES}/libgiolibproxy.so", ["libgio-2.0.so.0", "libproxy.so.1"])
        self.write(f"{self.MODULES}/giomodule.cache", f"{self.MODULE_CACHE}libgiolibproxy.so: gio-proxy-resolver\n")
        self.library(f"{self.LOADERS}/libpixbufloader-png.so", ["libgdk_pixbuf-2.0.so.0"])
        self.library(f"{self.LOADERS}/libpixbufloader-tiff.so", ["libgdk_pixbuf-2.0.so.0", "libtiff.so.6"])
        self.library("usr/lib/libtiff.so.6", ["libjbig.so.0", "libz.so.1"])
        self.library("usr/lib/libjbig.so.0", ["libc.so.6"])
        (self.appdir / "usr/lib/libpixbufloader-tiff.so").symlink_to("gdk-pixbuf-2.0/2.10.0/loaders/libpixbufloader-tiff.so")
        self.write(self.CACHE, f"{self.HEADER}{self.PNG}\n{self.TIFF}\n")
        self.write("usr/share/doc/libjbig0/copyright", "GPL-2+")

    def write_pins(self) -> None:
        third_party_sources.PINS.write_text(json.dumps({"debian": {"trimmed": self.trimmed}}))

    def write(self, path: str, text: str) -> None:
        file = self.appdir / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)

    def library(self, path: str, needed: list[str]) -> None:
        file = self.appdir / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(ELF)
        self.needed[path] = needed

    def files(self) -> dict[str, bytes]:
        return {path.relative_to(self.appdir).as_posix(): path.read_bytes() for path in self.appdir.rglob("*") if path.is_file()}

    def assert_refused(self, message: str) -> None:
        before = self.files()
        with self.assertRaisesRegex(ValueError, message):
            linux_packages.trim_appdir(self.appdir)
        self.assertEqual(self.files(), before)

    def test_fails_when_a_library_left_to_the_system_was_not_deployed(self) -> None:
        for name in ("libblkid.so.1", "libidn2.so.0", "libmount.so.1"):
            with self.subTest(name):
                file = self.appdir / "usr/lib" / name
                file.unlink()
                self.assert_refused(name)
                file.write_bytes(ELF)

    def test_refuses_when_libproxy_gains_another_user(self) -> None:
        self.needed["usr/lib/libgio-2.0.so.0"].append("libproxy.so.1")
        self.assert_refused("libproxy")

    def test_module_cache_may_be_absent_but_not_without_the_removed_module(self) -> None:
        cache = self.appdir / self.MODULES / "giomodule.cache"
        cache.write_text(self.MODULE_CACHE)
        self.assert_refused("giomodule.cache")
        cache.unlink()
        linux_packages.trim_appdir(self.appdir)
        self.assertFalse(cache.exists())

    def test_removes_exactly_the_reviewed_files_and_their_cache_entries(self) -> None:
        before = self.files()
        linux_packages.trim_appdir(self.appdir)
        removed = before.keys() - self.files().keys()
        expected = set(self.trimmed["files"]) | {"usr/share/doc/libjbig0/copyright"}
        self.assertEqual(removed, expected)
        self.assertEqual((self.appdir / self.CACHE).read_text(), f"{self.HEADER}{self.PNG}\n")
        self.assertEqual((self.appdir / self.MODULES / "giomodule.cache").read_text(), self.MODULE_CACHE)

    def test_refuses_to_remove_an_unexpected_library(self) -> None:
        self.library("usr/lib/libnew.so.1", [])
        self.needed["usr/lib/libtiff.so.6"].append("libnew.so.1")
        self.assert_refused("libnew")

    def test_refuses_when_an_expected_library_is_still_needed(self) -> None:
        self.needed["usr/lib/libz.so.1"].append("libjbig.so.0")
        self.assert_refused("libjbig")

    def test_refuses_a_missing_loader_or_cache_entry(self) -> None:
        self.write(self.CACHE, f"{self.HEADER}{self.PNG}\n")
        self.assert_refused("loaders.cache")
        self.write(self.CACHE, f"{self.HEADER}{self.TIFF}\n{self.TIFF}\n")
        self.assert_refused("loaders.cache")
        (self.appdir / self.LOADERS / "libpixbufloader-tiff.so").unlink()
        self.assert_refused("libpixbufloader-tiff")

    def test_refuses_an_appdir_that_already_holds_the_payload(self) -> None:
        self.write("usr/lib/Ragtime/payload/resources.json", "[]")
        self.assert_refused("payload")


class TrimDataTests(unittest.TestCase):
    SCHEMAS = "usr/share/glib-2.0/schemas"

    def setUp(self) -> None:
        self.appdir = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / "Ragtime.AppDir"
        self.enterContext(patch.object(third_party_sources, "PINS", self.appdir.parent / "pins.json"))
        third_party_sources.PINS.write_text(json.dumps({"debian": {"trimmed": {"schemas": ["gpl.gschema.xml"]}}}))
        self.compile = self.enterContext(patch.object(subprocess, "run"))
        for path in (
            "usr/lib/girepository-1.0/GLib-2.0.typelib",
            f"{self.SCHEMAS}/gpl.gschema.xml",
            f"{self.SCHEMAS}/gtk.gschema.xml",
            f"{self.SCHEMAS}/gschemas.compiled",
        ):
            file = self.appdir / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"data")

    def test_removes_typelibs_and_refused_schemas_and_recompiles_the_rest(self) -> None:
        linux_packages.trim_appdir_data(self.appdir)
        left = sorted(path.relative_to(self.appdir).as_posix() for path in self.appdir.rglob("*") if path.is_file())
        self.assertEqual(left, [f"{self.SCHEMAS}/gschemas.compiled", f"{self.SCHEMAS}/gtk.gschema.xml"])
        self.compile.assert_called_once_with(["glib-compile-schemas", "--strict", self.appdir / self.SCHEMAS], check=True)

    def test_accepts_a_build_host_without_the_refused_schema(self) -> None:
        (self.appdir / self.SCHEMAS / "gpl.gschema.xml").unlink()
        linux_packages.trim_appdir_data(self.appdir)

    def test_keeps_typelibs_when_something_could_read_them(self) -> None:
        (self.appdir / "usr/lib/libgirepository-1.0.so.1").write_bytes(ELF)
        with self.assertRaisesRegex(ValueError, "libgirepository"):
            linux_packages.trim_appdir_data(self.appdir)
        self.assertTrue((self.appdir / "usr/lib/girepository-1.0/GLib-2.0.typelib").is_file())


class PinnedLinuxDataTests(unittest.TestCase):
    def test_every_gpl_review_states_its_terms_and_basis(self) -> None:
        debian = third_party_sources.load_pins()["debian"]
        reviews = {name: source["gpl"] for name, source in debian["sources"].items()} | {part["part"]: part["gpl"] for part in debian["payload"]}
        for name, review in reviews.items():
            with self.subTest(name):
                self.assertIn(review["status"], {"none", "separate", "choice", "exception", "refused", "unclear"})
                if review["status"] != "none":
                    self.assertTrue(review["terms"].strip() and review["basis"].strip())
                for exception in review.get("exceptions", []):
                    self.assertTrue(debian["exceptions"][exception].strip())

    def test_libraries_left_to_the_system_are_trimmed_and_allowed(self) -> None:
        debian = third_party_sources.load_pins()["debian"]
        for name in ("libblkid.so.1", "libidn2.so.0", "libmount.so.1"):
            self.assertIn(f"usr/lib/{name}", debian["trimmed"]["seeds"])
            self.assertIn(name, debian["system_libraries"])
        self.assertLessEqual(set(debian["trimmed"]["seeds"]), set(debian["trimmed"]["files"]))

    def test_nothing_shipped_has_refused_gpl_terms(self) -> None:
        debian = third_party_sources.load_pins()["debian"]
        for name, source in debian["sources"].items():
            self.assertIn(source["gpl"]["status"], {"none", "separate", "choice", "exception"}, name)

    def test_trimmed_files_are_not_expected_afterwards(self) -> None:
        debian = third_party_sources.load_pins()["debian"]
        trimmed = debian["trimmed"]
        self.assertFalse(set(trimmed["files"]) & {path for package in debian["packages"].values() for path in package["files"]})
        self.assertFalse(set(trimmed["packages"]) & debian["packages"].keys())

    def test_every_package_has_a_pinned_source_and_unique_files(self) -> None:
        debian = third_party_sources.load_pins()["debian"]
        files = [path for package in debian["packages"].values() for path in package["files"]] + debian["application"]
        self.assertEqual(len(files), len(set(files)))
        for name, package in debian["packages"].items():
            with self.subTest(name):
                self.assertTrue(package["files"])
                self.assertTrue(debian["sources"][package["source"]]["licence"].strip())
        for name, source in debian["sources"].items():
            with self.subTest(name):
                self.assertEqual(sum(filename.endswith(".dsc") for filename in source["files"]), 1)


if __name__ == "__main__":
    unittest.main()
