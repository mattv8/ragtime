"""Check that Windows packaging preserves existing application manifests."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

from desktop.packaging import windows_manifests

_ORIGINAL = b"""<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3"><security><requestedPrivileges>
    <requestedExecutionLevel level="asInvoker" uiAccess="false"/>
  </requestedPrivileges></security></trustInfo>
  <compatibility xmlns="urn:schemas-microsoft-com:compatibility.v1"><application>
    <supportedOS Id="{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}"/>
  </application></compatibility>
  <application xmlns="urn:schemas-microsoft-com:asm.v3"><windowsSettings>
    <longPathAware xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">true</longPathAware>
  </windowsSettings></application>
</assembly>"""
_SETTINGS = "{urn:schemas-microsoft-com:asm.v3}application/{urn:schemas-microsoft-com:asm.v3}windowsSettings"
_CODE_PAGE = "{http://schemas.microsoft.com/SMI/2019/WindowsSettings}activeCodePage"


class WindowsManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.payload = self.work / "payload with spaces"
        self.interpreter = self.payload / "python/python.exe"
        self.postgres = self.payload / "pg/bin/postgres.exe"
        self.initdb = self.payload / "pg/bin/initdb.exe"
        for file in (self.interpreter, self.postgres, self.initdb, self.postgres.with_name("libpq.dll"), self.payload / "engine/schema-engine.exe"):
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        self.manifests = {self.interpreter: _ORIGINAL}
        self.replace = (b"", b"")
        self.runtime_returncode = 0
        self.locked_writes = 0
        self.pause = self.enterContext(patch.object(windows_manifests.time, "sleep"))

    def _mt(self, command: list[str], **kwargs) -> subprocess.CompletedProcess:
        self.assertTrue(kwargs["check"])
        if command[0] == str(self.interpreter):
            self.assertEqual(command[1:4], ["-I", "-B", "-c"])
            self.assertIn("GetACP", command[4])
            result = subprocess.CompletedProcess(command, self.runtime_returncode)
            result.check_returncode()
            return result
        self.assertEqual(command[:2], ["mt.exe", "-nologo"])
        if command[2].startswith("-inputresource:"):
            target = self._target(command[2])
            Path(command[3].removeprefix("-out:")).write_bytes(self.manifests[target])
        else:
            self.assertEqual(command[2], "-manifest")
            if self.locked_writes:
                self.locked_writes -= 1
                raise subprocess.CalledProcessError(31, command)
            target = self._target(command[4])
            data = Path(command[3]).read_bytes()
            self.manifests[target] = data.replace(*self.replace)
        return subprocess.CompletedProcess(command, 0)

    def _target(self, option: str) -> Path:
        path, resource_id = option.partition(":")[2].rsplit(";", 1)
        self.assertEqual(resource_id, "#1")
        return Path(path)

    def _patch_manifests(self) -> None:
        with (
            patch.object(windows_manifests, "_has_manifest", side_effect=self.manifests.__contains__),
            patch.object(windows_manifests.subprocess, "run", side_effect=self._mt),
        ):
            windows_manifests.prepare(self.payload, self.work)

    def test_embeds_utf8_in_each_shipped_database_process(self) -> None:
        self._patch_manifests()
        self.assertEqual(set(self.manifests), {self.interpreter, self.postgres, self.initdb})
        for source in self.manifests.values():
            self.assertEqual(ET.fromstring(source).findtext(f"{_SETTINGS}/{_CODE_PAGE}"), "UTF-8")

    def test_keeps_existing_interpreter_manifest_settings(self) -> None:
        self._patch_manifests()
        root = ET.fromstring(self.manifests[self.interpreter])
        self.assertEqual(root.findtext(f"{_SETTINGS}/{{http://schemas.microsoft.com/SMI/2016/WindowsSettings}}longPathAware"), "true")
        self.assertEqual(root.find(".//{*}supportedOS").attrib, {"Id": "{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}"})
        self.assertEqual(root.find(".//{*}requestedExecutionLevel").attrib, {"level": "asInvoker", "uiAccess": "false"})

    def test_fails_build_if_embed_loses_utf8_or_existing_settings(self) -> None:
        for previous, changed in ((b">UTF-8<", b">1252<"), (b">true<", b">false<")):
            with self.subTest(previous=previous):
                self.manifests = {self.interpreter: _ORIGINAL}
                self.replace = previous, changed
                with self.assertRaisesRegex(ValueError, "manifest verification failed"):
                    self._patch_manifests()

    def test_retries_a_locked_executable_a_limited_number_of_times(self) -> None:
        self.locked_writes = 3
        self._patch_manifests()
        self.assertEqual([call.args[0] for call in self.pause.call_args_list], [1, 3, 9])
        self.assertEqual(len(self.manifests), 3)
        self.locked_writes = 4
        with self.assertRaises(subprocess.CalledProcessError):
            self._patch_manifests()

    def test_fails_build_if_windows_does_not_use_utf8_for_python(self) -> None:
        self.runtime_returncode = 1
        with self.assertRaises(subprocess.CalledProcessError):
            self._patch_manifests()
