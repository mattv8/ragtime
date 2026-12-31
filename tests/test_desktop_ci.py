"""Contracts for unprivileged desktop PR validation. No installer or live services needed."""

import ast
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import yaml

from scripts import desktop_ci

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/desktop-ci.yml"
CHECK = ROOT / "scripts/desktop_ci.py"

HOST_TESTS = desktop_ci.HOST_TESTS


class HostTestReportTests(unittest.TestCase):
    """The Windows-only tests of the CAD helper must run, not be skipped."""

    def report(self, outcomes: dict[str, str], folder: str = "net48") -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        rows = "".join(f'<UnitTestResult testName="{name}" outcome="{outcome}" />' for name, outcome in outcomes.items())
        path = Path(directory.name) / "report.trx"
        path.write_text(
            '<TestRun xmlns="http://microsoft.com/schemas/VisualStudio/TeamTest/2010">'
            f"<Results>{rows}</Results><TestDefinitions><UnitTest>"
            f'<TestMethod codeBase="D:\\a\\bin\\Release\\{folder}\\Ragtime.SolidWorks.Core.Tests.dll" />'
            "</UnitTest></TestDefinitions></TestRun>",
            encoding="utf-8",
        )
        return path

    def test_accepts_only_a_complete_run_on_the_named_framework(self) -> None:
        required = desktop_ci.windows_host_tests(HOST_TESTS)
        self.assertEqual(len(required), 21)
        portable = "Ragtime.SolidWorks.Core.Tests.CopyFileIdentityTests.NonWindowsFailsClosed"
        passed = dict.fromkeys(required, "Passed") | {portable: "NotExecuted"}
        desktop_ci.check_host_tests(self.report(passed), HOST_TESTS, "net48")
        first = min(required)
        faults = {
            "skipped": passed | {first: "NotExecuted"},
            "failed": passed | {first: "Failed"},
            "missing": {name: outcome for name, outcome in passed.items() if name != first},
            "another skip": passed | {"Ragtime.SolidWorks.Core.Tests.WireTests.Other": "NotExecuted"},
        }
        for fault, outcomes in faults.items():
            with self.subTest(fault), self.assertRaises(ValueError):
                desktop_ci.check_host_tests(self.report(outcomes), HOST_TESTS, "net48")
        with self.assertRaisesRegex(ValueError, "net48"):
            desktop_ci.check_host_tests(self.report(passed, "net8.0"), HOST_TESTS, "net48")
        # The project folder is also called net48; only the output folder counts.
        with self.assertRaisesRegex(ValueError, "net48"):
            desktop_ci.check_host_tests(self.report(passed, "net48\\bin\\Release\\net8.0"), HOST_TESTS, "net48")

    def test_an_unreadable_test_marker_is_a_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "FileTests.cs"
            for text in ("", "[WindowsFact]\n[Trait]\npublic void Moved() {}"):
                source.write_text(text, encoding="utf-8")
                with self.subTest(text=text), self.assertRaises(ValueError):
                    desktop_ci.windows_host_tests(Path(directory))


class DesktopWorkflowTests(unittest.TestCase):
    def test_linux_launches_the_installed_window_as_the_disposable_user(self) -> None:
        steps = self.workflow()["jobs"]["native"]["steps"]
        launch = [step for step in steps if "desktop_ci_window.py" in step.get("run", "")]
        self.assertEqual({step["if"] for step in launch}, {"runner.os == 'macOS'", "runner.os == 'Linux'"})
        linux = next(step["run"] for step in launch if step["if"] == "runner.os == 'Linux'")
        self.assertIn("runuser -u desktop-ci", linux)
        self.assertIn("xvfb-run", linux)
        self.assertIn("dbus-run-session", linux)
        self.assertNotIn("|| true", linux)
        (windows_step,) = [step for step in steps if "desktop_ci_windows.ps1" in step.get("run", "")]
        self.assertEqual(windows_step.get("shell"), "pwsh")
        windows = (CHECK.parent / "desktop_ci_windows.ps1").read_text(encoding="utf-8")
        self.assertIn("scripts/desktop_ci_window.py", windows.split("if ($ProbeSid)", maxsplit=1)[0])
        launch_probe = windows[windows.index("$probe = Start-Process") : windows.index("if ($probe.ExitCode")]
        self.assertIn("-Credential $credential", launch_probe)
        self.assertIn("-LoadUserProfile", launch_probe)
        self.assertIn("-UseNewEnvironment", launch_probe)
        self.assertNotIn("-Environment", launch_probe)

    @unittest.skipUnless(shutil.which("pwsh"), "PowerShell is needed to exercise the secondary logon contract")
    def test_secondary_logon_rejects_inherited_environment_and_invalid_runner_context(self) -> None:
        # Exercise the isolated context check without running any Windows account operations.
        script = r"""
        $ErrorActionPreference = 'Stop'
        Set-StrictMode -Version Latest
        $parseErrors = $null
        $tree = [System.Management.Automation.Language.Parser]::ParseFile(
            (Resolve-Path scripts/desktop_ci_windows.ps1).Path, [ref]$null, [ref]$parseErrors)
        if ($parseErrors.Count -ne 0) { throw "Parse errors in desktop_ci_windows.ps1: $($parseErrors.Count)" }
        $starts = @($tree.FindAll({
            param($node)
            $node -is [System.Management.Automation.Language.CommandAst] -and $node.GetCommandName() -eq 'Start-Process'
        }, $true))
        if ($starts.Count -ne 1) { throw "Expected one Start-Process call, found $($starts.Count)" }
        $params = @($starts[0].CommandElements |
            Where-Object { $_ -is [System.Management.Automation.Language.CommandParameterAst] } |
            ForEach-Object { $_.ParameterName })
        foreach ($required in @('Credential', 'LoadUserProfile', 'UseNewEnvironment')) {
            if ($required -notin $params) { throw "Start-Process missing -$required" }
        }
        if ('Environment' -in $params) { throw 'Start-Process must not use -Environment' }
        $function = $tree.Find({
            param($node)
            $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Set-ProbeRunnerContext'
        }, $true)
        if (!$function) { throw 'Missing secondary logon context check' }
        $check = $function.Body.GetScriptBlock()
        $env:GITHUB_ACTIONS = $env:RUNNER_ENVIRONMENT = $null
        $env:GITHUB_WORKSPACE = 'parent-workspace'
        try { & $check 'true' 'github-hosted'; exit 2 } catch {}
        $env:GITHUB_WORKSPACE = $null
        try { & $check 'false' 'github-hosted'; exit 3 } catch {}
        try { & $check 'true' 'self-hosted'; exit 4 } catch {}
        if ($env:GITHUB_ACTIONS -or $env:RUNNER_ENVIRONMENT) { exit 5 }
        & $check 'true' 'github-hosted'
        if ($env:GITHUB_ACTIONS -cne 'true' -or $env:RUNNER_ENVIRONMENT -cne 'github-hosted') { exit 6 }

        $profileFn = $tree.Find({
            param($node)
            $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Assert-DisposableUserProfile'
        }, $true)
        if (!$profileFn) { throw 'Missing disposable user profile check' }
        $profileCheck = $profileFn.Body.GetScriptBlock()
        $expected = @{
            USERPROFILE  = '/fixture/disposable'
            APPDATA      = '/fixture/disposable/roaming'
            LOCALAPPDATA = '/fixture/disposable/local'
        }
        $env:USERPROFILE = '/FIXTURE/DISPOSABLE'
        $env:APPDATA = $expected.APPDATA
        $env:LOCALAPPDATA = $expected.LOCALAPPDATA
        & $profileCheck $expected

        $env:USERPROFILE = '/fixture/runneradmin'
        $msg = $null
        try { & $profileCheck $expected } catch { $msg = $_.Exception.Message }
        if ($msg -notlike '*USERPROFILE=mismatch*' -or $msg -like '*/fixture/runneradmin*' -or $msg -like '*/fixture/disposable*') { exit 7 }

        $env:USERPROFILE = $expected.USERPROFILE
        $env:APPDATA = $null
        $msg = $null
        try { & $profileCheck $expected } catch { $msg = $_.Exception.Message }
        if ($msg -notlike '*APPDATA=missing*' -or $msg -like '*/fixture/disposable*') { exit 8 }

        $env:APPDATA = $expected.APPDATA
        $emptyExpected = @{
            USERPROFILE  = $expected.USERPROFILE
            APPDATA      = $expected.APPDATA
            LOCALAPPDATA = ''
        }
        $msg = $null
        try { & $profileCheck $emptyExpected } catch { $msg = $_.Exception.Message }
        if ($msg -notlike '*LOCALAPPDATA=folder-missing*' -or $msg -like '*/fixture/disposable*') { exit 9 }

        $env:LOCALAPPDATA = $null
        $msg = $null
        try { & $profileCheck $emptyExpected } catch { $msg = $_.Exception.Message }
        if ($msg -notlike '*LOCALAPPDATA=both-missing*' -or $msg -like '*/fixture/disposable*') { exit 10 }
        """
        subprocess.run(["pwsh", "-NoProfile", "-NonInteractive", "-Command", script], cwd=ROOT, check=True, timeout=20)

    def workflow(self) -> dict[str, Any]:
        self.assertTrue(WORKFLOW.is_file(), "Desktop PR gate missing")
        return yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)

    def test_affected_inputs_cannot_hide_in_documentation_changes(self) -> None:
        for path in (
            "desktop/src-tauri/Cargo.lock",
            "dotnet/src/Agent/packages.lock.json",
            "ragtime/frontend/package-lock.json",
            "ragtime/solidworks/guidance/commands.md",
            "ragtime/core/database.py",
            "ragtime/search/inference/__init__.py",
            "tests/native_search/test_local.py",
            "scripts/benchmark_native_search.py",
            "desktop/packaging/sources.json",
            "prisma/schema.prisma",
            "prisma/migrations/fixture/migration.sql",
            ".github/workflows/desktop-ci.yml",
            "docker/Dockerfile",
            "pyproject.toml",
            "scripts/desktop_ci.py",
            "unknown\nrequired=false",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.scope(b"README.md\0" + path.encode() + b"\0"), b"required=true\n")
        self.assertEqual(self.scope(b"README.md\0CONTRIBUTING.md\0"), b"required=false\n")

    def scope(self, names: bytes) -> bytes:
        result = subprocess.run([sys.executable, str(CHECK), "scope"], input=names, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_only_read_only_hosted_validation_runs_for_prs(self) -> None:
        workflow = self.workflow()
        self.assertEqual(workflow["on"], {"pull_request": {"branches": ["beta", "main"]}})
        self.assertEqual(workflow["permissions"], {"contents": "read"})
        self.assertNotRegex(str(workflow).lower(), r"secrets[.\[]|id-token|github\.token|self-hosted|continue-on-error|signing_private_key")
        jobs = workflow["jobs"]
        matrix = jobs["native"]["strategy"]["matrix"]["include"]
        self.assertCountEqual(
            [(job["os"], job["target"]) for job in matrix],
            [("windows-2025", "windows-x64"), ("macos-15", "macos-arm64"), ("ubuntu-24.04", "linux-x64")],
        )
        self.assertEqual(jobs["native"]["container"], "${{ matrix.container || '' }}")
        self.assertEqual(jobs["native"]["env"]["MACOSX_DEPLOYMENT_TARGET"], "15.0")
        linux = next(job for job in matrix if job["target"] == "linux-x64")
        self.assertEqual([job["target"] for job in matrix if "container" in job], ["linux-x64"])
        self.assertEqual(set(linux["container"]), {"image", "options"})
        self.assertEqual(linux["container"]["options"], "--init")
        self.assertRegex(linux["container"]["image"], r"^python:3\.12-bookworm@sha256:[0-9a-f]{64}$")
        for name, job in jobs.items():
            self.assertNotIn("permissions", job)
            self.assertNotIn("environment", job)
            self.assertEqual(job["runs-on"], "${{ matrix.os }}" if name == "native" else "ubuntu-24.04")
            for step in job["steps"]:
                if "uses" not in step:
                    continue
                self.assertRegex(step["uses"], r"^actions/(checkout|setup-python|setup-node|setup-dotnet|upload-artifact)@[0-9a-f]{40}$")
                inputs = step.get("with", {})
                self.assertNotIn("cache", inputs)
                if step["uses"].startswith("actions/checkout@"):
                    self.assertEqual(inputs["persist-credentials"], "false")
                if step["uses"].startswith("actions/setup-node@"):
                    self.assertEqual(inputs["package-manager-cache"], "false")

    def test_only_successful_native_checks_can_upload_the_installer_with_its_sources(self) -> None:
        jobs = self.workflow()["jobs"]
        uploads = [(name, step) for name, job in jobs.items() for step in job["steps"] if step.get("uses", "").startswith("actions/upload-artifact@")]
        steps = jobs["native"]["steps"]
        self.assertEqual(uploads, [("native", steps[-1])])
        handoff, upload = steps[-2:]
        for step in (handoff, upload):
            self.assertEqual(step.get("if", "success()"), "success()")
        self.assertIn("desktop_ci.py handoff", handoff["run"])
        self.assertIn("${{ steps.built.outputs.manifest }}", handoff["run"])
        pin = next(i for i, step in enumerate(steps) if step.get("id") == "built")
        for check in ("desktop_ci_windows.ps1", "desktop_ci.py verify", "desktop_ci_window.py"):
            self.assertTrue(any(check in step.get("run", "") for step in steps[pin + 1 : -2]))
        options = upload["with"]
        self.assertIn("unsigned-test", options["name"])
        self.assertIn("${{ matrix.target }}", options["name"])
        self.assertEqual(options["retention-days"], "7")
        self.assertEqual(options["if-no-files-found"], "error")
        self.assertEqual(options.get("include-hidden-files", "false"), "false")
        # One folder with exactly the checked files: the runner may rewrite only the start of the value for a container.
        self.assertEqual(options["path"], "${{ runner.temp }}/desktop-test")

    def test_scripts_use_paths_that_exist_inside_the_linux_container(self) -> None:
        steps = self.workflow()["jobs"]["native"]["steps"]
        for step in steps:
            with self.subTest(step=step.get("name")):
                self.assertNotIn("runner.temp", step.get("run", ""))
        names = [step.get("name") for step in steps]
        trust = names.index("Let root in the Linux container read this checkout")
        self.assertEqual(steps[trust]["if"], "runner.os == 'Linux'")
        self.assertEqual(steps[trust]["run"], 'git config --global --add safe.directory "$GITHUB_WORKSPACE"')
        self.assertLess(trust, next(i for i, step in enumerate(steps) if "build.py --target" in step.get("run", "")))

    def test_windows_uses_the_installed_x64_visual_studio_toolchain(self) -> None:
        steps = self.workflow()["jobs"]["native"]["steps"]
        command = next(step["run"] for step in steps if "build.py --target windows-x64" in step.get("run", ""))
        self.assertIn("vswhere.exe", command)
        self.assertIn("Microsoft.VisualStudio.Component.VC.Tools.x86.x64", command)
        self.assertIn("VsDevCmd.bat", command)
        self.assertNotIn("2022", command)
        for step in steps:
            for line in step.get("run", "").splitlines():
                if line.startswith(("dotnet build ", "dotnet test ")):
                    self.assertIn("-p:RagtimeDesktop=true", line)

    def test_gate_requires_all_results_unless_scope_confirms_a_skip(self) -> None:
        jobs = self.workflow()["jobs"]
        gate = jobs["gate"]
        self.assertEqual(gate["if"], "always()")
        self.assertCountEqual(gate["needs"], set(jobs) - {"gate"})
        step = gate["steps"][0]
        expected = {"SCOPE": "success", "REQUIRED": "true", "CHECKS": "success", "NATIVE": "success"}

        def gate_status(values: dict[str, str]) -> int:
            return subprocess.run(["bash", "-eu", "-c", step["run"]], env=values, capture_output=True).returncode

        self.assertEqual(gate_status(expected), 0)
        skipped = dict(expected, REQUIRED="false", CHECKS="skipped", NATIVE="skipped")
        self.assertEqual(gate_status(skipped), 0)
        for baseline in (expected, skipped):
            for key in expected:
                for value in ("failure", "cancelled", "skipped", "", "false", "true", "success"):
                    if value != baseline[key]:
                        with self.subTest(key=key, value=value, baseline=baseline):
                            self.assertNotEqual(gate_status(baseline | {key: value}), 0)

    def test_windows_checks_the_interop_loader_with_the_real_framework(self) -> None:
        steps = self.workflow()["jobs"]["native"]["steps"]
        names = [step.get("name") for step in steps]
        (check,) = [step for step in steps if "desktop_ci_interop.ps1" in step.get("run", "")]
        self.assertEqual((check["if"], check["shell"]), ("runner.os == 'Windows'", "powershell"))
        self.assertLess(names.index("SolidWorks Host Tests"), names.index(check["name"]))
        script = (ROOT / "scripts/desktop_ci_interop.ps1").read_text(encoding="ascii")
        for code in ("bad_signature", "not_registered", "registration_unusable", "file_missing"):
            self.assertIn(f"'{code}'", script)
        for scenario in ("installed", "cached"):
            self.assertIn(f"Invoke-Scenario '{scenario}'", script)
        self.assertLess(script.index("$cache.GacRemove("), script.index("Assert-CleanMachine $classes\n"))
        self.assertLess(names.index(check["name"]), names.index("Assemble the unsigned installer (Windows MSVC x64)"))

    def test_windows_runs_the_file_guard_tests_on_both_runtimes(self) -> None:
        steps = {step.get("name"): step for step in self.workflow()["jobs"]["native"]["steps"]}
        for name, framework in (("SolidWorks Host Tests", "net8.0"), ("SolidWorks file guard tests on .NET Framework 4.8", "net48")):
            with self.subTest(name=name):
                self.assertEqual(steps[name]["if"], "runner.os == 'Windows'")
                run = steps[name]["run"]
                self.assertIn(f"desktop_ci.py host-tests {framework} ", run)
                self.assertLess(run.index("dotnet test "), run.index("host-tests"))
        project = (ROOT / "desktop/packaging/tests/net48/Ragtime.SolidWorks.Core.Tests.csproj").read_text(encoding="utf-8")
        for file in sorted({name.split(".")[-2] for name in desktop_ci.windows_host_tests(HOST_TESTS)}):
            self.assertIn(f"/{file}.cs", project)

    def test_windows_lists_every_name_the_test_user_looked_up(self) -> None:
        script = (ROOT / "scripts/desktop_ci_windows.ps1").read_text(encoding="utf-8")
        start, probe, report = (script.index(text) for text in ("Start-NameWatch\n    $probe", "$probe = Start-Process", "Write-NameWatch $sid"))
        self.assertLess(start, probe)
        self.assertLess(probe, report)
        # A failed probe is the cause to report, even when the watch then has nothing to show.
        self.assertIn("try { Write-NameWatch $sid } finally { if ($probe.ExitCode -ne 0) { throw ", script)
        self.assertEqual(script.count("ragtime-watch-selftest.invalid"), 2)
        self.assertIn("if (-not $proven) { throw ", script)
        for host in desktop_ci.TELEMETRY_HOSTS:
            self.assertIn(f"'{host}'", script)

    def test_linux_packages_come_from_one_checked_snapshot(self) -> None:
        steps = self.workflow()["jobs"]["native"]["steps"]
        names = [step.get("name") for step in steps]
        install = next(step["run"] for step in steps if step.get("name") == "Install native tools on Debian 12")
        order = ["linux_packages.py sources", "linux_packages.py settings", "apt-get update", "apt-get install", "linux_packages.py check"]
        positions = [install.index(command) for command in order]
        self.assertEqual(positions, sorted(positions))
        self.assertNotIn("appindicator", install)
        self.assertEqual(
            install.count("apt-get "), install.count("timeout 900 apt-get ") + install.count("timeout 900 env DEBIAN_FRONTEND=noninteractive apt-get ")
        )
        self.assertLess(names.index("Install native tools on Debian 12"), names.index("Assemble the Linux installer or ad-hoc macOS app and DMG"))

    def test_windows_verification_has_no_direct_administrator_route(self) -> None:
        steps = self.workflow()["jobs"]["native"]["steps"]
        verifiers = [step for step in steps if "desktop_ci.py verify" in step.get("run", "")]
        self.assertEqual({step.get("if") for step in verifiers}, {"runner.os == 'macOS'", "runner.os == 'Linux'"})
        windows = [step for step in steps if "desktop_ci_windows.ps1" in step.get("run", "")]
        self.assertEqual([step.get("if") for step in windows], ["runner.os == 'Windows'"])
        self.assertFalse(any("RAGTIME_DESKTOP_TEST_PAYLOAD" in step.get("env", {}) for step in steps))


class DesktopReleaseInputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.lock = self.root / "desktop/packaging/sources.json"
        self.lock.parent.mkdir(parents=True)
        self.wheels = self.lock.parent / "locks/linux-x64.txt"
        self.wheels.parent.mkdir()
        wheels = ("psycopg", "psycopg-binary", "psycopg2-binary", "python-tds", "pyopenssl", "pymysql", "pymssql", "sqlglot", "tokenizers", "onnxruntime")
        self.wheels.write_text("".join(f"{name}==3.3.11 \\\n    --hash=sha256:{'ab' * 32}\n" for name in wheels), encoding="utf-8")
        self.sources: dict[str, Any] = {
            "common": {
                "model": self.source("https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/abc/onnx/model.onnx"),
                "tokenizer": self.source("https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/abc/tokenizer.json"),
                "model_license": self.source("https://raw.githubusercontent.com/FlagOpen/FlagEmbedding/abc/LICENSE"),
                "pgvector": self.source("https://codeload.github.com/pgvector/pgvector/tar.gz/refs/tags/v0.8.1"),
                "cl100k_base": self.source("https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"),
            },
            "linux-x64": {
                "python": self.source(
                    "https://github.com/astral-sh/python-build-standalone/releases/download/2026/cpython-3.12-x86_64-unknown-linux-gnu.tar.gz"
                ),
                "postgres": self.source("https://github.com/theseus-rs/postgresql-binaries/releases/download/18/postgresql-18-x86_64-unknown-linux-gnu.tar.gz"),
                "schema_engine": self.source("https://binaries.prisma.sh/all_commits/abc/debian-openssl-3.0.x/schema-engine.gz"),
            },
        }

    @staticmethod
    def source(url: str) -> dict[str, str]:
        return {"url": url, "version": "abc", "sha256": "a1" * 32}

    def validate(self) -> subprocess.CompletedProcess[bytes]:
        self.lock.write_text(json.dumps(self.sources), encoding="utf-8")
        return subprocess.run([sys.executable, str(CHECK), "inputs", "linux-x64"], cwd=self.root, capture_output=True)

    def test_rejects_wrong_platform_private_or_ambiguous_downloads_before_acquisition(self) -> None:
        valid = self.validate()
        self.assertEqual(valid.returncode, 0, valid.stderr)
        native = self.sources["linux-x64"]
        pg = native["postgres"]
        for change in (
            {"url": pg["url"].replace("x86_64-unknown-linux-gnu", "aarch64-apple-darwin")},
            {"url": pg["url"].replace("github.com", "github.com.example.org")},
            {"url": pg["url"].replace("github.com", "example@github.com")},
            {"url": pg["url"].replace("theseus-rs", "unreviewed")},
            {"url": pg["url"] + "?token=fixture"},
            {"filename": "../postgres.zip"},
            {"filename": "model.onnx"},
            {"sha256": "pending"},
        ):
            with self.subTest(change=change):
                native["postgres"] = pg | change
                result = self.validate()
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn(b"token=fixture", result.stderr)
        native["postgres"] = pg
        del native["schema_engine"]
        self.assertNotEqual(self.validate().returncode, 0)

    def test_python_lock_must_be_complete_and_hash_checked(self) -> None:
        package = self.wheels.read_text(encoding="utf-8")
        self.assertEqual(self.validate().returncode, 0)
        for extra in ("other>=1\n", "other==2\n", "--index-url https://example.org\n", "-r ../unsafe.txt\n", "other @ file:///fixture\n"):
            with self.subTest(extra=extra):
                self.wheels.write_text(package + extra, encoding="utf-8")
                self.assertNotEqual(self.validate().returncode, 0)

    def test_excludes_conflicting_onnx_distributions_even_when_hashed(self) -> None:
        original = self.wheels.read_text(encoding="utf-8")
        for name in ("onnxruntime-gpu", "onnxruntime_directml", "ONNXRUNTIME.Other"):
            with self.subTest(name=name):
                self.wheels.write_text(original + f"{name}==3.3.11 --hash=sha256:{'ff' * 32}\n", encoding="utf-8")
                self.assertNotEqual(self.validate().returncode, 0)

    def test_rejects_an_unselected_or_duplicate_ort_install_before_import(self) -> None:
        for names in (["onnxruntime_gpu"], ["onnxruntime", "onnxruntime"], ["onnxruntime", "onnxruntime-directml"]):
            wheels = [Mock() for _ in names]
            for wheel, name in zip(wheels, names, strict=True):
                wheel.name = name
            with (
                self.subTest(names=names),
                patch.object(desktop_ci.importlib.util, "find_spec", return_value=None),
                patch.object(desktop_ci.importlib.metadata, "distributions", return_value=wheels),
                patch.object(desktop_ci, "check_wheel_lock", return_value={"onnxruntime": "1.28.0"}),
                self.assertRaisesRegex(ValueError, "ONNX Runtime distribution"),
            ):
                desktop_ci.check_python_packages("linux-x64")

    def test_rehashing_a_substituted_model_does_not_override_source_pins(self) -> None:
        payload = self.root / "payload"
        models = payload / "models"
        models.mkdir(parents=True)
        for key, filename in (
            ("model", "model.onnx"),
            ("tokenizer", "tokenizer.json"),
            ("model_license", "FlagEmbedding-LICENSE"),
            ("cl100k_base", "cl100k_base.tiktoken"),
        ):
            (models / filename).write_bytes(b"expected")
            self.sources["common"][key]["sha256"] = hashlib.sha256(b"expected").hexdigest()
        self.lock.write_text(json.dumps(self.sources), encoding="utf-8")
        shutil.copy2(self.lock, payload / "sources.json")
        desktop_ci.verify_payload_pins(payload, self.lock)
        (models / "model.onnx").write_bytes(b"substituted")
        with self.assertRaises(ValueError):
            desktop_ci.verify_payload_pins(payload, self.lock)
        self.sources["common"]["model"]["sha256"] = hashlib.sha256(b"substituted").hexdigest()
        (payload / "sources.json").write_text(json.dumps(self.sources), encoding="utf-8")
        with self.assertRaises(ValueError):
            desktop_ci.verify_payload_pins(payload, self.lock)

    def test_hashed_legacy_wheels_and_mixed_driver_versions_fail(self) -> None:
        lock = self.wheels.read_text(encoding="utf-8")
        self.assertEqual(self.validate().returncode, 0)
        for legacy in ("prisma", "nodeenv", "prisma-client-py"):
            with self.subTest(legacy=legacy):
                self.wheels.write_text(lock + f"{legacy}==1.2.3 --hash=sha256:{'aa' * 32}\n", encoding="utf-8")
                self.assertNotEqual(self.validate().returncode, 0)
        for change in ("other==3.3.11", "psycopg-binary==3.3.10"):
            self.wheels.write_text(lock.replace("psycopg-binary==3.3.11", change), encoding="utf-8")
            self.assertNotEqual(self.validate().returncode, 0)
        for missing in ("python-tds", "pymssql", "onnxruntime"):
            with self.subTest(missing=missing):
                self.wheels.write_text(lock.replace(missing, "other"), encoding="utf-8")
                self.assertNotEqual(self.validate().returncode, 0)
        self.wheels.write_text(lock, encoding="utf-8")
        self.sources["linux-x64"]["node"] = self.source("https://nodejs.org/dist/v22/node-v22-linux-x64.tar.gz")
        self.assertNotEqual(self.validate().returncode, 0)

    def test_driver_and_shared_types_switch_together(self) -> None:
        (self.root / "core").mkdir()
        (self.root / "indexer").mkdir()
        database = self.root / "core/database.py"
        app = self.root / "application.py"
        routes = self.root / "indexer/routes.py"
        database.write_text("from ragtime.desktop_query_engine import DesktopQueryEngine\n", encoding="utf-8")
        app.write_text("from prisma.models import User\n", encoding="utf-8")
        routes.write_text("from prisma import Json\n", encoding="utf-8")
        (self.root / "desktop_db_types.py").write_text("from ragtime.desktop_db import DesktopDatabase as Prisma\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            desktop_ci.check_database_graph(self.root)
        routes.write_text("from ragtime.desktop_db_types import Json\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            desktop_ci.check_database_graph(self.root)
        database.write_text("from ragtime.desktop_db_types import Prisma\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            desktop_ci.check_database_graph(self.root)
        app.write_text("from ragtime.desktop_db_types import User\n", encoding="utf-8")
        desktop_ci.check_database_graph(self.root)
        routes.write_text("from ragtime.desktop_db_types import User\nfrom prisma import Json\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            desktop_ci.check_database_graph(self.root)
        routes.write_text("from ragtime.desktop_db_types import Json as ModelJson\n", encoding="utf-8")
        desktop_ci.check_database_graph(self.root)
        database.write_text("from ragtime.desktop_db_types import Prisma\nfrom ragtime.desktop_query_engine import DesktopQueryEngine\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            desktop_ci.check_database_graph(self.root)

    def test_macos_dylib_must_not_raise_the_application_floor(self) -> None:
        desktop_ci.check_macos_floor("    minos 14.5\n    minos 15.0\n")
        for output in ("    minos 15.0\n   minos 26.0\n", "   minos 15.1\n", ""):
            with self.assertRaises(ValueError):
                desktop_ci.check_macos_floor(output)

    def test_skipped_or_empty_packaged_suite_cannot_pass(self) -> None:
        suite = self.root / "test_synthetic.py"
        suite.write_text("import unittest\nclass Fixture(unittest.TestCase):\n    def test_model(self): self.skipTest('missing runtime')\n", encoding="utf-8")
        with self.assertRaises(subprocess.CalledProcessError):
            desktop_ci.run_packaged_test(Path(sys.executable), suite, {})
        suite.write_text("", encoding="utf-8")
        with self.assertRaises(subprocess.CalledProcessError):
            desktop_ci.run_packaged_test(Path(sys.executable), suite, {})
        suite.write_text("import unittest\nclass Fixture(unittest.TestCase):\n    def test_model(self): self.assertTrue(True)\n", encoding="utf-8")
        desktop_ci.run_packaged_test(Path(sys.executable), suite, {})

    def test_check_service_reports_every_failed_suite_but_stops_after_a_timeout(self) -> None:
        suites = [self.root / name for name in ("first.py", "second.py", "third.py")]
        launch = subprocess.CompletedProcess([], 1, stdout=b'{"event":"error","code":"launch_context"}')
        failed, stuck = subprocess.CalledProcessError(1, "suite"), subprocess.TimeoutExpired("suite", 1)
        for outcomes, expected, ran in (
            ([failed, None, failed], r"first\.py, third\.py$", 3),
            ([failed, stuck, None], r"first\.py, second\.py timed out, later suites did not run$", 2),
        ):
            with (
                self.subTest(expected=expected),
                patch.object(desktop_ci, "required_suites", return_value=suites),
                patch.object(desktop_ci, "verify_schema"),
                patch.object(subprocess, "run", side_effect=[None, launch]),
                patch.object(desktop_ci, "run_packaged_test", side_effect=outcomes) as run,
            ):
                with self.assertRaisesRegex(ValueError, expected):
                    desktop_ci.check_service(self.root, "macos-arm64")
                self.assertEqual([call.args[1] for call in run.call_args_list], suites[:ran])

    def test_the_long_suites_get_more_time_than_the_others(self) -> None:
        limits = {}
        with patch.object(subprocess, "run") as run:
            for name in ("recovery", "recovery_crash", "storage", "folders"):
                desktop_ci.run_packaged_test(Path(sys.executable), self.root / f"test_desktop_{name}.py", {})
                limits[name] = run.call_args.kwargs["timeout"]
        self.assertEqual(limits, {"recovery": 900, "recovery_crash": 900, "storage": 900, "folders": 300})

    def test_only_the_named_storage_cases_may_skip_and_only_on_windows(self) -> None:
        expected = desktop_ci.expected_skips("test_desktop_storage", "nt")
        self.assertEqual(len(expected), 6)
        self.assertEqual(desktop_ci.expected_skips("test_desktop_storage", "posix"), {})
        self.assertEqual(desktop_ci.expected_skips("test_desktop_recovery", "nt"), {})
        tree = ast.parse(Path("tests/test_desktop_storage.py").read_text(encoding="utf-8"))
        posix_only = {
            f"test_desktop_storage.{case.name}.{test.name}": ast.literal_eval(mark.args[1])
            for case in tree.body
            if isinstance(case, ast.ClassDef)
            for test in case.body
            if isinstance(test, ast.FunctionDef | ast.AsyncFunctionDef)
            for mark in test.decorator_list
            if isinstance(mark, ast.Call) and "posix" in ast.unparse(mark.args[0])
        }
        self.assertEqual(posix_only, expected)

        def result(skips: dict[str, str]) -> unittest.TestResult:
            outcome = unittest.TestResult()
            outcome.testsRun = desktop_ci.REQUIRED_CASES["storage"]
            for name, reason in skips.items():
                outcome.addSkip(Mock(id=Mock(return_value=name)), reason)
            return outcome

        name = next(iter(expected))
        self.assertTrue(desktop_ci.suite_passed(result(expected), "test_desktop_storage", "nt"))
        self.assertTrue(desktop_ci.suite_passed(result({}), "test_desktop_storage", "posix"))
        rejected = {
            "other platform": (expected, "posix"),
            "one more": (expected | {"test_desktop_storage.DesktopStorageTests.test_other": expected[name]}, "nt"),
            "one missing": ({key: value for key, value in expected.items() if key != name}, "nt"),
            "other reason": (expected | {name: "Requires a disposable local desktop payload"}, "nt"),
        }
        for label, (skips, system) in rejected.items():
            with self.subTest(label):
                self.assertFalse(desktop_ci.suite_passed(result(skips), "test_desktop_storage", system))

    def test_maintained_suite_excludes_only_server_and_explicit_pilot_comparison(self) -> None:
        suite = self.root / "test_desktop_db.py"
        fixture = """import unittest
class PrivateConnectionTests(unittest.TestCase):
    def test_server_exports_keep_generated_client_objects(self): self.fail('server-only')
class DesktopDatabaseTests(unittest.TestCase):
    def test_typed_state_and_raw_results_match_separate_pilot_profile(self): self.fail('pilot-only')
"""
        names = [f"test_mandatory_{number}" for number in range(desktop_ci.REQUIRED_CASES["db"])]
        fixture += "".join(f"    def {name}(self): pass\n" for name in names)
        suite.write_text(fixture, encoding="utf-8")
        desktop_ci.run_packaged_test(Path(sys.executable), suite, {})
        suite.write_text(fixture.replace(": pass", ": self.skipTest('missing driver')", 1), encoding="utf-8")
        with self.assertRaises(subprocess.CalledProcessError):
            desktop_ci.run_packaged_test(Path(sys.executable), suite, {})
        suite.write_text(fixture.replace(f"    def {names[-1]}(self): pass\n", ""), encoding="utf-8")
        with self.assertRaises(subprocess.CalledProcessError):
            desktop_ci.run_packaged_test(Path(sys.executable), suite, {})

    def test_verifier_child_receives_writable_working_directory_as_all_temp_roots(self) -> None:
        suite = self.root / "test_environment.py"
        suite.write_text(
            """import os, tempfile, unittest
from pathlib import Path
class Workspace(unittest.TestCase):
    def test_paths(self):
        cwd = Path.cwd()
        for name in ("TEMP", "TMP", "TMPDIR"):
            self.assertEqual(Path(os.environ[name]).resolve(), cwd)
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(Path(directory).resolve().parent, cwd)
            (Path(directory) / "fixture.txt").write_text("test")
""",
            encoding="utf-8",
        )
        desktop_ci.run_packaged_test(Path(sys.executable), suite, {key: "hidden/AppData" for key in ("TEMP", "TMP", "TMPDIR")})

    def test_maintained_gate_requires_queue_dispatch_activation_and_recovery_suites(self) -> None:
        for target in ("macos-arm64", "linux-x64", "windows-x64"):
            files = desktop_ci.required_suites(ROOT / "tests", target)
            for suite in ("db_queue", "dispatch", "activation", "recovery_crash"):
                name = f"test_desktop_{suite}.py"
                self.assertIn(ROOT / "tests" / name, files)
                directory = self.root / target / name
                directory.mkdir(parents=True)
                for path in files:
                    if path.name != name:
                        (directory / path.name).touch()
                with self.subTest(target=target, missing=name), self.assertRaises(FileNotFoundError):
                    desktop_ci.required_suites(directory, target)

    def test_incomplete_queue_and_recovery_suites_cannot_report_success(self) -> None:
        for name, required in (
            ("db_queue", 7),
            ("dispatch", 1),
            ("activation", 2),
            ("recovery", 135),
            ("recovery_crash", 17),
            ("storage", 35),
            ("embeddings", 26),
            ("tokenization", 3),
            ("folder_store", 5),
            ("folders", 28),
            ("windows_files", 7),
            ("solidworks", 23),
        ):
            suite = self.root / f"test_desktop_{name}.py"
            tests = ["import unittest", "class Cases(unittest.TestCase):"]
            tests.extend(f"    def test_{number}(self): pass" for number in range(required))
            suite.write_text("\n".join(tests[:-1] + ["    pass"]), encoding="utf-8")
            with self.subTest(name=name), self.assertRaises(subprocess.CalledProcessError):
                desktop_ci.run_packaged_test(Path(sys.executable), suite, {})
            suite.write_text("\n".join(tests).replace(": pass", ": self.skipTest('required')"), encoding="utf-8")
            with self.subTest(name=name, skipped=True), self.assertRaises(subprocess.CalledProcessError):
                desktop_ci.run_packaged_test(Path(sys.executable), suite, {})
            suite.write_text("\n".join(tests), encoding="utf-8")
            desktop_ci.run_packaged_test(Path(sys.executable), suite, {})


class DesktopInstallerTests(unittest.TestCase):
    revision = "be" * 20

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "desktop"
        self.root.mkdir()
        self.payload = self.root / "payload"
        self.packages = self.root / "packages"
        self.packages.mkdir()
        self.installer = self.packages / "Ragtime_0.1.0_x64-setup.exe"
        self.installer.write_bytes(b"synthetic package")
        for path in (
            "python/python.exe",
            "python/Lib/site-packages/ragtime/desktop.py",
            "python/Lib/site-packages/ragtime/desktop_db.py",
            "python/Lib/site-packages/ragtime/desktop_db_types.py",
            "python/Lib/site-packages/ragtime/desktop_db_driver.py",
            "python/Lib/site-packages/ragtime/search/__init__.py",
            "python/Lib/site-packages/ragtime/search/contracts.py",
            "python/Lib/site-packages/ragtime/search/extraction/__init__.py",
            "python/Lib/site-packages/ragtime/search/extraction/code.py",
            "python/Lib/site-packages/ragtime/search/indexing.py",
            "python/Lib/site-packages/ragtime/search/inference/__init__.py",
            "python/Lib/site-packages/ragtime/search/local.py",
            "python/Lib/site-packages/ragtime/search/policy.py",
            "python/Lib/site-packages/ragtime/search/retrieval/__init__.py",
            "python/Lib/site-packages/ragtime/search/scheduler.py",
            "python/Lib/site-packages/ragtime/search/storage.py",
            "python/Lib/site-packages/psycopg/__init__.py",
            "python/Lib/site-packages/psycopg_binary/__init__.py",
            "pg/bin/postgres.exe",
            "pg/bin/pg_ctl.exe",
            "pg/bin/initdb.exe",
            "pg/lib/vector.dll",
            "prisma/schema.prisma",
            "prisma/migrations/migration_lock.toml",
            "prisma/migrations/001_fixture/migration.sql",
            "engine/schema-engine.exe",
            "models/model.onnx",
            "models/tokenizer.json",
            "models/FlagEmbedding-LICENSE",
            "models/cl100k_base.tiktoken",
            "solidworks/ragtime-solidworks-host.exe",
            "solidworks/ragtime-solidworks-host.exe.config",
            "solidworks/Ragtime.SolidWorks.Core.dll",
            "solidworks/Ragtime.SolidWorks.Runtime.dll",
            "solidworks/Ragtime.SolidWorks.Readers.dll",
            "solidworks/Ragtime.SolidWorks.Pdm.dll",
            "solidworks/Ragtime.SolidWorks.Scripting.dll",
            "solidworks/Newtonsoft.Json.dll",
            "solidworks/LICENSES.txt",
        ):
            file = self.payload / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(path, encoding="utf-8")
        self.sources = self.root / "third-party-sources.tar"
        self.sources.write_bytes(b"fixture source archive")
        self.notices = self.payload / "THIRD-PARTY-NOTICES"
        self.notices.write_text(
            f"Source: third-party-sources.tar (SHA-256: {self.entry(self.sources)['sha256']})\n"
            "Component\tVersion\tLicense\tLicense files\nExample\t1\tMIT\tsolidworks/LICENSES.txt\n",
            encoding="utf-8",
        )

    @staticmethod
    def entry(file: Path) -> dict[str, Any]:
        data = file.read_bytes()
        return {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}

    def manifest(self) -> dict[str, Any]:
        seal = self.payload / "resources.json"
        inventory = [{"path": p.relative_to(self.payload).as_posix(), **self.entry(p)} for p in self.payload.rglob("*") if p.is_file() and p != seal]
        seal.write_text(json.dumps(inventory), encoding="utf-8")
        return {
            "version": "0.1.0",
            "revision": self.revision,
            "target": "windows-x64",
            "artifacts": [{"filename": self.installer.name, **self.entry(self.installer)}],
            "payload": [*inventory, {"path": seal.name, **self.entry(seal)}],
        }

    def verify(self, manifest: dict[str, Any]) -> Path:
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return desktop_ci.verify_manifest(self.root, "windows-x64", self.revision)

    def handoff(self, digest: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-I", "-B", str(CHECK), "handoff", "windows-x64", str(self.root), self.revision, digest],
            capture_output=True,
            text=True,
        )

    def test_handoff_keeps_only_installer_checksum_and_original_manifest(self) -> None:
        self.verify(self.manifest())
        manifest = self.root / "manifest.json"
        for name in ("lifecycle.exe", "verification-roots.json", "private.log"):
            (self.root / name).write_bytes(b"not public")
        digest = self.entry(manifest)["sha256"]
        result = self.handoff(digest)
        self.assertEqual(result.returncode, 0, result.stderr)
        handoff = self.root.with_name("desktop-test")
        self.assertCountEqual([file.name for file in handoff.iterdir()], ["test", "third-party-sources.tar"])
        self.assertEqual((handoff / self.sources.name).read_bytes(), b"fixture source archive")
        handoff = handoff / "test"
        self.assertCountEqual([file.name for file in handoff.iterdir()], [self.installer.name, "manifest.json", "SHA256SUMS"])
        self.assertEqual((handoff / "manifest.json").read_bytes(), manifest.read_bytes())
        self.assertEqual((handoff / self.installer.name).read_bytes(), self.installer.read_bytes())
        self.assertEqual((handoff / "SHA256SUMS").read_bytes(), f"{self.entry(self.installer)['sha256']}  {self.installer.name}\n".encode())
        self.assertNotEqual(self.handoff(digest).returncode, 0)

    def test_handoff_refuses_missing_or_mismatched_sources(self) -> None:
        self.verify(self.manifest())
        digest = self.entry(self.root / "manifest.json")["sha256"]
        self.sources.unlink()
        self.assertNotEqual(self.handoff(digest).returncode, 0)
        self.sources.write_bytes(b"different sources")
        self.assertNotEqual(self.handoff(digest).returncode, 0)
        self.assertFalse(self.root.with_name("desktop-test").exists())

    def test_resealed_notice_must_reference_real_nonempty_license_texts(self) -> None:
        original = self.notices.read_text()
        for path in ("../outside", "missing", "/etc/passwd", "empty", "C:\\other", "THIRD-PARTY-NOTICES"):
            (self.payload / "empty").touch()
            self.notices.write_text(original.replace("solidworks/LICENSES.txt", path))
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.verify(self.manifest())

    def test_handoff_rejects_installers_changed_after_checks_even_with_a_replaced_manifest(self) -> None:
        self.verify(self.manifest())
        digest = self.entry(self.root / "manifest.json")["sha256"]
        self.installer.write_bytes(b"other package")
        self.assertNotEqual(self.handoff(digest).returncode, 0)
        self.verify(self.manifest())
        self.assertNotEqual(self.handoff(digest).returncode, 0)

    def test_single_installer_is_bound_to_target_revision_and_bytes(self) -> None:
        manifest = self.manifest()
        self.assertEqual(self.verify(manifest), self.installer)
        invalid: list[dict[str, Any]] = [{"target": "macos-arm64"}, {"revision": "cd" * 20}, {"artifacts": []}, {"payload": manifest["payload"] * 2}]
        for change in invalid:
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                self.verify(manifest | change)
        for metadata in ({"filename": "../fixture.exe"}, {"sha256": "a" * 64}, {"size": 0}):
            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                self.verify(manifest | {"artifacts": [manifest["artifacts"][0] | metadata]})
        (self.packages / "stale-setup.exe").write_bytes(b"stale")
        with self.assertRaises(ValueError):
            self.verify(manifest)

    def test_even_a_rehashed_incomplete_or_private_payload_is_rejected(self) -> None:
        for name in (
            "pg/lib/vector.dll",
            "models/tokenizer.json",
            "python/Lib/site-packages/ragtime/search/extraction/code.py",
            "python/Lib/site-packages/ragtime/search/inference/__init__.py",
            "python/Lib/site-packages/ragtime/search/indexing.py",
            "python/Lib/site-packages/ragtime/search/retrieval/__init__.py",
            "python/Lib/site-packages/ragtime/search/local.py",
            "solidworks/Ragtime.SolidWorks.Pdm.dll",
            "prisma/migrations/001_fixture/migration.sql",
            "engine/schema-engine.exe",
            "python/Lib/site-packages/psycopg_binary/__init__.py",
        ):
            original = self.payload / name
            saved = original.read_bytes()
            original.unlink()
            with self.subTest(missing=name), self.assertRaises(ValueError):
                self.verify(self.manifest())
            original.write_bytes(saved)
        for name in (".env", "python/.sessions/scratch", "pg/.data/secret", "solidworks/EPDM.Interop.epdm.dll"):
            extra = self.payload / name
            extra.parent.mkdir(exist_ok=True)
            extra.write_bytes(b"synthetic")
            with self.subTest(extra=name), self.assertRaises(ValueError):
                self.verify(self.manifest())
            extra.unlink()

    def test_search_package_must_be_installed_beside_the_desktop_service(self) -> None:
        misplaced = self.payload / "python/other/site-packages/ragtime/search"
        misplaced.parent.mkdir(parents=True)
        (self.payload / "python/Lib/site-packages/ragtime/search").rename(misplaced)
        with self.assertRaisesRegex(ValueError, "search"):
            self.verify(self.manifest())

    def test_resealed_payload_cannot_ship_bridge_or_generated_client(self) -> None:
        for name in (
            "engine/Node.exe",
            "other/bin/node",
            "other/query-bridge.cjs",
            "engine/libquery_engine.node",
            "python/bin/query-engine-debian-openssl-3.0.x",
            "python/Lib/site-packages/prisma/client.py",
            "python/Lib/site-packages/prisma-0.15.0.dist-info/METADATA",
            "python/Lib/site-packages/ragtime/desktop_query_engine.py",
            "python/Lib/site-packages/node_modules/fixture/index.js",
        ):
            extra = self.payload / name
            extra.parent.mkdir(parents=True, exist_ok=True)
            extra.write_bytes(b"synthetic")
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.verify(self.manifest())
            extra.unlink()

    def test_agent_allows_only_current_publish_files_and_pinned_dependencies(self) -> None:
        agent = self.payload / "solidworks"
        deps = ["Newtonsoft.Json.dll"]
        pins = self.root / "third-party-hashes.txt"
        lines = [f"{self.entry(agent / name)['sha256']}  {name}\n" for name in deps]
        pins.write_text("".join(lines), encoding="utf-8")
        shutil.copy2(agent / "LICENSES.txt", self.root / "LICENSES.txt")
        desktop_ci.verify_windows_host(agent, self.root)
        for name in ("EPDM.Interop.epdm.dll", "SolidWorks.Interop.sldworks.dll", "stale.exe", "stale.pdb", "extra.config"):
            extra = agent / name
            extra.write_bytes(b"stale")
            with self.subTest(extra=name), self.assertRaises(ValueError):
                desktop_ci.verify_windows_host(agent, self.root)
            extra.unlink()
        for name in [*deps, "LICENSES.txt"]:
            original = (agent / name).read_bytes()
            (agent / name).write_bytes(b"replaced")
            with self.subTest(name=name), self.assertRaises(ValueError):
                desktop_ci.verify_windows_host(agent, self.root)
            (agent / name).write_bytes(original)
        pins.write_text("".join(lines[:-1]), encoding="utf-8")
        with self.assertRaises(ValueError):
            desktop_ci.verify_windows_host(agent, self.root)

    def test_rejects_a_library_that_uploads_telemetry(self) -> None:
        desktop_ci.check_telemetry(self.payload)
        cases = [("mobile.events.data.microsoft.com", "ascii"), ("mobile.events.data.microsoft.com", "utf-16-le"), ("o1.ingest.sentry.io", "ascii")]
        for host, encoding in cases:
            library = self.payload / "python/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"
            library.parent.mkdir(parents=True, exist_ok=True)
            library.write_bytes(b"\0" * 100 + f"https://{host}/1.0".encode(encoding) + b"\0")
            with self.subTest(host=host, encoding=encoding), self.assertRaisesRegex(ValueError, "onnxruntime.dll"):
                desktop_ci.check_telemetry(self.payload)

    def test_rejects_webview_installers_and_cad_interops_anywhere(self) -> None:
        for name in ("MicrosoftEdgeWebView2RuntimeInstallerX64.exe", "MicrosoftEdgeWebview2Setup.exe", "solidworks.INTEROP.any.Dll", "EPDMExtra.DLL"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                desktop_ci.check_runtime_path(Path("$PLUGINSDIR") / name)

    def test_executable_or_generated_packages_outside_payload_also_fail(self) -> None:
        application = self.root / "app"
        payload = application / "Contents/Resources/payload"
        payload.mkdir(parents=True)
        (application / "Contents/MacOS").mkdir()
        (application / "Contents/MacOS/ragtime-desktop").write_bytes(b"synthetic")
        desktop_ci.check_application_tree(application, payload)
        for name in ("Contents/MacOS/node", "tools/prisma.exe", "vendor/prisma/client.py", "usr/lib/query-bridge.cjs"):
            path = application / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic")
            with self.subTest(name=name), self.assertRaises(ValueError):
                desktop_ci.check_application_tree(application, payload)
            path.unlink()

    def test_extracted_tree_must_match_every_manifest_entry(self) -> None:
        entries = self.manifest()["payload"]
        installed = shutil.copytree(self.payload, self.root / "installed")
        desktop_ci.verify_tree(installed, entries)
        file = installed / "models/model.onnx"
        file.write_bytes(b"x" * file.stat().st_size)
        with self.assertRaises(ValueError):
            desktop_ci.verify_tree(installed, entries)
        file.unlink()
        with self.assertRaises(ValueError):
            desktop_ci.verify_tree(installed, entries)
        shutil.copy2(self.payload / "models/model.onnx", file)
        (installed / "unlisted").write_bytes(b"unexpected")
        with self.assertRaises(ValueError):
            desktop_ci.verify_tree(installed, entries)

    # The server test image has no desktop packaging sources; the desktop workflow always runs this.
    @unittest.skipUnless((ROOT / "desktop/packaging/host_paths.py").is_file(), "needs the desktop packaging sources")
    def test_final_installer_checks_outer_links_launchers_and_sealed_payload(self) -> None:
        app = self.root / "installed-app"
        app.mkdir()
        shell = app / "ragtime-desktop.exe"
        shell.write_bytes(b"clean")
        payload = app / "payload"
        (self.root / "manifest.json").write_text(json.dumps(self.manifest()))
        (self.root / "verification-roots.json").write_text(json.dumps(["/tmp/packaging-builder"]))
        shutil.copytree(self.payload, payload)
        with (
            patch.object(desktop_ci, "audit_build", return_value=self.installer),
            patch.object(desktop_ci, "unpack", return_value=nullcontext((app, payload))),
            patch.object(desktop_ci, "check_service"),
            patch.object(desktop_ci, "run_lifecycle"),
        ):

            def verify() -> None:
                desktop_ci.verify_installer(self.root, "windows-x64", self.revision, self.installer)

            verify()
            shell.write_bytes(b"#! /usr/local/bin/python3\n")
            with self.assertRaisesRegex(ValueError, "ragtime-desktop.exe"):
                verify()
            shell.write_bytes(b"clean")
            link = app / "escape"
            link.symlink_to(self.root, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "escape"):
                verify()
            link.unlink()
            file = payload / "models/model.onnx"
            file.write_bytes(b"x" * file.stat().st_size)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify()

    def test_rehashed_manifest_may_not_omit_an_older_migration(self) -> None:
        source = self.root / "prisma"
        shutil.copytree(self.payload / "prisma", source)
        older = source / "migrations/000_initial/migration.sql"
        older.parent.mkdir()
        older.write_text("SELECT 1;", encoding="utf-8")
        with self.assertRaises(ValueError):
            desktop_ci.verify_schema(self.payload, source)
        shipped = self.payload / "prisma/migrations/000_initial/migration.sql"
        shipped.parent.mkdir()
        shutil.copy2(older, shipped)
        desktop_ci.verify_schema(self.payload, source)
        shipped.write_text("SELECT 2;", encoding="utf-8")
        with self.assertRaises(ValueError):
            desktop_ci.verify_schema(self.payload, source)

    def test_postgres_extension_suffix_matches_native_loader(self) -> None:
        shutil.rmtree(self.payload / "solidworks")
        (self.payload / "python/bin").mkdir()
        (self.payload / "python/python.exe").rename(self.payload / "python/bin/python3")
        for exe in self.payload.rglob("*.exe"):
            exe.rename(exe.with_suffix(""))
        for path in ("python/bin/python3", "pg/bin/postgres", "pg/bin/initdb", "pg/bin/pg_ctl", "engine/schema-engine"):
            (self.payload / path).chmod(0o755)
        vector = self.payload / "pg/lib/vector"
        vector.with_suffix(".dll").rename(vector.with_suffix(".so"))
        desktop_ci.check_components(self.payload, "linux-x64")
        with self.assertRaises(ValueError):
            desktop_ci.check_components(self.payload, "macos-arm64")
        vector.with_suffix(".so").rename(vector.with_suffix(".dylib"))
        desktop_ci.check_components(self.payload, "macos-arm64")
