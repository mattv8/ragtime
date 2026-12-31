"""Checks for unsigned Ragtime Desktop PRs. Run from the checkout root."""

import argparse
import ast
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

COMMON_SOURCES = {
    "pgvector": "codeload.github.com/pgvector/pgvector/tar.gz/refs/tags/",
    "model": "huggingface.co/BAAI/bge-small-en-v1.5/resolve/",
    "tokenizer": "huggingface.co/BAAI/bge-small-en-v1.5/resolve/",
    "model_license": "raw.githubusercontent.com/FlagOpen/FlagEmbedding/",
    "cl100k_base": "openaipublic.blob.core.windows.net/encodings/",
}
NATIVE_SOURCES = {
    "python": "github.com/astral-sh/python-build-standalone/releases/download/",
    "postgres": "github.com/theseus-rs/postgresql-binaries/releases/download/",
    "schema_engine": "binaries.prisma.sh/all_commits/",
}
# Asset names differ between the Python/Postgres and standalone migration tool distributions.
PLATFORMS = {
    "windows-x64": ("x86_64-pc-windows-msvc", "windows"),
    "macos-arm64": ("aarch64-apple-darwin", "darwin-arm64"),
    "linux-x64": ("x86_64-unknown-linux-gnu", "debian-openssl-3.0.x"),
}
INSTALLERS = {"windows-x64": "*-setup.exe", "macos-arm64": "*.dmg", "linux-x64": "*.AppImage"}
VECTOR_EXTENSIONS = {"windows-x64": "dll", "macos-arm64": "dylib", "linux-x64": "so"}
# Reporting services that libraries build in. Microsoft's is active by default in ONNX Runtime 1.29 and later for Linux.
TELEMETRY_HOSTS = (
    "events.data.microsoft.com",
    "dc.services.visualstudio.com",
    "ingest.sentry.io",
    "api.segment.io",
    "google-analytics.com",
    "posthog.com",
    "bugsnag.com",
    "api.mixpanel.com",
    "amplitude.com",
    "checkpoint.prisma.io",
)
MODEL_FILES = {"model": "model.onnx", "tokenizer": "tokenizer.json", "model_license": "FlagEmbedding-LICENSE", "cl100k_base": "cl100k_base.tiktoken"}
REQUIRED_WHEELS = {
    "psycopg": "psycopg",
    "psycopg-binary": "psycopg_binary",
    "psycopg2-binary": "psycopg2",
    "pymysql": "pymysql",
    "pymssql": "pymssql",
    "python-tds": "pytds",
    "pyopenssl": "OpenSSL",
    "sqlglot": "sqlglot",
    "tokenizers": "tokenizers",
    "onnxruntime": "onnxruntime",
}
AGENT_DEPENDENCIES = {"Newtonsoft.Json.dll"}
AGENT_FILES = AGENT_DEPENDENCIES | {
    "LICENSES.txt",
    "ragtime-solidworks-host.exe",
    "ragtime-solidworks-host.exe.config",
    "Ragtime.SolidWorks.Core.dll",
    "Ragtime.SolidWorks.Pdm.dll",
    "Ragtime.SolidWorks.Readers.dll",
    "Ragtime.SolidWorks.Runtime.dll",
    "Ragtime.SolidWorks.Scripting.dll",
}
REQUIRED_CASES = {
    "ci_startup": 5,
    "activation": 2,
    "db_queue": 7,
    "dispatch": 1,
    "recovery": 135,
    "recovery_crash": 17,
    "storage": 35,
    "db_handlers": 1,
    "db": 8,
    "embeddings": 26,
    "tokenization": 3,
    "folder_store": 5,
    "folders": 28,
    "windows_files": 7,
    "solidworks": 23,
}

WINDOWS_SUITES = {"windows_files", "solidworks"}

# These take three to five minutes on a busy machine.
SUITE_TIMEOUTS = {"test_desktop_storage": 900, "test_desktop_recovery": 900, "test_desktop_recovery_crash": 900}

# These cases stop a process with POSIX signals. Windows must skip exactly these; any other skip fails.
WINDOWS_SKIPS = {
    "test_desktop_storage": {
        f"test_desktop_storage.DesktopStorageTests.{name}": reason
        for name, reason in {
            "test_upgrade_waits_for_old_backend_before_copy": "Requires a suspended PostgreSQL backend",
            "test_upgrade_waits_for_abandoned_generation_backend": "Requires a suspended PostgreSQL backend",
            "test_quit_reaps_suspended_backend_and_reopens": "Requires a suspended PostgreSQL backend",
            "test_orphan_is_detected_after_external_kill": "Requires a suspended PostgreSQL backend",
            "test_renamed_cluster_still_detects_orphan_and_retries": "Requires a suspended PostgreSQL backend",
            "test_forced_shutdown_waits_for_owned_backend_before_reopen": "Requires suspend/resume of a disposable backend",
        }.items()
    }
}


HOST_TESTS = Path(__file__).resolve().parents[1] / "dotnet/tests/Ragtime.SolidWorks.Core.Tests"
# The only CAD helper test that Windows may skip: it checks the refusal on other systems. None needs an installed SOLIDWORKS.
PORTABLE_HOST_TEST = "Ragtime.SolidWorks.Core.Tests.CopyFileIdentityTests.NonWindowsFailsClosed"


def windows_host_tests(folder: Path) -> set[str]:
    names: set[str] = set()
    markers = 0
    for file in folder.glob("*.cs"):
        text = file.read_text(encoding="utf-8")
        markers += text.count("[WindowsFact")
        names.update(f"Ragtime.SolidWorks.Core.Tests.{file.stem}.{name}" for name in re.findall(r"\[WindowsFact\]\s+public (?:void|async Task) (\w+)\(", text))
    if not names or len(names) != markers:
        raise ValueError(f"found {markers} Windows-only test markers but {len(names)} test names in {folder}")
    return names


def check_host_tests(report: Path, folder: Path, framework: str) -> None:
    """dotnet test succeeds even when tests are skipped, so read its report."""
    root = ElementTree.parse(report).getroot()
    namespace = {"trx": "http://microsoft.com/schemas/VisualStudio/TeamTest/2010"}
    binaries = {method.get("codeBase", "") for method in root.iterfind(".//trx:TestMethod", namespace)}
    if not binaries or any(re.split(r"[/\\]", binary)[-2:-1] != [framework] for binary in binaries):
        raise ValueError(f"the tests did not run as {framework}: {sorted(binaries)}")
    outcomes = {result.get("testName", ""): result.get("outcome") for result in root.iterfind(".//trx:UnitTestResult", namespace)}
    required = windows_host_tests(folder)
    if missing := required - outcomes.keys():
        raise ValueError(f"Windows-only tests did not run: {sorted(missing)}")
    if bad := {name: outcome for name, outcome in outcomes.items() if outcome != "Passed" and name != PORTABLE_HOST_TEST}:
        raise ValueError(f"tests failed or were skipped: {bad}")
    print(f"{framework}: all {len(required)} Windows-only tests ran and passed")


def print_scope() -> None:
    # Consume git diff -z directly; newlines in a path must not become runner outputs.
    names = set(sys.stdin.buffer.read().split(b"\0")) - {b""}
    docs_only = names and names <= {b"README.md", b"CONTRIBUTING.md"}
    print("required=false" if docs_only else "required=true")


def matches_platform(url: str, marker: str) -> bool:
    return re.search(rf"[-/]{re.escape(marker)}(?:[./-]|$)", url) is not None


def check_database_graph(root: Path) -> None:
    """Do not launch a half-migrated build: the desktop Json type needs the direct driver."""

    def imports(path: str, symbol: str) -> set[str | None]:
        tree = ast.parse((root / path).read_text(encoding="utf-8"))
        return {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and any(alias.name == symbol for alias in node.names)}

    if imports("core/database.py", "DesktopQueryEngine") or imports("desktop_db_types.py", "DesktopDatabase") != {"ragtime.desktop_db"}:
        raise ValueError("expected only the maintained desktop driver")
    for path, symbol in (("core/database.py", "Prisma"), ("application.py", "User"), ("indexer/routes.py", "Json")):
        if imports(path, symbol) != {"ragtime.desktop_db_types"}:
            raise ValueError(f"missing profile-specific {symbol} binding in {path}")


def check_inputs(target: str) -> None:
    """Reject unexpected origins and cross-target selections before the downloader runs."""
    sources = json.loads(Path("desktop/packaging/sources.json").read_text(encoding="utf-8"))
    if sources["common"].keys() != COMMON_SOURCES.keys() or sources[target].keys() != NATIVE_SOURCES.keys():
        raise ValueError("missing or unreviewed input")
    native, prisma = PLATFORMS[target]
    platforms = {"python": native, "postgres": native, "schema_engine": prisma}
    selected = sources["common"] | sources[target]
    filenames = set()
    for name, origin in (COMMON_SOURCES | NATIVE_SOURCES).items():
        source = selected[name]
        url = source["url"]
        if not url.startswith("https://" + origin) or not re.fullmatch(r"https://[A-Za-z0-9._+/-]+", url) or ".." in url:
            raise ValueError(f"unreviewed URL for {name}")
        if (name in platforms and not matches_platform(url, platforms[name])) or not re.fullmatch(r"[0-9a-f]{64}", source["sha256"]):
            raise ValueError(f"invalid target or digest for {name}")
        filename = source.get("filename", url.rsplit("/", 1)[-1])
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", filename) or filename.casefold() in filenames:
            raise ValueError(f"unsafe or duplicate filename for {name}")
        filenames.add(filename.casefold())
    if selected["model"]["version"] != selected["tokenizer"]["version"]:
        raise ValueError("mismatched model and tokenizer revisions")
    if not selected["schema_engine"]["url"].endswith("/schema-engine.exe.gz" if target == "windows-x64" else "/schema-engine.gz"):
        raise ValueError("expected the standalone migration engine")
    check_wheel_lock(target)


def check_wheel_lock(target: str, payload: Path | None = None) -> dict[str, str]:
    lock = Path("desktop/packaging/locks") / f"{target}.txt"
    lines = lock.read_text(encoding="utf-8").replace("\\\n", " ").splitlines()
    packages = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
    pinned = re.compile(r"([a-zA-Z0-9][\w.-]*)==([\w.+-]+)(?:\s+--hash=sha256:[0-9a-f]{64})+")
    versions: dict[str, str] = {}
    for package in packages:
        match = pinned.fullmatch(package)
        if not match:
            raise ValueError("expected only pinned Python packages with SHA-256 hashes")
        name = re.sub(r"[-_.]+", "-", match[1].lower())
        if name in versions or name.startswith(("prisma", "nodeenv")) or name in {"node", "nodejs"}:
            raise ValueError("duplicate or prohibited desktop dependency")
        versions[name] = match[2]
    if missing := REQUIRED_WHEELS.keys() - versions.keys():
        raise ValueError(f"missing mandatory pins: {sorted(missing)}")
    if versions["psycopg"] != versions["psycopg-binary"]:
        raise ValueError("expected matching locked Psycopg and binary distributions")
    if {name for name in versions if name.startswith("onnxruntime")} != {"onnxruntime"}:
        raise ValueError("expected one ONNX Runtime distribution")
    if payload is not None:
        selection = payload / "cuda.txt"
        if selection.is_symlink():
            raise ValueError("linked CUDA selection")
        if selection.exists():
            overlay = lock.parent / "cuda" / lock.name
            if target not in {"linux-x64", "windows-x64"} or selection.read_bytes() != overlay.read_bytes():
                raise ValueError("incorrect CUDA wheel pin")
            runtime = pinned.fullmatch(overlay.read_text(encoding="utf-8").strip())
            if not runtime or runtime[1] != "onnxruntime-gpu" or runtime[2] != versions["onnxruntime"]:
                raise ValueError("expected matching ONNX Runtime CUDA version")
            versions["onnxruntime-gpu"] = versions.pop("onnxruntime")
    return versions


def check_python_packages(target: str) -> None:
    if any(importlib.util.find_spec(name) is not None for name in ("prisma", "nodeenv", "ragtime.desktop_query_engine")):
        raise ValueError("generated client or pilot bridge importable in packaged Python")
    versions = check_wheel_lock(target, Path(sys.prefix).parent)
    runtime = "onnxruntime-gpu" if "onnxruntime-gpu" in versions else "onnxruntime"
    installed = [re.sub(r"[-_.]+", "-", item.name.lower()) for item in importlib.metadata.distributions() if item.name.lower().startswith("onnxruntime")]
    if installed != [runtime]:
        raise ValueError("unexpected ONNX Runtime distribution")
    for name, version in versions.items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f"unexpected installed version: {name}")
    # A matching wheel tag and version do not guarantee its native libraries can load.
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    ort = importlib.import_module("onnxruntime")
    ort.disable_telemetry_events()
    providers = set(ort.get_available_providers())
    if "CPUExecutionProvider" not in providers or ("CUDAExecutionProvider" in providers) != (runtime == "onnxruntime-gpu"):
        raise ValueError("unexpected ONNX execution providers")
    if target == "macos-arm64" and "CoreMLExecutionProvider" not in providers:
        raise ValueError("missing CoreML execution provider")
    for module in REQUIRED_WHEELS.values():
        importlib.import_module(module)


def verify_file(file: Path, metadata: dict[str, Any]) -> None:
    if not file.is_file() or file.stat().st_size != metadata["size"]:
        raise ValueError("missing or truncated file")
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["sha256"]:
            raise ValueError("SHA-256 mismatch")


def check_runtime_path(relative: Path) -> None:
    parts = [part.casefold() for part in relative.parts]
    filename = parts[-1]
    if (filename.startswith(("solidworks.interop.", "epdm", "solidworks.epdm.")) and filename.endswith(".dll")) or (
        filename.startswith("microsoftedgewebview2") and filename.endswith(".exe")
    ):
        raise ValueError("unexpected bundled interop or WebView2 installer")
    if parts[0] == "prisma":
        migration = len(parts) == 4 and parts[1] == "migrations" and parts[3] == "migration.sql"
        if not migration and relative.as_posix() not in {"prisma/schema.prisma", "prisma/migrations/migration_lock.toml"}:
            raise ValueError("unexpected file in the migration-only Prisma directory")
        return
    legacy = {"node", "node.exe", "nodejs", "node_modules", "prisma", "prisma.exe", "nodeenv", "nodeenv.py", "desktop_query_engine.py"}
    legacy_prefixes = ("query-engine", "query_engine", "libquery_engine", "query-bridge", "prisma-", "nodeenv-")
    for part in parts:
        if part in legacy or part.endswith(".node") or part.startswith(legacy_prefixes):
            raise ValueError("pilot bridge or generated client in desktop payload")


def verify_tree(root: Path, entries: list[dict[str, Any]]) -> None:
    """Compare both ways: every file is declared exactly once, and every declaration exists."""
    expected = {entry["path"]: entry for entry in entries}
    if not expected or len(expected) != len(entries) or root.is_symlink() or root.is_junction():
        raise ValueError("invalid payload inventory")
    for file in root.rglob("*"):
        if file.is_junction() or file.is_symlink():
            raise ValueError("unsafe payload link")
        if file.is_dir():
            continue
        relative = file.relative_to(root)
        check_runtime_path(relative)
        if any(part.lower() in {".sessions", ".data", ".git", ".venv"} or part.lower().startswith(".env") for part in relative.parts):
            raise ValueError("private build state in payload")
        if file.suffix.lower() in {".pfx", ".p12", ".key"}:
            raise ValueError("prohibited payload file")
        entry = expected.pop(relative.as_posix(), None)
        if entry is None:
            raise ValueError("unlisted payload file")
        verify_file(file, entry)
    if expected:
        raise ValueError("missing payload files")


def check_application_tree(application: Path, payload: Path) -> None:
    # Tauri sidecars and installer extras may sit alongside the sealed resources.
    for directory, children, files in application.walk():
        children[:] = [name for name in children if directory / name != payload]
        for name in files:
            check_runtime_path((directory / name).relative_to(application))


def verify_windows_host(agent: Path, source: Path) -> None:
    """Check the final install against the public host contract, not a build directory."""
    if {file.name for file in agent.iterdir()} != AGENT_FILES:
        raise ValueError("unexpected or missing Windows agent files")
    if any(not file.is_file() or file.is_symlink() or not file.stat().st_size for file in agent.iterdir()):
        raise ValueError("invalid Windows agent file")
    notice = (source / "LICENSES.txt").read_text(encoding="utf-8").partition("\nSOLIDWORKS interop assemblies")[0].rstrip()
    if notice != (agent / "LICENSES.txt").read_text(encoding="utf-8").rstrip():
        raise ValueError("incorrect Windows agent notices")
    pins = (source / "third-party-hashes.txt").read_text(encoding="utf-8").splitlines()
    desktop = [(name, digest) for digest, name in (line.split() for line in pins) if name in AGENT_DEPENDENCIES]
    hashes = dict(desktop)
    if len(desktop) != len(AGENT_DEPENDENCIES) or hashes.keys() != AGENT_DEPENDENCIES:
        raise ValueError("incomplete Windows dependency pins")
    for name, digest in hashes.items():
        with (agent / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"wrong Windows dependency digest: {name}")


def verify_notices(payload: Path) -> str:
    notices = payload / "THIRD-PARTY-NOTICES"
    lines = notices.read_text(encoding="utf-8").splitlines()
    match = re.fullmatch(r"Source: third-party-sources\.tar \(SHA-256: ([0-9a-f]{64})\)", lines[0] if lines else "")
    if not match or len(lines) < 3 or lines[1] != "Component\tVersion\tLicense\tLicense files":
        raise ValueError("Missing source or license inventory")
    for row in lines[2:]:
        name, version, license_name, files = row.split("\t")
        if not all(value.strip() for value in (name, version, license_name)):
            raise ValueError("Incomplete license inventory")
        for path in files.split(";"):
            file = payload / path
            if not path or "\\" in path or ":" in path or path.startswith("/") or ".." in path.split("/") or file == notices:
                raise ValueError("Invalid license file path")
            if not file.is_file() or file.is_symlink() or not file.read_bytes().strip():
                raise ValueError(f"Missing license for {name}")
    return match[1]


def check_telemetry(payload: Path) -> None:
    needles = [host.encode(encoding) for host in TELEMETRY_HOSTS for encoding in ("ascii", "utf-16-le")]
    for file in payload.rglob("*"):
        if not file.is_file():
            continue
        data = file.read_bytes()
        if any(needle in data for needle in needles):
            raise ValueError(f"telemetry upload address in {file.relative_to(payload).as_posix()}")


def check_components(root: Path, target: str) -> None:
    windows = target == "windows-x64"
    suffix = ".exe" if windows else ""
    python = "python/python.exe" if windows else "python/bin/python3"
    tools = [python] + [name + suffix for name in ("pg/bin/postgres", "pg/bin/initdb", "pg/bin/pg_ctl", "engine/schema-engine")]
    if {path.name for path in (root / "engine").glob("*")} != {f"schema-engine{suffix}"}:
        raise ValueError("only the standalone schema engine belongs in engine/")
    required = [
        *tools,
        "python/**/site-packages/ragtime/desktop_db.py",
        "python/**/site-packages/ragtime/desktop_db_types.py",
        "python/**/site-packages/ragtime/desktop_db_driver.py",
        "python/**/site-packages/psycopg/__init__.py",
        "python/**/site-packages/psycopg_binary/__init__.py",
        f"pg/**/vector.{VECTOR_EXTENSIONS[target]}",
        "prisma/schema.prisma",
        "prisma/migrations/migration_lock.toml",
        "prisma/migrations/*/migration.sql",
        *(f"models/{filename}" for filename in MODEL_FILES.values()),
    ]
    if windows:
        required.extend(f"solidworks/{name}" for name in AGENT_FILES)
    elif (root / "solidworks").exists():
        raise ValueError("Windows-only agent in Unix payload")
    for pattern in required:
        if not any(file.is_file() and file.stat().st_size for file in root.glob(pattern)):
            raise ValueError(f"missing or empty component: {pattern}")
    # A second site-packages directory is not on the service's isolated import path.
    services = list(root.glob("python/**/site-packages/ragtime/desktop.py"))
    if len(services) != 1 or not services[0].is_file() or not services[0].stat().st_size:
        raise ValueError("expected one nonempty ragtime/desktop.py")
    search = services[0].parent / "search"
    for module in (
        "__init__.py",
        "contracts.py",
        "extraction/__init__.py",
        "extraction/code.py",
        "indexing.py",
        "inference/__init__.py",
        "local.py",
        "policy.py",
        "retrieval/__init__.py",
        "scheduler.py",
        "storage.py",
    ):
        file = search / module
        if not file.is_file() or not file.stat().st_size:
            raise ValueError(f"missing or empty component: ragtime/search/{module}")
    if not windows and any(not (root / tool).stat().st_mode & 0o111 for tool in tools):
        raise ValueError("non-executable service or database tool")


def verify_schema(payload: Path, source: Path) -> None:
    def migration_files(root: Path) -> dict[Path, bytes]:
        files = [root / "schema.prisma", root / "migrations/migration_lock.toml", *root.glob("migrations/*/migration.sql")]
        return {file.relative_to(root): file.read_bytes() for file in files}

    if migration_files(payload / "prisma") != migration_files(source):
        raise ValueError("installer schema or migration history does not match checkout")


def verify_payload_pins(payload: Path, lock: Path) -> None:
    source = lock.read_bytes()
    if (payload / "sources.json").read_bytes() != source:
        raise ValueError("payload source lock changed")
    pins = json.loads(source)["common"]
    for name, filename in MODEL_FILES.items():
        with (payload / "models" / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != pins[name]["sha256"]:
                raise ValueError(f"incorrect packaged {name}")


def check_macos_floor(output: str) -> None:
    versions = re.findall(r"^\s*minos\s+([\d.]+)", output, re.MULTILINE)
    if not versions or any(tuple(map(int, version.split("."))) > (15, 0, 0) for version in versions):
        raise ValueError("expected an arm64 binary compatible with macOS 15.0")


def check_macos_app(payload: Path) -> None:
    contents = payload.parents[1]
    subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", contents.parent], check=True)
    info = plistlib.loads((contents / "Info.plist").read_bytes())
    if info["LSMinimumSystemVersion"] != "15.0":
        raise ValueError("unexpected macOS deployment target")
    shell = contents / "MacOS" / info["CFBundleExecutable"]
    for binary in (shell, payload / "pg/bin/postgres", payload / "pg/bin/initdb", payload / "pg/bin/pg_ctl", payload / "pg/lib/vector.dylib"):
        output = subprocess.check_output(["otool", "-arch", "arm64", "-l", binary], text=True)
        check_macos_floor(output)


def verify_manifest(output: Path, target: str, revision: str) -> Path:
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if not re.fullmatch(r"[a-f0-9]{40}", revision) or manifest["revision"] != revision or manifest["target"] != target:
        raise ValueError("incorrect source revision or target")
    packages = output / "packages"
    files = list(packages.iterdir())
    if len(files) != 1 or len(manifest["artifacts"]) != 1 or packages.is_symlink() or packages.is_junction():
        raise ValueError("expected exactly one native installer")
    installer = files[0]
    artifact = manifest["artifacts"][0]
    if not installer.match(INSTALLERS[target]) or installer.is_symlink() or artifact["filename"] != installer.name or not artifact["size"]:
        raise ValueError("unexpected installer")
    verify_file(installer, artifact)
    verify_tree(output / "payload", manifest["payload"])
    verify_notices(output / "payload")
    check_components(output / "payload", target)
    sealed = json.loads((output / "payload/resources.json").read_bytes())
    if sealed != [entry for entry in manifest["payload"] if entry["path"] != "resources.json"]:
        raise ValueError("installer and shell resource inventories disagree")
    return installer


def prepare_handoff(installer: Path, manifest_digest: str) -> None:
    output = installer.parent.parent
    manifest = output / "manifest.json"
    if manifest.is_symlink() or not manifest.is_file() or not re.fullmatch(r"Ragtime_[A-Za-z0-9_.+-]+", installer.name):
        raise ValueError("Unsafe test artifact path")
    data = manifest.read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest_digest:
        raise ValueError("Build manifest changed during verification")
    (artifact,) = json.loads(data)["artifacts"]
    if artifact["filename"] != installer.name:
        raise ValueError("Unexpected test installer")
    # Keep the payload, machine paths, probe and its logs outside the upload.
    sources = output / "third-party-sources.tar"
    if sources.is_symlink() or not sources.is_file() or not sources.stat().st_size:
        raise ValueError("Missing corresponding sources")
    digest = verify_notices(output / "payload")
    with sources.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Corresponding sources changed during verification")
    bundle = output.with_name("desktop-test")
    bundle.mkdir()
    destination = bundle / "test"
    destination.mkdir()
    staged = destination / installer.name
    shutil.copyfile(installer, staged)
    verify_file(staged, artifact)
    (destination / "manifest.json").write_bytes(data)
    (destination / "SHA256SUMS").write_bytes(f"{artifact['sha256']}  {installer.name}\n".encode("ascii"))
    # Move on the same volume; the archive can dwarf the installer.
    sources.rename(bundle / sources.name)
    print(f"Unsigned installer: {staged.stat().st_size} bytes; sources: {(bundle / sources.name).stat().st_size} bytes", file=sys.stderr)


@contextmanager
def unpack(installer: Path, target: str) -> Iterator[tuple[Path, Path]]:
    """Inspect the actual package, never a second copy from the build directory."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        if target == "macos-arm64":
            mount = root / "volume"
            mount.mkdir()
            subprocess.run(["hdiutil", "attach", "-readonly", "-nobrowse", "-noautoopen", "-mountpoint", mount, installer], check=True)
            try:
                yield mount, mount / "Ragtime.app/Contents/Resources/payload"
            finally:
                subprocess.run(["hdiutil", "detach", mount], check=True)
        elif target == "windows-x64":
            subprocess.run(["7z", "x", "-y", "-bso0", installer], cwd=root, check=True)
            yield root, root / "payload"
        else:
            subprocess.run([installer, "--appimage-extract"], cwd=root, stdout=subprocess.DEVNULL, check=True)
            (payload,) = (root / "squashfs-root/usr/lib").glob("*/payload")
            yield root / "squashfs-root", payload


def run_packaged_test(python: Path, test: Path, env: dict[str, str]) -> None:
    # Nested Python processes must not pick up the source checkout through cwd.
    with tempfile.TemporaryDirectory() as work:
        child = dict(env, TEMP=work, TMP=work, TMPDIR=work)
        subprocess.run(
            [python, "-I", "-B", Path(__file__).resolve(), "suite", test.resolve()], cwd=work, env=child, check=True, timeout=SUITE_TIMEOUTS.get(test.stem, 300)
        )


class PackagedTestLoader(unittest.TestLoader):
    # The first case runs under server Python; the second needs a separate comparison artifact.
    outside_package = {
        "test_desktop_db.PrivateConnectionTests.test_server_exports_keep_generated_client_objects",
        "test_desktop_db.DesktopDatabaseTests.test_typed_state_and_raw_results_match_separate_pilot_profile",
    }

    def getTestCaseNames(self, testCaseClass: type[unittest.TestCase]) -> list[str]:
        prefix = f"{testCaseClass.__module__}.{testCaseClass.__name__}."
        return [name for name in super().getTestCaseNames(testCaseClass) if prefix + name not in self.outside_package]


def expected_skips(suite: str, system: str = os.name) -> dict[str, str]:
    return WINDOWS_SKIPS.get(suite, {}) if system == "nt" else {}


def suite_passed(result: unittest.TestResult, suite: str, system: str = os.name) -> bool:
    minimum = REQUIRED_CASES.get(suite.removeprefix("test_desktop_"), 1)
    skipped = {test.id(): reason for test, reason in result.skipped}
    return result.wasSuccessful() and result.testsRun >= minimum and skipped == expected_skips(suite, system)


def required_suites(directory: Path, target: str) -> list[Path]:
    names = [name for name in REQUIRED_CASES if target == "windows-x64" or name not in WINDOWS_SUITES]
    return [(directory / f"test_desktop_{name}.py").resolve(strict=True) for name in names]


def check_service(payload: Path, target: str) -> None:
    suites = required_suites(Path("tests"), target)
    verify_schema(payload, Path("prisma"))
    python = payload / ("python/python.exe" if target == "windows-x64" else "python/bin/python3")
    subprocess.run([python, "-I", "-B", Path(__file__).resolve(), "wheels", target], check=True, timeout=60)
    result = subprocess.run([python, "-I", "-B", "-u", "-m", "ragtime.desktop"], cwd=payload, input=b"", capture_output=True, timeout=30)
    if result.returncode != 1 or json.loads(result.stdout) != {"event": "error", "code": "launch_context"}:
        raise ValueError("packaged service did not reject missing launch context")
    env = {
        **os.environ,
        "PYTHONNOUSERSITE": "1",
        "RAGTIME_DESKTOP_TEST_MAINTAINED": "1",
        "RAGTIME_DESKTOP_TEST_PAYLOAD": str(payload),
        "RAGTIME_DESKTOP_EMBEDDINGS_TEST_ASSET_DIR": str(payload / "models"),
    }
    for name in ("PYTHONHOME", "PYTHONPATH", "PYTHONOPTIMIZE", "RAGTIME_DESKTOP_PILOT_PAYLOAD"):
        env.pop(name, None)
    if target == "windows-x64":
        env["RAGTIME_DESKTOP_CAD_TEST_PAYLOAD"] = str(payload)
    failures = []
    for suite in suites:
        print(f"Required packaged suite: {suite.name}", flush=True)
        try:
            run_packaged_test(python, suite, env)
        except subprocess.CalledProcessError:
            failures.append(suite.name)
        except subprocess.TimeoutExpired:
            # Its database may still be running, which would make later results misleading.
            failures.append(f"{suite.name} timed out, later suites did not run")
            break
    if failures:
        raise ValueError(f"packaged suites failed: {', '.join(failures)}")


def audit_build(output: Path, target: str, revision: str) -> Path:
    check_inputs(target)
    installer = verify_manifest(output, target, revision)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    config = json.loads(Path("desktop/src-tauri/tauri.conf.json").read_bytes())
    if manifest["version"] != config["version"]:
        raise ValueError("incorrect desktop version")
    payload = output / "payload"
    verify_payload_pins(payload, Path("desktop/packaging/sources.json"))
    verify_schema(payload, Path("prisma"))
    check_telemetry(payload)
    check_database_graph(next((payload / "python").glob("**/site-packages/ragtime")))
    if target == "windows-x64":
        verify_windows_host(payload / "solidworks", Path("dotnet"))
    artifact = manifest["artifacts"][0]
    print(f"{target}: {artifact['size']} bytes, sha256={artifact['sha256']}, {len(manifest['payload'])} verified payload files")
    return installer


def lifecycle_binary() -> Path:
    command = ["cargo", "test", "--locked", "--manifest-path", "desktop/src-tauri/Cargo.toml", "--test", "lifecycle", "--no-run", "--message-format=json"]
    messages = subprocess.check_output(command, text=True)
    binaries = [
        Path(message["executable"])
        for message in map(json.loads, messages.splitlines())
        if message.get("reason") == "compiler-artifact" and message["target"]["name"] == "lifecycle" and message.get("executable")
    ]
    if len(binaries) != 1 or not binaries[0].is_file():
        raise ValueError("expected one compiled lifecycle test")
    return binaries[0]


def run_lifecycle(binary: Path, payload: Path) -> None:
    with tempfile.TemporaryDirectory() as work:
        env = dict(os.environ, RAGTIME_DESKTOP_TEST_PAYLOAD=str(payload), RAGTIME_DESKTOP_TEST_SCRATCH=work, TEMP=work, TMP=work, TMPDIR=work)
        result = subprocess.run([binary, "--ignored", "--exact", "private_lifecycle"], cwd=work, env=env, stdout=subprocess.PIPE, text=True, timeout=360)
        print(result.stdout, flush=True)
        if result.returncode or "test private_lifecycle ... ok" not in result.stdout:
            raise ValueError("required native lifecycle test did not pass")


def check_installed_paths(application: Path, output: Path, target: str) -> None:
    # Verification runs with -I under the Windows test account, outside a Python package.
    helper = Path(__file__).resolve().parents[1] / "desktop/packaging/host_paths.py"
    spec = importlib.util.spec_from_file_location("desktop_host_paths", helper)
    if not spec or not spec.loader:
        raise RuntimeError("Missing desktop build-path check")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.check_application(application, output, target)


def verify_installer(output: Path, target: str, revision: str, lifecycle: Path) -> None:
    installer = audit_build(output, target, revision)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    with unpack(installer, target) as (application, payload):
        check_application_tree(application, payload)
        verify_tree(payload, manifest["payload"])
        verify_notices(payload)
        check_installed_paths(application, output, target)
        check_components(payload, target)
        if target == "macos-arm64":
            check_macos_app(payload)
        check_service(payload, target)
        run_lifecycle(lifecycle, payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("scope", help="Read git diff --name-only --no-renames -z on stdin")
    commands.add_parser("profile", help="Check that database driver and shared types were selected together")
    wheels = commands.add_parser("wheels", help="Compare packaged Python with its target lock and import native drivers")
    wheels.add_argument("target", choices=PLATFORMS)
    inputs = commands.add_parser("inputs", help="Check pinned public packaging sources without downloading")
    inputs.add_argument("target", choices=PLATFORMS)
    for name, help_text in (
        ("audit", "Verify installer, staged payload and source pins"),
        ("verify", "Audit, extract and test on a disposable native runner"),
        ("handoff", "Recheck the installer and prepare the unsigned test artifact"),
    ):
        verify = commands.add_parser(name, help=help_text)
        verify.add_argument("target", choices=PLATFORMS)
        verify.add_argument("output", type=Path)
        verify.add_argument("revision", help="Expected full Git commit SHA")
        if name == "verify":
            verify.add_argument("--lifecycle", type=Path, help="Precompiled lifecycle test for a restricted account without Cargo")
        elif name == "handoff":
            verify.add_argument("manifest_digest", help="SHA-256 recorded before installer verification")
    suite = commands.add_parser("suite", help="Run a required test file in the current interpreter; only the named Windows skips allowed")
    suite.add_argument("test", type=Path)
    host = commands.add_parser("host-tests", help="Require every Windows-only CAD helper test in a dotnet test report")
    host.add_argument("framework", choices=("net8.0", "net48"))
    host.add_argument("report", type=Path)
    probe = commands.add_parser("build-probe", help="Compile the locked Rust lifecycle harness before switching to the test identity")
    probe.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "scope":
        print_scope()
    elif args.command == "profile":
        check_database_graph(Path("ragtime"))
    elif args.command == "wheels":
        check_python_packages(args.target)
    elif args.command == "inputs":
        check_inputs(args.target)
    elif args.command == "audit":
        audit_build(args.output.resolve(), args.target, args.revision)
    elif args.command == "verify":
        binary = args.lifecycle.resolve(strict=True) if args.lifecycle else lifecycle_binary()
        verify_installer(args.output.resolve(), args.target, args.revision, binary)
    elif args.command == "handoff":
        installer = verify_manifest(args.output.resolve(), args.target, args.revision)
        prepare_handoff(installer, args.manifest_digest)
    elif args.command == "host-tests":
        check_host_tests(args.report, HOST_TESTS, args.framework)
    elif args.command == "build-probe":
        shutil.copy2(lifecycle_binary(), args.destination)
    elif args.command == "suite":
        tests = PackagedTestLoader().discover(str(args.test.parent), pattern=args.test.name)
        result = unittest.TextTestRunner(verbosity=2).run(tests)
        if not suite_passed(result, args.test.stem):
            raise SystemExit("A required check failed, was skipped or did not run")


if __name__ == "__main__":
    main()
