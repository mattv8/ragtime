"""Build a native Ragtime Desktop test installer from pinned inputs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from . import windows_manifests
    from .graph_notices import graph_notices
    from .host_paths import (
        SYSTEM_LIBRARIES,
        check_payload,
        check_shipped,
        make_flags,
        root_kinds,
        rust_environment,
        wheel_lock,
        windows_c_environment,
        write_verification_roots,
    )
    from .inputs import acquire_inputs
    from .linux_appimage import linux_environment, verify_image_seal
    from .linux_packages import check_appdir, linux_notices
    from .macos_sign import sign_macos_runtime
    from .notices import check_coverage, component_rows, write_notices
    from .python_notices import python_rows
    from .python_runtime import CUDA_TARGETS, LOCKS, install_python_runtime, select_runtime
    from .runtime_selection import trim_postgres, trim_python
    from .third_party_sources import build_sources
    from .windows_runtime import verify_windows_runtime
else:
    import windows_manifests
    from graph_notices import graph_notices
    from host_paths import (
        SYSTEM_LIBRARIES,
        check_payload,
        check_shipped,
        make_flags,
        root_kinds,
        rust_environment,
        wheel_lock,
        windows_c_environment,
        write_verification_roots,
    )
    from inputs import acquire_inputs
    from linux_appimage import linux_environment, verify_image_seal
    from linux_packages import check_appdir, linux_notices
    from macos_sign import sign_macos_runtime
    from notices import check_coverage, component_rows, write_notices
    from python_notices import python_rows
    from python_runtime import CUDA_TARGETS, LOCKS, install_python_runtime, select_runtime
    from runtime_selection import trim_postgres, trim_python
    from third_party_sources import build_sources
    from windows_runtime import verify_windows_runtime

ROOT = Path(__file__).resolve().parents[2]
TAURI = ROOT / "desktop" / "src-tauri"
TARGETS = {
    ("Darwin", "arm64"): "macos-arm64",
    ("Linux", "x86_64"): "linux-x64",
    ("Windows", "AMD64"): "windows-x64",
}
_WINDOWS_LICENSE = "WINDOWS-LICENSE.txt"
BUNDLES = {"macos-arm64": "dmg", "linux-x64": "appimage", "windows-x64": "nsis"}
INSTALLERS = {"macos-arm64": "*.dmg", "linux-x64": "*.AppImage", "windows-x64": "*-setup.exe"}


def extract_root(archive: Path, work: Path) -> Path:
    work.mkdir(parents=True, exist_ok=False)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as package:
            for entry in package.namelist():
                path = Path(entry)
                if path.is_absolute() or ".." in path.parts or "\\" in entry or ":" in entry:
                    raise ValueError("Unexpected archive path")
            package.extractall(work)
    else:
        with tarfile.open(archive, "r:gz") as package:
            package.extractall(work, filter="data")
    entries = list(work.iterdir())
    if len(entries) != 1 or not entries[0].is_dir() or entries[0].is_symlink():
        raise ValueError("Archive must contain one runtime directory")
    return entries[0]


def _record(path: Path) -> dict:
    with path.open("rb") as stream:
        return {"size": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def seal(payload: Path) -> tuple[str, list[dict]]:
    files = []
    for path in sorted(payload.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected resource link: {path.name}")
        if path.is_file() and path != payload / "resources.json":
            files.append({"path": path.relative_to(payload).as_posix(), **_record(path)})
    manifest = json.dumps(files, separators=(",", ":")).encode()
    (payload / "resources.json").write_bytes(manifest)
    return hashlib.sha256(manifest).hexdigest(), files


def _map_windows_vector_sources(postgres: Path, vector: Path) -> None:
    """Give __FILE__ stable names in the freshly extracted compiler inputs, preserving __LINE__."""
    # PostgreSQL's inline functions and hash table template report errors with __FILE__ from their own headers.
    for path in [*(postgres / "include").rglob("*.h"), *(vector / "src").glob("*.[ch]")]:
        if not path.is_file() or path.resolve(strict=True) != path or path.stat().st_nlink != 1:
            raise ValueError("Expected a regular pgvector compiler input")
        path.write_bytes(f'#line 1 "{path.name}"\n'.encode("ascii") + path.read_bytes())


def prepare_postgres_runtime(assets: dict[str, Path], payload: Path, work: Path, target: str, *, remap_host_paths: bool = True) -> None:
    postgres = extract_root(assets["postgres"], work / "database")
    vector = extract_root(assets["pgvector"], work / "vector")
    if target == "windows-x64":
        _map_windows_vector_sources(postgres, vector)
        # Makefile.win uses PGROOT in /I paths. PostgreSQL's inline diagnostics embed __FILE__.
        environment = {**os.environ, "PGROOT": os.path.relpath(postgres, vector)}
        for command in (["nmake", "/F", "Makefile.win"], ["nmake", "/F", "Makefile.win", "install"]):
            subprocess.run(command, env=environment, cwd=vector, check=True)
    else:
        options = ["OPTFLAGS=", "with_llvm=no", f"PG_CONFIG={postgres / 'bin' / 'pg_config'}"]
        if remap_host_paths:
            options.append(f"COPT={make_flags(ROOT, work.parent)}")
        environment = os.environ.copy()
        if target == "linux-x64":
            options.append("enable_rpath=no")
        else:
            sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
            options.append(f"PG_SYSROOT={sdk}")
            environment["MACOSX_DEPLOYMENT_TARGET"] = "15.0"
            options.extend(["PG_CFLAGS=-mmacosx-version-min=15.0", "PG_LDFLAGS=-mmacosx-version-min=15.0"])
        for command in (["make", *options], ["make", "install", *options]):
            subprocess.run(command, cwd=vector, env=environment, check=True)
    vector_module = {"windows-x64": "vector.dll", "macos-arm64": "vector.dylib", "linux-x64": "vector.so"}[target]
    if not list(postgres.rglob("vector.control")) or not list(postgres.rglob(vector_module)):
        raise RuntimeError("pgvector build did not install an extension")
    shutil.copytree(postgres, payload / "pg", ignore=shutil.ignore_patterns("include", "*.a", "*.lib", "bitcode", "*.bc", "doc", "man"))
    trim_postgres(payload / "pg", target)
    shutil.copyfile(vector / "LICENSE", payload / "pg" / "PGVECTOR-LICENSE")


def stage_prisma_sources(payload: Path, repo_root: Path = ROOT) -> None:
    repo_root = repo_root.resolve()
    prisma = payload / "prisma"
    prisma.mkdir()
    shutil.copyfile(repo_root / "prisma" / "schema.prisma", prisma / "schema.prisma")
    migrations = repo_root / "prisma" / "migrations"
    for path in [migrations / "migration_lock.toml", *sorted(migrations.glob("*/migration.sql"))]:
        if path.is_symlink() or not path.resolve().is_relative_to(migrations):
            raise ValueError("Untrusted migration source")
        destination = prisma / "migrations" / path.relative_to(migrations)
        destination.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, destination)


def _prepare_database(assets: dict[str, Path], payload: Path, work: Path, target: str) -> None:
    prepare_postgres_runtime(assets, payload, work, target)
    stage_prisma_sources(payload, ROOT)


def prepare_schema_engine(assets: dict[str, Path], payload: Path, target: str) -> None:
    engine = payload / "engine"
    engine.mkdir()
    windows = target == "windows-x64"
    path = engine / ("schema-engine.exe" if windows else "schema-engine")
    with gzip.open(assets["schema_engine"], "rb") as source, path.open("xb") as destination:
        shutil.copyfileobj(source, destination)
    path.chmod(0o755)


_prepare_engine = prepare_schema_engine


def stage_models(assets: dict[str, Path], payload: Path) -> None:
    models = payload / "models"
    models.mkdir()
    for name in ("model", "tokenizer", "model_license", "cl100k_base"):
        shutil.copyfile(assets[name], models / assets[name].name)


def stage_host(published: Path, destination: Path) -> None:
    dotnet = ROOT / "dotnet"
    pins = (dotnet / "third-party-hashes.txt").read_text(encoding="utf-8").splitlines()
    json_pins = [digest for digest, name in (line.split() for line in pins) if name == "Newtonsoft.Json.dll"]
    required = {
        "ragtime-solidworks-host.exe",
        "ragtime-solidworks-host.exe.config",
        "Ragtime.SolidWorks.Core.dll",
        "Ragtime.SolidWorks.Runtime.dll",
        "Ragtime.SolidWorks.Readers.dll",
        "Ragtime.SolidWorks.Pdm.dll",
        "Ragtime.SolidWorks.Scripting.dll",
        "Newtonsoft.Json.dll",
    }
    actual = {path.relative_to(published).as_posix() for path in published.rglob("*") if path.suffix.lower() in {".exe", ".dll", ".config"}}
    if actual - required or any((published / name).is_symlink() for name in actual):
        raise ValueError("Unexpected Windows agent binary or configuration")
    if required - actual or len(json_pins) != 1:
        raise ValueError("Missing required Windows agent file")
    if _record(published / "Newtonsoft.Json.dll")["sha256"] != json_pins[0]:
        raise ValueError("Unverified Windows agent dependency")
    destination.mkdir()
    for name in sorted(required):
        shutil.copy2(published / name, destination)
    notice = (dotnet / "LICENSES.txt").read_text(encoding="utf-8").partition("\nSOLIDWORKS interop assemblies")[0]
    (destination / "LICENSES.txt").write_text(notice.rstrip() + "\n", encoding="utf-8")


def prepare_windows_host(payload: Path, *, verify_host_paths: bool = True) -> None:
    project = ROOT / "dotnet" / "src" / "Ragtime.SolidWorks.Host" / "Ragtime.SolidWorks.Host.csproj"
    with tempfile.TemporaryDirectory(dir=payload.parent) as private:
        published = Path(private) / "publish"
        subprocess.run(["dotnet", "restore", str(project), "--locked-mode"], check=True)
        publish = ["dotnet", "publish", str(project), "-c", "Release", "--no-restore", "-p:RagtimeDesktop=true", "-o", str(published)]
        subprocess.run([*publish, f"-p:PathMap={ROOT}=/build/source"], check=True)
        if verify_host_paths:
            binaries = (file for file in published.iterdir() if file.suffix.lower() in {".dll", ".exe"})
            check_shipped(published, binaries, roots=[str(ROOT), str(payload.parent)])
        stage_host(published, payload / "solidworks")


_prepare_windows_host = prepare_windows_host


def add_notices(payload: Path, output: Path, target: str) -> None:
    rows = component_rows(payload, target) + python_rows(payload, target) + graph_notices(payload, target, ROOT)
    if target == "linux-x64":
        rows += linux_notices(payload)
    write_notices(payload, rows, build_sources(target, output))
    check_coverage(payload, target)


def prepare(target: str, output: Path, runtime: str = "cpu") -> Path:
    assets = acquire_inputs(target, output / "inputs")
    work = output / "work"
    payload = output / "payload"
    payload.mkdir()
    select_runtime(payload, target, runtime)
    _prepare_database(assets, payload, work, target)
    _prepare_engine(assets, payload, target)
    stage_models(assets, payload)
    shutil.copyfile(Path(__file__).with_name("sources.json"), payload / "sources.json")
    shutil.copyfile(ROOT / "LICENSE", payload / "LICENSE")
    if target == "windows-x64":
        _prepare_windows_host(payload)
    standalone = extract_root(assets["python"], work / "interpreter")
    with wheel_lock(LOCKS, target, payload) as lock:
        install_python_runtime(standalone, target, ROOT, lock=lock)
    shutil.copytree(standalone, payload / "python", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    trim_python(payload / "python", target)
    if target == "linux-x64":
        if TYPE_CHECKING or __package__:
            from .linux_elf import prepare_linux_payload
        else:
            from linux_elf import prepare_linux_payload

        prepare_linux_payload(payload)
    if target == "windows-x64":
        verify_windows_runtime(payload, runtime=runtime)
        windows_manifests.prepare(payload, work)
        stage_windows_license(payload)
    add_notices(payload, output, target)
    check_payload(payload, output, target)
    return payload


def installers(directory: Path, target: str, version: str) -> list[Path]:
    root = directory / "release/bundle"
    if target != "linux-x64":
        return list(root.rglob(INSTALLERS[target]))
    folder = root / "appimage"
    expected = folder / f"Ragtime_{version}_amd64.AppImage"
    if (
        folder.resolve() != folder
        or list(folder.glob("*.AppImage")) != [expected]
        or expected.is_symlink()
        or not expected.is_file()
        or not os.access(expected, os.X_OK)
    ):
        raise ValueError("Expected one executable Ragtime AppImage")
    with expected.open("rb") as stream:
        header = stream.read(11)
    if not header.startswith(b"\x7fELF") or header[8:] != b"AI\x02":
        raise ValueError("Expected a Type 2 AppImage")
    return [expected]


def stage_windows_license(payload: Path) -> None:
    # The NSIS license page only breaks lines at CRLF.
    text = Path(__file__).with_name("windows-license.txt").read_text(encoding="utf-8")
    (payload / _WINDOWS_LICENSE).write_text(text, encoding="utf-8", newline="\r\n")


def windows_bundle(payload: Path) -> dict[str, str]:
    return {"licenseFile": str(payload / _WINDOWS_LICENSE)}


def bundle(target: str, output: Path, payload: Path) -> None:
    write_verification_roots(ROOT, output)
    if target == "macos-arm64":
        sign_macos_runtime(payload)
    digest, files = seal(payload)
    overlay = output / "bundle.json"
    bundle_options: dict = {} if target == "linux-x64" else {"resources": {str(payload) + "/": "payload/"}}
    if target == "macos-arm64":
        bundle_options["macOS"] = {"signingIdentity": "-", "hardenedRuntime": False}
    if target == "windows-x64":
        bundle_options.update(windows_bundle(payload))
    overlay.write_text(json.dumps({"bundle": bundle_options}), encoding="utf-8")
    directory = output / "target"
    env = {**os.environ, "CARGO_TARGET_DIR": str(directory), "RAGTIME_PAYLOAD_SHA256": digest, "CI": "true"}
    env.update(rust_environment(ROOT, output))
    if target == "linux-x64":
        env.update(linux_environment(output))
    if target == "windows-x64":
        env.update(windows_c_environment(ROOT, output))
    signing = ["--no-sign"]
    if target == "macos-arm64":
        # Ad hoc only. An inherited identity must not trigger certificate import or notarization.
        signing = []
        env = {key: value for key, value in env.items() if not key.startswith("APPLE_") and key != "TAURI_BUNDLER_DMG_IGNORE_CI"}
        env["MACOSX_DEPLOYMENT_TARGET"] = "15.0"
    if target == "windows-x64":
        # tauri-utils embeds bundle.licenseFile into the compiled binary via ToTokens; pass bundle.json only when bundling.
        build_env = {key: value for key, value in env.items() if key != "TAURI_CONFIG"}
        subprocess.run(["cargo", "tauri", "build", "--no-bundle", "--ci", "--", "--locked"], cwd=TAURI, env=build_env, check=True)
        subprocess.run(
            ["cargo", "tauri", "bundle", "--config", str(overlay), "--bundles", BUNDLES[target], *signing, "--ci"],
            cwd=TAURI,
            env=env,
            check=True,
        )
    else:
        subprocess.run(
            ["cargo", "tauri", "build", "--config", str(overlay), "--bundles", BUNDLES[target], *signing, "--ci", "--", "--locked"],
            cwd=TAURI,
            env=env,
            check=True,
        )
    collect(target, output, payload, files)


def collect(target: str, output: Path, payload: Path, files: list[dict]) -> None:
    version = json.loads((TAURI / "tauri.conf.json").read_text(encoding="utf-8"))["version"]
    release = output / "target/release"
    shell = release / ("ragtime-desktop.exe" if target == "windows-x64" else "ragtime-desktop")
    if not shell.is_file() or shell.is_symlink():
        raise ValueError(f"Missing native executable: {shell.name}")
    kinds = root_kinds(ROOT, output)
    check_shipped(release, [shell], roots=kinds, root_kinds=kinds, build=release)
    if target == "linux-x64":
        appdir = release / "bundle/appimage/Ragtime.AppDir"
        nested = appdir / "usr/lib/Ragtime/payload"
        shipped = nested / "resources.json"
        if not shipped.is_file() or shipped.resolve() != shipped or shipped.read_bytes() != (payload / "resources.json").read_bytes():
            raise ValueError("Missing sealed runtime in AppImage output")
        check_appdir(appdir)
        check_shipped(appdir, (file for file in appdir.rglob("*") if not file.is_relative_to(nested)), system_libraries=SYSTEM_LIBRARIES)
    packages = output / "packages"
    packages.mkdir()
    artifacts = []
    for path in sorted(installers(output / "target", target, version)):
        if path.is_file():
            if target == "linux-x64":
                verify_image_seal(path, payload / "resources.json")
            shutil.copy2(path, packages / path.name)
            artifacts.append({"filename": path.name, **_record(path)})
    if not artifacts:
        raise RuntimeError("The native builder did not produce a matching installer")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    files.append({"path": "resources.json", **_record(payload / "resources.json")})
    manifest = {"version": version, "target": target, "revision": revision, "artifacts": artifacts, "payload": files}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    native = TARGETS.get((platform.system(), platform.machine()))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=sorted(set(BUNDLES) | {f"{target}-cuda" for target in CUDA_TARGETS}), default=native)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if sys.version_info < (3, 12) or not native or args.target.removesuffix("-cuda") != native:
        parser.error("Use a supported native build host and Python 3.12 or newer")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    runtime = "cuda" if args.target.endswith("-cuda") else "cpu"
    bundle(native, output, prepare(native, output, runtime))


if __name__ == "__main__":
    main()
