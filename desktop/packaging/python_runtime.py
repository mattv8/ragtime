"""Populate a freshly extracted, native Python 3.12 desktop runtime."""

import csv
import shutil
import subprocess
import tempfile
from pathlib import Path

_TARGETS = {"macos-arm64", "windows-x64", "linux-x64"}
CUDA_TARGETS = {"windows-x64", "linux-x64"}
LOCKS = Path(__file__).resolve().parent / "locks"
_LAUNCHERS = {"bin", "Scripts"}
_EXCLUDED = {"frontend", "docs", "fixtures", "tests", "assets", "__pycache__"}


def select_runtime(payload: Path, target: str, runtime: str) -> None:
    """Bind the optional CUDA wheel to the sealed payload; CPU is the default everywhere."""
    if target not in _TARGETS or runtime not in {"cpu", "cuda"}:
        raise ValueError("Unknown desktop search runtime")
    if runtime == "cuda":
        if target not in CUDA_TARGETS:
            raise ValueError("No CUDA runtime for this target")
        shutil.copyfile(LOCKS / "cuda" / f"{target}.txt", payload / "cuda.txt")


def _copy_ragtime(source: Path, destination: Path) -> None:
    if source.is_symlink() or source.is_junction() or not source.is_dir():
        raise ValueError("Expected a local ragtime source directory")
    destination.mkdir(parents=True)
    for directory, children, files in source.walk():
        children[:] = [name for name in children if not name.startswith(".") and name.casefold() not in _EXCLUDED and not (directory / name).is_junction()]
        for name in files:
            path = directory / name
            if name.startswith(".") or path.is_symlink() or not path.is_file() or name == "desktop_query_engine.py":
                continue
            relative = path.relative_to(source)
            if not (
                path.suffix == ".py"
                or relative == Path("core/logging_config.json")
                or (relative.parent == Path("solidworks/guidance") and path.suffix == ".md")
            ):
                continue
            output = destination / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, output)


def _remove_launchers(site: Path) -> None:
    """Drop generated commands: they start the build-tree interpreter, and the app never uses them."""
    folders = [site / name for name in sorted(_LAUNCHERS)]
    if any(folder.is_symlink() or folder.is_junction() for folder in folders):
        raise ValueError("Unexpected link in the desktop runtime")
    owned: set[Path] = set()
    edits: dict[Path, bytes] = {}
    for record in site.glob("*.dist-info/RECORD"):
        if record.resolve() != record or record.stat().st_nlink != 1:
            raise ValueError(f"Unexpected link in {record.parent.name}/RECORD")
        lines = record.read_bytes().splitlines(keepends=True)
        rows = csv.reader((line.decode("utf-8") for line in lines), strict=True)
        kept: list[bytes] = []
        start = 0
        for row in rows:
            parts = row[0].replace("\\", "/").split("/") if row else [""]
            if parts[0] in _LAUNCHERS:
                if len(parts) != 2 or parts[1] in ("", ".", "..") or ":" in parts[1]:
                    raise ValueError(f"Invalid launcher path in {record.parent.name}/RECORD")
                owned.add(site.joinpath(*parts))
            else:
                kept.extend(lines[start : rows.line_num])
            start = rows.line_num
        if len(kept) != len(lines):
            edits[record] = b"".join(kept)
    actual = {file for folder in folders if folder.exists() for file in folder.iterdir()}
    if owned != actual or any(file.is_symlink() or file.is_junction() or not file.is_file() for file in actual):
        raise ValueError("Unowned or linked wheel launcher")
    for file in actual:
        file.unlink()
    for record, data in edits.items():
        record.write_bytes(data)
    for folder in folders:
        if folder.exists():
            folder.rmdir()


def _validate_runtime(site: Path) -> None:
    prohibited = {"prisma", "node_modules", "nodeenv", "desktop_query_engine.py", "query-bridge.cjs"}
    for path in site.rglob("*"):
        name = path.name.casefold()
        if name in prohibited or name.startswith(("query-engine", "libquery_engine", "query_engine.dll", "prisma-", "nodeenv-")):
            raise RuntimeError("Unexpected pilot database dependency in the desktop runtime")


def install_python_runtime(python_root: Path, target: str, repo_root: Path, *, lock: Path | None = None) -> Path:
    """Install the locked maintained-driver graph and return the bundled executable."""
    if target not in _TARGETS:
        raise ValueError(f"Unknown Python target: {target}")
    root = python_root.resolve(strict=True)
    windows = target == "windows-x64"
    python = root / ("python.exe" if windows else "bin/python3")
    site = root / ("Lib/site-packages" if windows else "lib/python3.12/site-packages")
    if not python.is_file():
        raise FileNotFoundError(python)
    if not python.resolve().is_relative_to(root) or site.resolve() != site or not site.is_dir():
        raise ValueError("Invalid standalone Python layout")
    lock = lock or LOCKS / f"{target}.txt"
    with tempfile.TemporaryDirectory(prefix="ragtime-wheels-") as directory:
        home = Path(directory)
        subprocess.run(
            [
                "uv",
                "--no-config",
                "pip",
                "install",
                "--python",
                python,
                "--target",
                site,
                "--require-hashes",
                "--no-deps",
                "--only-binary",
                ":all:",
                "--link-mode",
                "copy",
                "-r",
                lock,
            ],
            cwd=home,
            check=True,
        )
    _remove_launchers(site)
    _copy_ragtime(repo_root / "ragtime", site / "ragtime")
    _validate_runtime(site)
    return python
