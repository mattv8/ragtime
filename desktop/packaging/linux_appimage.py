"""Deploy GTK and WebKit first; add the sealed service only in linuxdeploy's output phase."""

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

_DEPLOY = "linuxdeploy-07333c6-x86_64"
_PLUGIN = "linuxdeploy-plugin-appimage.AppImage"
_RUNTIME_SIZE = 944_632  # Offset of SquashFS in the pinned Type 2 runtime below.
_TAURI_TOOLS = "https://github.com/tauri-apps/binary-releases/releases/download"
_TOOLS = {
    "AppRun-x86_64": (
        f"{_TAURI_TOOLS}/apprun-old/AppRun-x86_64",
        "f30140a43a0a59e46db21bdefdf749b9e9f2c6946e92afabbacf98b8ae73fb4f",
    ),
    "linuxdeploy.AppImage": (
        f"{_TAURI_TOOLS}/linuxdeploy-07333c6/linuxdeploy-x86_64.AppImage",
        "36a2d7e274d12e1050d0e9ecfe11d339ed54720b2bec464c286d53f8b07f5c62",
    ),
    _PLUGIN: (
        # linuxdeploy-plugin-appimage 536b0687, built 2027-01-01. `continuous` is rebuilt on the 1st of each month:
        # review and bump the pin if it stops matching.
        "https://github.com/linuxdeploy/linuxdeploy-plugin-appimage/releases/download/continuous/linuxdeploy-plugin-appimage-x86_64.AppImage",
        "04b51931f9c2625c5137e5c583d436908cfcbb83ca675558a0e539d23c1ebe13",
    ),
    "runtime-x86_64": (
        # Type 2 runtime fedfad51. `continuous` moves here too; also check _RUNTIME_SIZE when bumping.
        "https://github.com/AppImage/type2-runtime/releases/download/continuous/runtime-x86_64",
        "617aa77314d57c8b8e4fae9c3f0b35af7b30d5529cb69e98f64f92510ed98a46",
    ),
}


def linux_environment(output: Path) -> dict[str, str]:
    if TYPE_CHECKING or __package__:
        from .inputs import _acquire
    else:
        from inputs import _acquire

    tools = output / "appimage-inputs"
    tools.mkdir(exist_ok=True)
    for name, (url, pin) in _TOOLS.items():
        path = _acquire({"filename": name, "url": url, "sha256": pin}, tools)
        path.chmod(0o755)

    # Tauri 2.13.1 copies this output plugin beside linuxdeploy. Keep it out of the user's cache.
    cache = output / "appimage-cache/tauri"
    (cache / _DEPLOY).mkdir(parents=True)
    shutil.copy2(tools / "AppRun-x86_64", cache)
    shutil.copy2(tools / "linuxdeploy.AppImage", cache / _DEPLOY / f"{_DEPLOY}.AppImage")
    plugin = cache / "linuxdeploy-plugin-appimage-x86_64" / _PLUGIN
    plugin.parent.mkdir()
    command = shlex.join([sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(output)])
    plugin.write_text(f'#!/bin/sh\nexec {command} "$@"\n', encoding="utf-8")
    plugin.chmod(0o755)
    return {"XDG_CACHE_HOME": str(cache.parent), "APPIMAGE_EXTRACT_AND_RUN": "1", "NO_STRIP": "1"}


def stage_runtime(appdir: Path, payload: Path, digest: str) -> None:
    destination = appdir / "usr/lib/Ragtime/payload"
    if destination.resolve() != destination or destination.exists() or payload.is_symlink():
        raise ValueError("Unsafe or preexisting AppImage payload")
    manifest = (payload / "resources.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != digest:
        raise ValueError("AppImage payload seal mismatch")
    shutil.copytree(payload, destination, symlinks=True)
    records = []
    for path in sorted(destination.rglob("*")):
        if path.is_symlink():
            raise ValueError("Unexpected link in AppImage payload")
        if path.is_file() and path != destination / "resources.json":
            with path.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            records.append({"path": path.relative_to(destination).as_posix(), "size": path.stat().st_size, "sha256": checksum})
    if records != json.loads(manifest) or (destination / "resources.json").read_bytes() != manifest:
        raise ValueError("AppImage runtime differs from sealed inventory")


def verify_image_seal(image: Path, seal: Path) -> None:
    member = "usr/lib/Ragtime/payload/resources.json"
    embedded = subprocess.check_output(["unsquashfs", "-o", str(_RUNTIME_SIZE), "-cat", image, member])
    if embedded != seal.read_bytes():
        raise ValueError("AppImage embedded seal differs from staged runtime")


def output_plugin(output: Path, args: list[str]) -> None:
    tools = output / "appimage-inputs"
    writer = tools / _PLUGIN
    if args and args[0] == "--appimage-extract-and-run":
        args = args[1:]
    if args not in (["--plugin-api-version"], ["--plugin-type"], ["--help"], ["--version"]):
        appdir = output / "target/release/bundle/appimage/Ragtime.AppDir"
        if args not in (["--appdir", str(appdir)], [f"--appdir={appdir}"]):
            raise ValueError(f"Unexpected linuxdeploy output arguments: {args}")
        # Isolated mode hides the modules beside this script.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from linux_packages import trim_appdir, trim_appdir_data

        trim_appdir(appdir)
        trim_appdir_data(appdir)
        stage_runtime(appdir, output / "payload", os.environ["RAGTIME_PAYLOAD_SHA256"])
        print("Verified sealed runtime after shell deployment", flush=True)
    os.environ["LDAI_RUNTIME_FILE"] = str(tools / "runtime-x86_64")
    os.execv(writer, [str(writer), "--appimage-extract-and-run", *args])


if __name__ == "__main__":
    output_plugin(Path(sys.argv[1]), sys.argv[2:])
