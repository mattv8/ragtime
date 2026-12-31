"""Pin local Windows paths one component at a time, without following reparses."""

from __future__ import annotations

import ctypes
import os
import re
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from ctypes import wintypes as win
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

_DEVICE = re.compile(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]", re.IGNORECASE)
_GENERIC_READ = 0x80000000
_FILE_SHARE_READ = 1
_OPEN_EXISTING = 3
_FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
_FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
_INVALID_HANDLE = ctypes.c_void_p(-1).value
_DRIVE_FIXED = 3
_DRIVE_REMOVABLE = 2
_DRIVE_REMOTE = 4
_FILE_TYPE_DISK = 1
_DOS_PREFIX = "\\\\?\\"


class NetworkDriveError(OSError):
    pass


def valid_component(name: str) -> bool:
    return (
        bool(name)
        and not name.startswith(".")
        and not name.endswith((" ", "."))
        and not any(ord(ch) < 32 or ch in '<>:"/\\|?*' for ch in name)
        and not _DEVICE.fullmatch(name.partition(".")[0].rstrip(" "))
    )


def valid_root(path: PureWindowsPath) -> bool:
    return (
        path.is_absolute()
        and re.fullmatch("[a-zA-Z]:", path.drive) is not None
        and len(path.parts) > 1
        and all(valid_component(part) for part in path.parts[1:])
    )


class _FileInfo(ctypes.Structure):
    _fields_ = [
        ("attributes", win.DWORD),
        ("created", win.FILETIME),
        ("accessed", win.FILETIME),
        ("written", win.FILETIME),
        ("volume", win.DWORD),
        ("size_high", win.DWORD),
        ("size_low", win.DWORD),
        ("links", win.DWORD),
        ("index_high", win.DWORD),
        ("index_low", win.DWORD),
    ]


_kernel: Any = None
if os.name == "nt":
    _kernel = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    _kernel.CreateFileW.argtypes = [win.LPCWSTR, win.DWORD, win.DWORD, win.LPVOID, win.DWORD, win.DWORD, win.HANDLE]
    _kernel.CreateFileW.restype = win.HANDLE
    _kernel.GetDriveTypeW.argtypes = [win.LPCWSTR]
    _kernel.GetDriveTypeW.restype = win.UINT
    _kernel.GetFileType.argtypes = [win.HANDLE]
    _kernel.GetFileType.restype = win.DWORD
    _kernel.GetFileInformationByHandle.argtypes = [win.HANDLE, ctypes.POINTER(_FileInfo)]
    _kernel.GetFileInformationByHandle.restype = win.BOOL
    _kernel.GetFinalPathNameByHandleW.argtypes = [win.HANDLE, win.LPWSTR, win.DWORD, win.DWORD]
    _kernel.GetFinalPathNameByHandleW.restype = win.DWORD
    _kernel.ReadFile.argtypes = [win.HANDLE, win.LPVOID, win.DWORD, win.LPDWORD, win.LPVOID]
    _kernel.ReadFile.restype = win.BOOL
    _kernel.CloseHandle.argtypes = [win.HANDLE]
    _kernel.CloseHandle.restype = win.BOOL


@dataclass(frozen=True)
class Node:
    handle: int
    identity: tuple[int, int]
    directory: bool
    size: int
    attributes: int = 0


def _verify(handle: int, path: Path) -> Node:
    info = _FileInfo()
    if _kernel.GetFileType(handle) != _FILE_TYPE_DISK or not _kernel.GetFileInformationByHandle(handle, ctypes.byref(info)):
        raise OSError("unavailable disk entry")
    if info.attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError("reparse point")
    # Windows can mark the volume anchor itself hidden/system. It is never selectable.
    if path.parent != path and info.attributes & (stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_SYSTEM):
        raise OSError("hidden or system entry")
    directory = bool(info.attributes & stat.FILE_ATTRIBUTE_DIRECTORY)
    if not directory and info.links != 1:
        raise OSError("multiple file links")
    final = ctypes.create_unicode_buffer(32768)
    length = _kernel.GetFinalPathNameByHandleW(handle, final, len(final), 0)
    if not 0 < length < len(final) or final.value.lower() != (_DOS_PREFIX + str(path)).lower():
        raise OSError("unexpected final path")
    identity = (info.volume, info.index_high << 32 | info.index_low)
    return Node(handle, identity, directory, info.size_high << 32 | info.size_low, info.attributes)


@contextmanager
def _open(path: Path) -> Iterator[Node]:
    handle = _kernel.CreateFileW(
        _DOS_PREFIX + str(path),
        _GENERIC_READ,
        _FILE_SHARE_READ,
        None,
        _OPEN_EXISTING,
        _FILE_FLAG_OPEN_REPARSE_POINT | _FILE_FLAG_BACKUP_SEMANTICS,
        None,
    )
    if handle == _INVALID_HANDLE:
        raise OSError("Could not pin the selected Windows entry")
    try:
        yield _verify(handle, path)
    finally:
        _kernel.CloseHandle(handle)


@contextmanager
def pinned_root(root: Path, expected: tuple[int, int] | None = None) -> Iterator[Node]:
    if not valid_root(PureWindowsPath(root)):
        raise OSError("not a local folder")
    drive_type = _kernel.GetDriveTypeW(root.anchor)
    if drive_type == _DRIVE_REMOTE:
        raise NetworkDriveError("network drive cannot be pinned")
    if drive_type not in (_DRIVE_FIXED, _DRIVE_REMOVABLE):
        raise OSError("not a local folder")
    with ExitStack() as stack:
        for path in (*reversed(root.parents), root):
            node = stack.enter_context(_open(path))
            if not node.directory:
                raise OSError("not a directory")
        if expected is not None and node.identity != expected:
            raise OSError("granted folder changed")
        yield node


@contextmanager
def pinned_child(parent: Path, name: str) -> Iterator[Node]:
    if not valid_component(name):
        raise OSError("invalid Windows name")
    with _open(parent / name) as node:
        yield node


def read_relative(root: Path, parts: tuple[str, ...], limit: int) -> bytes:
    with ExitStack() as stack:
        parent = root
        for name in parts[:-1]:
            directory = stack.enter_context(pinned_child(parent, name))
            if not directory.directory:
                raise OSError("not a directory")
            parent /= name
        file = stack.enter_context(pinned_child(parent, parts[-1]))
        if file.directory or file.size > limit:
            raise OSError("not a bounded file")
        buffer = ctypes.create_string_buffer(file.size + 1)
        count = win.DWORD()
        if not _kernel.ReadFile(file.handle, buffer, len(buffer), ctypes.byref(count), None):
            raise OSError("Could not read the selected Windows file")
        if count.value != file.size:
            raise OSError("file size changed")
        return buffer.raw[: count.value]
