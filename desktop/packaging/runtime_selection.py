"""Remove unused components from copied, packaged runtime trees."""

import shutil
from pathlib import Path

_TARGETS = {"linux-x64", "macos-arm64", "windows-x64"}


def _remove(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _remove_patterns(root: Path, patterns: tuple[str, ...]) -> None:
    for pattern in patterns:
        for path in root.glob(pattern):
            _remove(path)


def trim_postgres(postgres: Path, target: str) -> None:
    """Trim unused PL/Python and psql from a copied PostgreSQL tree."""
    if target not in _TARGETS:
        raise ValueError(f"Unknown PostgreSQL target: {target}")
    common = (
        "lib/*plpython3.*",
        "lib/bitcode/*plpython3*",
        "share/extension/*plpython3u*",
    )
    platform = {
        "linux-x64": (
            "bin/psql",
            "lib/libreadline.so.8",
            "lib/libdb-5.3.so",
            "lib/libnsl.so.2",
            "lib/libtirpc.so.3",
            "lib/libpython3.11.so*",
            "lib/python3.11",
        ),
        "macos-arm64": (
            "bin/psql",
            "lib/libreadline.8.dylib",
            "lib/Python",
            "lib/python3.13",
        ),
        "windows-x64": (
            "bin/psql.exe",
            "bin/Lib",
            "bin/DLLs",
            "bin/python.exe",
            "bin/python3.dll",
            "bin/python315.dll",
        ),
    }
    _remove_patterns(postgres, common + platform[target])


def trim_python(python: Path, target: str) -> None:
    """Keep one interpreter; remove pip, build tools and the Linux Berkeley DB module."""
    if target not in _TARGETS:
        raise ValueError(f"Unknown Python target: {target}")
    library = "Lib" if target == "windows-x64" else "lib/python3.12"
    _remove_patterns(python, (f"{library}/ensurepip", f"{library}/site-packages/pip", f"{library}/site-packages/pip-*.dist-info"))
    if target == "windows-x64":
        # These demo commands and the preference generator launch external wish/tclsh.
        # adodbapi/test/setuptestframework.py is a pywin32 Python 2 test helper that starts /usr/bin/python2.
        # Retain the libraries, adodbapi, generated preferences and demo license. New scripts must pass the scanner.
        demos = ("browse", "hello", "ixset", "rmt", "rolodex", "square", "tcolor", "timer", "widget")
        _remove_patterns(
            python,
            (
                "Scripts",
                "Lib/site-packages/adodbapi/test/setuptestframework.py",
                "tcl/tix8.4.3/demos/widget",
                "tcl/tix8.4.3/pref/tixmkpref",
            ),
        )
        _remove_patterns(python, tuple(f"tcl/tk8.6/demos/{name}" for name in demos))
    else:
        for path in (python / "bin").glob("*"):
            if path.name != "python3":
                _remove(path)
    if target == "linux-x64":
        _remove_patterns(python, ("lib/python3.12/lib-dynload/_dbm.cpython-312-*.so",))
