import tempfile
import unittest
from pathlib import Path

from desktop.packaging.runtime_selection import trim_postgres, trim_python


class RuntimeSelectionTests(unittest.TestCase):
    def test_linux_removes_postgres_python_and_readline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [
                "bin/psql",
                "bin/postgres",
                "lib/libreadline.so.8",
                "lib/libdb-5.3.so",
                "lib/libnsl.so.2",
                "lib/libtirpc.so.3",
                "lib/python3.11/lib-dynload/readline.cpython-311-x86_64-linux-gnu.so",
                "lib/python3.11/lib-dynload/_dbm.cpython-311-x86_64-linux-gnu.so",
                "lib/python3.11/lib-dynload/_gdbm.cpython-311-x86_64-linux-gnu.so",
            ]
            for name in paths:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            trim_postgres(root, "linux-x64")
            for name in paths[:1] + paths[2:]:
                self.assertFalse((root / name).exists(), name)
            self.assertTrue((root / paths[1]).exists())

    def test_postgres_platform_specific_python_and_extensions(self):
        cases = {
            "linux-x64": ("lib/python3.11", "lib/libpython3.11.so.1.0", "lib/plpython3.so"),
            "macos-arm64": ("lib/python3.13", "lib/Python", "lib/plpython3.dylib"),
            "windows-x64": ("bin/Lib", "bin/python315.dll", "lib/plpython3.dll"),
        }
        for target, (tree, library, extension) in cases.items():
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                paths = (
                    f"{tree}/module.py",
                    library,
                    extension,
                    "share/extension/plpython3u.control",
                    "lib/bitcode/hstore_plpython3/hstore_plpython.bc",
                    "lib/plpgsql.so",
                )
                for name in paths:
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
                trim_postgres(root, target)
                for name in paths[:-1]:
                    self.assertFalse((root / name).exists(), name)
                self.assertTrue((root / paths[-1]).exists())

    def test_windows_drops_the_unused_client_but_keeps_backup_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bin").mkdir()
            for name in ("psql.exe", "pg_dump.exe", "pg_restore.exe", "initdb.exe"):
                (root / "bin" / name).touch()
            trim_postgres(root, "windows-x64")
            self.assertEqual(sorted(p.name for p in (root / "bin").iterdir()), ["initdb.exe", "pg_dump.exe", "pg_restore.exe"])

    def test_every_python_loses_its_bundled_pip_installer(self):
        for target, library in (("windows-x64", "Lib"), ("macos-arm64", "lib/python3.12"), ("linux-x64", "lib/python3.12")):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                site = root / library / "site-packages"
                for name in ("pip/__init__.py", "pip-26.3.1.dist-info/RECORD", "numpy/__init__.py"):
                    (site / name).parent.mkdir(parents=True, exist_ok=True)
                    (site / name).touch()
                (root / library / "ensurepip/_bundled").mkdir(parents=True)
                programs = root / ("Scripts" if target == "windows-x64" else "bin")
                programs.mkdir()
                for name in ("python3", "python", "python3.12", "python3.12-config", "pip3", "idle3"):
                    (programs / name).touch()
                trim_python(root, target)
                self.assertEqual([p.name for p in site.iterdir()], ["numpy"])
                self.assertFalse((root / library / "ensurepip").exists())
                # The app starts python3; the rest are copies of it or build tools.
                left = [p.name for p in programs.iterdir()] if programs.exists() else []
                self.assertEqual(left, [] if target == "windows-x64" else ["python3"])

    def test_windows_drops_demo_launchers_but_keeps_libraries_and_notices(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            drop = ["tcl/tix8.4.3/demos/widget", "tcl/tix8.4.3/pref/tixmkpref"]
            drop.extend(f"tcl/tk8.6/demos/{name}" for name in "browse hello ixset rmt rolodex square tcolor timer widget".split())
            keep = ["Lib/cgi.py", "tcl/tk8.6/demos/license.terms", "tcl/tk8.6/tk.tcl", "tcl/tix8.4.3/pkgIndex.tcl", "tcl/tk8.6/demos/unexpected"]
            for name in drop + keep:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
            trim_python(root, "windows-x64")
            self.assertEqual(sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()), sorted(keep))

    def test_windows_drops_pywin32_python2_test_helper_but_keeps_adodbapi(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            drop = ["Lib/site-packages/adodbapi/test/setuptestframework.py"]
            keep = [
                "Lib/site-packages/adodbapi/__init__.py",
                "Lib/site-packages/adodbapi/license.txt",
                "Lib/site-packages/adodbapi/test/unexpected.py",
                "Lib/site-packages/pywin32-312.dist-info/licenses/adodbapi/license.txt",
            ]
            for name in drop + keep:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
            trim_python(root, "windows-x64")
            self.assertEqual(sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()), sorted(keep))

    def test_macos_readline_removed_but_libedit_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("bin/psql", "lib/libreadline.8.dylib", "lib/libedit.3.dylib"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            trim_postgres(root, "macos-arm64")
            self.assertFalse((root / "bin/psql").exists())
            self.assertFalse((root / "lib/libreadline.8.dylib").exists())
            self.assertTrue((root / "lib/libedit.3.dylib").exists())

    def test_service_python_retains_libedit_readline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            modules = root / "lib/python3.12/lib-dynload"
            modules.mkdir(parents=True)
            for name in ("_dbm.cpython-312-x86_64-linux-gnu.so", "readline.cpython-312-x86_64-linux-gnu.so"):
                (modules / name).touch()
            trim_python(root, "linux-x64")
            self.assertFalse((modules / "_dbm.cpython-312-x86_64-linux-gnu.so").exists())
            self.assertTrue((modules / "readline.cpython-312-x86_64-linux-gnu.so").exists())

    def test_unknown_target_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for trim in (trim_postgres, trim_python):
                with self.assertRaises(ValueError):
                    trim(Path(directory), "unknown")
