"""Launch the verified desktop shell in a disposable runner's graphical session."""

from __future__ import annotations

import importlib
import json
import os
import plistlib
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

WINDOWS_CONTROLS = r"""
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$app = Get-Process -Id {pid} -ErrorAction Stop
if (!$app.MainWindowHandle) {{ exit 0 }}
$window = [System.Windows.Automation.AutomationElement]::FromHandle($app.MainWindowHandle)
$items = $window.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition)
foreach ($item in $items) {{
    if (!$item.Current.IsOffscreen) {{ $item.Current.Name }}
}}
"""

MAC_CONTROLS = """
import AppKit
import ApplicationServices
if CommandLine.arguments[1] == "preflight" {
    exit(AXIsProcessTrusted() ? 0 : 77)
}
let pid = Int32(CommandLine.arguments[1])!
if CommandLine.arguments[2] == "close" {
    guard let app = NSRunningApplication(processIdentifier: pid), app.terminate() else { exit(1) }
    exit(0)
}
guard AXIsProcessTrusted() else {
    fputs("Cannot inspect the logged-in runner's accessibility tree.\\n", stderr)
    exit(1)
}
func attribute(_ node: AXUIElement, _ name: String) -> CFTypeRef? {
    var value: CFTypeRef?
    return AXUIElementCopyAttributeValue(node, name as CFString, &value) == .success ? value : nil
}
let app = AXUIElementCreateApplication(pid)
var pending = attribute(app, kAXWindowsAttribute) as? [AXUIElement] ?? []
var remaining = 500
while let node = pending.popLast(), remaining > 0 {
    remaining -= 1
    for name in [kAXTitleAttribute, kAXDescriptionAttribute, kAXValueAttribute] {
        if let label = attribute(node, name) as? String { print(label) }
    }
    pending.append(contentsOf: attribute(node, kAXChildrenAttribute) as? [AXUIElement] ?? [])
}
"""


READY_LABELS = {"Chat", "Settings", "No model", "Connect a model"}
SERVICE_ERRORS = {
    "Could not initialize desktop storage",
    "The database did not become ready",
    "The installed database failed migration verification",
    "Desktop storage verification failed",
    "Missing private storage configuration",
    "Unrecognized desktop database directory",
    "Ragtime's database is still closing. Wait a moment, then select Try again.",
    "ConnectionTimeout",
    "FileNotFoundError",
    "ModuleNotFoundError",
    "NotADirectoryError",
    "OperationalError",
    "OSError",
    "PermissionError",
    "RuntimeError",
    "TimeoutError",
    "ValueError",
}
POSTGRES_FAILURES = (
    "admin_refused",
    "config",
    "data_dir",
    "exec_lookup",
    "hba",
    "listen_socket",
    "locale",
    "lock_file",
    "no_stderr",
    "pkglib_missing",
    "shared_memory",
    "timezone",
    "tls",
    "unclassified_stderr",
)
POSTGRES_START_ERROR = re.compile(rf"Could not start the private PostgreSQL service - (?:{'|'.join(POSTGRES_FAILURES)}), exit (?:-?[0-9]{{1,10}}|unknown)")


def startup_category(names: set[str]) -> str:
    # The accessibility tree can contain private content. Only return a constant, never the matching text.
    categories = {
        "Ragtime could not start": "native",
        "The local service is unavailable": "unavailable",
        "The selected local profile cannot be verified": "profile",
        "The Ragtime installation is incomplete or damaged": "integrity",
        "Ragtime can’t access Keychain. Unlock it and allow access, then select Try again.": "keychain",
        "Ragtime can’t access Credential Manager. Start or unlock it, then select Try again.": "keychain",
        "Cannot verify desktop profile": "profile",
        "Run Ragtime without administrator privileges": "elevated",
        "Cannot isolate desktop service": "isolation",
        "Cannot secure desktop connection": "tls",
        "Could not open local storage.": "storage",
        "Preparing local storage timed out.": "storage timeout",
        "Desktop service failed to start": "service",
        "The local service closed before it was ready.": "service exit",
        "The local service could not start.": "service",
        "Ragtime could not verify the local service.": "bootstrap",
    }
    return next((category for message, category in categories.items() if message in names), "unknown")


def recorded_failure(folder: Path) -> str:
    """Return the service's failure record only when it is one of these known fixed messages."""
    try:
        with (folder / "logs/last-service-failure.json").open("rb") as stream:
            record = json.loads(stream.read(1025))
        phase, error = record["phase"], record["error"]
    except (OSError, ValueError, TypeError, KeyError):
        return "none"
    known = phase in ("storage", "service") and isinstance(error, str) and (error in SERVICE_ERRORS or POSTGRES_START_ERROR.fullmatch(error))
    return f"{phase}: {error}" if known else "unknown"


def wait_for_workbench(process: subprocess.Popen, controls: Callable[[], set[str]]) -> None:
    deadline = time.monotonic() + 180
    names: set[str] = set()
    while time.monotonic() < deadline:
        code = process.poll()
        if code is not None:
            raise RuntimeError(f"Desktop exited before its workbench was ready (exit {code})")
        names = controls()
        if "Try again" in names:
            raise RuntimeError(f"Desktop displayed a startup error ({startup_category(names)})")
        if READY_LABELS <= names:
            return
        time.sleep(0.5)
    raise TimeoutError(f"No usable desktop workbench appeared (missing: {', '.join(sorted(READY_LABELS - names))})")


def cleanup(process: subprocess.Popen, close: Callable[[], object]) -> None:
    """Failure-only cleanup for the child we launched; forced exits never count as success."""
    if process.poll() is not None:
        return
    try:
        close()
    except Exception:
        # Xlib and native accessibility backends can disappear during shutdown.
        pass
    else:
        try:
            process.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            pass
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def _mac_directory_info(fd: int) -> tuple[int, int]:
    info = os.fstat(fd)
    return info.st_uid, info.st_mode


def _mac_login_home() -> tuple[Path, int]:
    required = {
        "GITHUB_ACTIONS": "true",
        "RUNNER_ENVIRONMENT": "github-hosted",
        "RUNNER_OS": "macOS",
        "RUNNER_ARCH": "ARM64",
        "GITHUB_EVENT_NAME": "pull_request",
        "GITHUB_JOB": "native",
    }
    if sys.platform != "darwin" or any(os.environ.get(key) != value for key, value in required.items()):
        raise RuntimeError("Expected the disposable hosted macOS job")
    uid = os.getuid()
    if not uid or os.geteuid() != uid:
        raise RuntimeError("Expected a non-root macOS runner")
    user = importlib.import_module("pwd").getpwuid(uid)
    home = Path(user.pw_dir)
    if user.pw_uid != uid or any(os.environ.get(key, user.pw_name) != user.pw_name for key in ("USER", "LOGNAME")):
        raise RuntimeError("Unexpected macOS runner identity")
    if home.anchor != "/" or not home.name or ".." in home.parts or os.environ.get("HOME") != str(home):
        raise RuntimeError("Expected the macOS runner's login home")
    return home, uid


def check_mac_profile(*, fresh: bool) -> None:
    # The native User-domain keychain needs the login HOME. Never reuse or remove an existing profile.
    def unreadable(_: OSError) -> None:
        raise RuntimeError("Cannot inspect the macOS test profile") from None

    try:
        home, uid = _mac_login_home()
        with ExitStack() as handles:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            directory = os.open("/", flags)
            handles.callback(os.close, directory)
            parents = home.parent.parts[1:]
            for depth, part in enumerate((*parents, home.name, "Library", "Application Support")):
                directory = os.open(part, flags, dir_fd=directory)
                handles.callback(os.close, directory)
                owner, mode = _mac_directory_info(directory)
                allowed_owners = (0, uid) if depth < len(parents) else (uid,)
                if owner not in allowed_owners or mode & 0o022:
                    raise RuntimeError("Unsafe macOS profile directory")
            name = "com.ragtime.desktop"
            try:
                os.stat(name, dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                return
            if fresh:
                raise RuntimeError("Expected a fresh macOS app-data folder")
            app = os.open(name, flags, dir_fd=directory)
            handles.callback(os.close, app)
            owner, mode = _mac_directory_info(app)
            if owner != uid or mode & 0o022:
                raise RuntimeError("Unsafe macOS app-data folder")
            for _, dirs, files, _ in os.fwalk(".", dir_fd=app, follow_symlinks=False, onerror=unreadable):
                if "postmaster.pid" in files or "postmaster.pid" in dirs:
                    raise RuntimeError("PostgreSQL was still running after the desktop closed")
    except (OSError, KeyError):
        raise RuntimeError("Cannot verify the macOS runner profile") from None


def check_profile_closed(target: str, scratch: Path) -> None:
    if target == "macos-arm64":
        check_mac_profile(fresh=False)
        return
    profile = Path(os.environ["LOCALAPPDATA"]) / "com.ragtime.desktop" if target == "windows-x64" else scratch
    if any(profile.rglob("postmaster.pid")):
        raise RuntimeError("PostgreSQL was still running after the desktop closed")


def linux_session() -> None:
    if sys.platform != "linux" or os.geteuid() == 0 or not os.environ.get("DISPLAY", "").startswith(":") or not os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
        raise RuntimeError("Expected the disposable standard user, virtual X display and private D-Bus")
    keyring = subprocess.run(
        ["gnome-keyring-daemon", "--unlock", "--components=secrets"],
        input=secrets.token_urlsafe(32).encode(),
        stdout=subprocess.PIPE,
        timeout=20,
        check=True,
    )
    for line in keyring.stdout.decode().splitlines():
        key, _, value = line.partition("=")
        if key == "GNOME_KEYRING_CONTROL":
            os.environ[key] = value
    subprocess.run(["gnome-keyring-daemon", "--start", "--components=secrets"], stdout=subprocess.DEVNULL, timeout=20, check=True)


def linux_window(executable: Path) -> None:
    # Debian's accessibility and X11 bindings belong to its system Python.
    from collections import deque

    linux_session()
    glib = importlib.import_module("gi.repository.GLib")
    pyatspi = importlib.import_module("pyatspi")
    x11 = importlib.import_module("Xlib.X")
    connection = importlib.import_module("Xlib.display").Display()
    desktop = pyatspi.Registry.getDesktop(0)
    process = subprocess.Popen([executable], stdin=subprocess.DEVNULL)

    def controls() -> set[str]:
        context = glib.MainContext.default()
        while context.pending():
            context.iteration(False)
        names: set[str] = set()
        queue = deque([desktop])
        for _ in range(500):
            if not queue:
                break
            node = queue.popleft()
            try:
                if node.name and node.getState().contains(pyatspi.STATE_SHOWING):
                    names.add(node.name)
                queue.extend(node[i] for i in range(min(node.childCount, 100)))
            except Exception:
                # AT-SPI nodes are invalidated during React renders.
                continue
        return names

    def close() -> None:
        window_id = int(subprocess.check_output(["xdotool", "search", "--onlyvisible", "--name", "^Ragtime"], timeout=10).splitlines()[0])
        window = connection.create_resource_object("window", window_id)
        event = importlib.import_module("Xlib.protocol.event").ClientMessage(
            window=window_id,
            client_type=connection.intern_atom("WM_PROTOCOLS"),
            data=(32, [connection.intern_atom("WM_DELETE_WINDOW"), x11.CurrentTime, 0, 0, 0]),
        )
        window.send_event(event)
        connection.sync()

    def stop_driver(_signal, _frame) -> None:
        raise TimeoutError("Linux window probe deadline exceeded")

    signal.signal(signal.SIGTERM, stop_driver)
    try:
        wait_for_workbench(process, controls)
        close()
        require_shutdown(process)
    finally:
        try:
            cleanup(process, close)
        finally:
            connection.close()


def require_shutdown(process: subprocess.Popen) -> None:
    if process.wait(timeout=90) != 0:
        raise RuntimeError("The packaged desktop did not close normally")
    print("Packaged workbench ready; application closed normally", flush=True)


def native_window(target: str, executable: Path) -> None:
    with tempfile.TemporaryDirectory() as directory:
        helper: Path
        if target == "macos-arm64" and sys.platform == "darwin":
            if subprocess.run(["launchctl", "print", f"gui/{os.getuid()}"], stdout=subprocess.DEVNULL).returncode:
                print("::notice::Window not tested: no logged-in macOS desktop session")
                return
            helper = Path(directory) / "window"
            subprocess.run(["swiftc", "-", "-o", helper], input=MAC_CONTROLS, text=True, check=True, timeout=90)
            preflight = subprocess.run([helper, "preflight"], timeout=15)
            if preflight.returncode == 77:
                raise RuntimeError("The logged-in macOS runner needs Accessibility authorization to verify the window")
            preflight.check_returncode()
        elif target == "windows-x64" and sys.platform == "win32":
            import ctypes

            user32 = ctypes.windll.user32
            user32.OpenInputDesktop.restype = ctypes.c_void_p
            desktop = user32.OpenInputDesktop(0, False, 1)
            if not desktop:
                print("::notice::Window not tested: disposable Windows user has no interactive input desktop")
                return
            user32.CloseDesktop(ctypes.c_void_p(desktop))
            helper = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        else:
            raise RuntimeError("Native target does not match the host")

        output = subprocess.DEVNULL if target == "macos-arm64" else None
        process = subprocess.Popen([executable], stdin=subprocess.DEVNULL, stdout=output, stderr=output, cwd=directory)

        def inspect(action: str) -> set[str]:
            if target == "macos-arm64":
                command = [str(helper), str(process.pid), action]
            else:
                script = WINDOWS_CONTROLS.format(pid=process.pid) if action == "read" else f"if (!(Get-Process -Id {process.pid}).CloseMainWindow()) {{exit 1}}"
                command = [
                    str(helper),
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    "$ErrorActionPreference='Stop';[Console]::OutputEncoding=[Text.Encoding]::UTF8;" + script,
                ]
            return set(subprocess.check_output(command, encoding="utf-8", errors="replace", timeout=15).splitlines())

        try:
            wait_for_workbench(process, lambda: inspect("read"))
            inspect("close")
            require_shutdown(process)
        finally:
            cleanup(process, lambda: inspect("close"))


def run_window(target: str, application: Path) -> None:
    if target == "linux-x64":
        if sys.platform != "linux":
            raise RuntimeError("AppImage window check requires Linux")
        command = ["/usr/bin/python3", "-I", "-B", str(Path(__file__).resolve()), "x11", str(application / "AppRun")]
        driver = subprocess.Popen(command, start_new_session=True)
        try:
            code = driver.wait(timeout=330)
        except subprocess.TimeoutExpired:
            driver.terminate()
            try:
                driver.wait(timeout=35)
            except subprocess.TimeoutExpired:
                os.killpg(driver.pid, signal.SIGKILL)
                driver.wait(timeout=5)
            raise
        if code:
            raise subprocess.CalledProcessError(code, command)
        return
    if target == "macos-arm64":
        # Tauri rejects symlink ancestors such as /var. Resolve only our temporary directory, never the mounted bundle.
        mount = application.parent.resolve(strict=True) / application.name
        contents = mount / "Ragtime.app/Contents"
        binary = plistlib.loads((contents / "Info.plist").read_bytes())["CFBundleExecutable"]
        executable = contents / "MacOS" / binary
    else:
        executable = application / "ragtime-desktop.exe"
    native_window(target, executable)


def main(target: str, output: Path, revision: str) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ci = importlib.import_module("desktop_ci")

    installer = ci.audit_build(output, target, revision)
    manifest = json.loads((output / "manifest.json").read_bytes())
    with ci.unpack(installer, target) as (application, payload), tempfile.TemporaryDirectory() as folder:
        ci.verify_tree(payload, manifest["payload"])
        ci.check_installed_paths(application, output, target)
        scratch = Path(folder)
        if target == "macos-arm64":
            check_mac_profile(fresh=True)
        elif target == "linux-x64":
            os.environ["HOME"] = folder
            for key in ("XDG_DATA_HOME", "XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
                (scratch / key).mkdir(mode=0o700)
                os.environ[key] = str(scratch / key)
        try:
            run_window(target, application)
        except Exception:
            if target == "windows-x64":
                print(f"Recorded service failure: {recorded_failure(Path(os.environ['LOCALAPPDATA']) / 'com.ragtime.desktop')}", flush=True)
            raise
        finally:
            check_profile_closed(target, scratch)


if __name__ == "__main__":
    if os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("RUNNER_ENVIRONMENT") != "github-hosted":
        raise RuntimeError("Window checks require a disposable hosted runner")
    if sys.argv[1] == "x11":
        linux_window(Path(sys.argv[2]))
    else:
        main(sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3])
