"""Launch the verified desktop shell in a disposable runner's graphical session."""

from __future__ import annotations

import importlib
import json
import os
import plistlib
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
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


def wait_for_workbench(process: subprocess.Popen, controls: Callable[[], set[str]]) -> None:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        code = process.poll()
        if code is not None:
            raise RuntimeError(f"Desktop exited before its workbench was ready (exit {code})")
        names = controls()
        if "Try again" in names:
            raise RuntimeError("Desktop displayed a startup error")
        if {"Chat", "Settings", "No model", "Connect a model"} <= names:
            return
        time.sleep(0.5)
    raise TimeoutError("No usable desktop workbench appeared")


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


def check_profile_closed(target: str, scratch: Path) -> None:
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

        process = subprocess.Popen([executable], stdin=subprocess.DEVNULL, cwd=directory)

        def inspect(action: str) -> set[str]:
            if target == "macos-arm64":
                command = [str(helper), str(process.pid), action]
            else:
                script = WINDOWS_CONTROLS.format(pid=process.pid) if action == "read" else f"if (!(Get-Process -Id {process.pid}).CloseMainWindow()) {{exit 1}}"
                command = [str(helper), "-NoProfile", "-NonInteractive", "-Command", "$ErrorActionPreference='Stop';" + script]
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
        contents = application / "Ragtime.app/Contents"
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
        if target != "windows-x64":
            os.environ["HOME"] = folder
        if target == "linux-x64":
            for key in ("XDG_DATA_HOME", "XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
                (scratch / key).mkdir(mode=0o700)
                os.environ[key] = str(scratch / key)
        try:
            run_window(target, application)
        finally:
            check_profile_closed(target, scratch)


if __name__ == "__main__":
    if os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("RUNNER_ENVIRONMENT") != "github-hosted":
        raise RuntimeError("Window checks require a disposable hosted runner")
    if sys.argv[1] == "x11":
        linux_window(Path(sys.argv[2]))
    else:
        main(sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3])
