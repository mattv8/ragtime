"""Set UTF-8 as the Windows process code page for the packaged database tools."""

import ctypes
import subprocess
import sys
import time
from pathlib import Path
from xml.dom import minidom
from xml.etree import ElementTree

_ASM_V1 = "urn:schemas-microsoft-com:asm.v1"
_ASM_V3 = "urn:schemas-microsoft-com:asm.v3"
_CODE_PAGE_NAMESPACE = "http://schemas.microsoft.com/SMI/2019/WindowsSettings"
_ASSEMBLY = f'<assembly xmlns="{_ASM_V1}" manifestVersion="1.0"/>'.encode("ascii")
_CREATEPROCESS_MANIFEST = 1
_RT_MANIFEST = 24
_LOAD_AS_DATAFILE = 0x02
_LOAD_AS_IMAGE_RESOURCE = 0x20
_RESOURCE_NOT_FOUND = {1812, 1813, 1814}
_WRITE_RETRY_DELAYS = (1, 3, 9)


def _has_manifest(executable: Path) -> bool:
    # Distinguish a missing resource from a failed extraction without parsing localized mt.exe diagnostics.
    if sys.platform != "win32":
        raise RuntimeError("Windows SDK manifest preparation requires Windows")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.LoadLibraryExW.argtypes = (ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_uint32)
    kernel.LoadLibraryExW.restype = ctypes.c_void_p
    kernel.FindResourceW.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
    kernel.FindResourceW.restype = ctypes.c_void_p
    kernel.FreeLibrary.argtypes = (ctypes.c_void_p,)
    handle = kernel.LoadLibraryExW(str(executable), None, _LOAD_AS_DATAFILE | _LOAD_AS_IMAGE_RESOURCE)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if kernel.FindResourceW(handle, _CREATEPROCESS_MANIFEST, _RT_MANIFEST):
            return True
        error = ctypes.get_last_error()
        if error in _RESOURCE_NOT_FOUND:
            return False
        raise ctypes.WinError(error)
    finally:
        kernel.FreeLibrary(handle)


def _child(parent: minidom.Element, namespace: str, name: str) -> minidom.Element:
    existing = [node for node in parent.getElementsByTagNameNS(namespace, name) if node.parentNode is parent]
    if len(existing) > 1:
        raise ValueError(f"Duplicate Windows manifest element: {name}")
    if existing:
        return existing[0]
    document = parent.ownerDocument
    assert document is not None
    child = document.createElementNS(namespace, name)
    child.setAttribute("xmlns", namespace)
    parent.appendChild(child)
    return child


def _with_utf8(source: bytes) -> bytes:
    with minidom.parseString(source) as document:
        root = document.documentElement
        if root is None or (root.namespaceURI, root.localName) != (_ASM_V1, "assembly"):
            raise ValueError("Invalid Windows application manifest")
        application = _child(root, _ASM_V3, "application")
        settings = _child(application, _ASM_V3, "windowsSettings")
        code_page = _child(settings, _CODE_PAGE_NAMESPACE, "activeCodePage")
        for node in list(code_page.childNodes):
            code_page.removeChild(node)
        code_page.appendChild(document.createTextNode("UTF-8"))
        return document.toxml(encoding="utf-8")


def _structure(node: ElementTree.Element) -> tuple:
    return node.tag, sorted(node.attrib.items()), (node.text or "").strip(), sorted(_structure(child) for child in node)


def _write_resource(command: list[str]) -> None:
    # Antivirus software can briefly lock a file that has just been copied, which makes mt.exe fail.
    for delay in _WRITE_RETRY_DELAYS:
        try:
            subprocess.run(command, check=True)
            return
        except subprocess.CalledProcessError:
            time.sleep(delay)
    subprocess.run(command, check=True)


def _embed_utf8(executable: Path, manifest: Path) -> None:
    resource = f"{executable};#{_CREATEPROCESS_MANIFEST}"
    extract = ["mt.exe", "-nologo", f"-inputresource:{resource}", f"-out:{manifest}"]
    manifest.unlink(missing_ok=True)
    if _has_manifest(executable):
        subprocess.run(extract, check=True)
        source = manifest.read_bytes()
    else:
        source = _ASSEMBLY
    merged = _with_utf8(source)
    manifest.write_bytes(merged)
    _write_resource(["mt.exe", "-nologo", "-manifest", str(manifest), f"-outputresource:{resource}"])
    manifest.unlink()
    subprocess.run(extract, check=True)
    if _structure(ElementTree.parse(manifest).getroot()) != _structure(ElementTree.fromstring(merged)):
        raise ValueError(f"Windows manifest verification failed for {executable.name}")


def prepare(payload: Path, work: Path) -> None:
    """Merge and verify manifests on copies, before the resource inventory is sealed."""
    postgres_tools = sorted((payload / "pg/bin").glob("*.exe"))
    if not postgres_tools:
        raise ValueError("Missing Windows PostgreSQL executables")
    python = payload / "python/python.exe"
    manifest = work / "windows-process.manifest"
    for executable in (python, *postgres_tools):
        _embed_utf8(executable, manifest)
    code_page_probe = "import ctypes, sys; sys.exit(None if ctypes.windll.kernel32.GetACP() == 65001 else 'Python process does not use UTF-8 ACP')"
    subprocess.run([str(python), "-I", "-B", "-c", code_page_probe], check=True, timeout=30)
