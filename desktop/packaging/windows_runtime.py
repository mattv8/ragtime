"""Verify the pinned Microsoft C runtime in a copied Windows desktop payload before sealing."""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import NamedTuple


class _Pin(NamedTuple):
    version: str
    sha256: str
    signer_sha256: str


# SHA-256 of the primary embedded signing certificate's DER, not the nested signature or a catalog signer.
_VC_SIGNER = "3fca21bb42a1f796c8535be8eec19e66823f5649c5f242bd81b4dd236e430a75"
_PINNED = {
    "python/vcruntime140.dll": _Pin("14.44.35211.0", "d5e4d9a3e835fa679450145d6a7d94e36573a509317111904d9b3712c30d9066", _VC_SIGNER),
    "python/vcruntime140_1.dll": _Pin("14.44.35211.0", "1f2d41c4aa5db0bc33ebf7b66d72943a817d7ce6cbe880502a9403823633093f", _VC_SIGNER),
    "python/Lib/site-packages/numpy.libs/msvcp140-a4c2229bdc2a2a630acdc095b4d86008.dll": _Pin(
        "14.40.33810.0",
        "a4c2229bdc2a2a630acdc095b4d86008e5c3e3bc7773174354f3da4f5beb9cde",
        "8e935c419247ca13b9b6583a0885163441605f9f0e9af4b08c8ca7bed8c35047",
    ),
}
# MIT-licensed ONNX Runtime from the locked wheel, not Visual C++ runtime code.
_OPEN_SOURCE = {
    "python/Lib/site-packages/onnxruntime/capi/onnxruntime.dll": "3d6bd02dc137b9a1dfdac045a52b147ffb920bb06ab812b08fc8e14279859855",
    "python/Lib/site-packages/onnxruntime/capi/onnxruntime_providers_shared.dll": "7ef797110a893f820db67a3f6cf38650110ccb3373567e3048fa8f3af1790040",
}
# All four MIT-licensed DLLs from the separately locked onnxruntime-gpu 1.28.0 wheel.
_CUDA = {
    "python/Lib/site-packages/onnxruntime/capi/onnxruntime.dll": "5f73a97a6ee66f44646ff37ac1f033a794e380d337fca960cc6e97b05ed0884a",
    "python/Lib/site-packages/onnxruntime/capi/onnxruntime_providers_shared.dll": "da6f94aebca695e8afb8beb18e9d797bce6a92837821f199ea207a4c6b75fa9d",
    "python/Lib/site-packages/onnxruntime/capi/onnxruntime_providers_cuda.dll": "0c61a2496e164000185b2b1f6a7de4b30b1f1c7d2ea2142e8f4143f5a8a2f395",
    "python/Lib/site-packages/onnxruntime/capi/onnxruntime_providers_tensorrt.dll": "64b748465d50eff9231456660280c4263338b514636a8261da142aac5218fd7c",
}
_MICROSOFT_COMPANY = "Microsoft Corporation"
_MICROSOFT_SIGNER = re.compile(r"^CN=Microsoft Corporation(,|$)")
_VC_FAMILY = re.compile(r"^(vcruntime|msvcp|msvcr|vccorlib|concrt|vcomp|mfc)\d", re.IGNORECASE)
_POWERSHELL = Path("System32", "WindowsPowerShell", "v1.0", "powershell.exe")
# Paths arrive on stdin as JSON; the script text is constant and contains no user data.
_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$paths = ConvertFrom-Json -InputObject ([Console]::In.ReadToEnd())
$records = foreach ($path in @($paths)) {
    $info = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($path)
    $signature = Get-AuthenticodeSignature -LiteralPath $path
    $signer = ''
    $signerSha256 = ''
    if ($null -ne $signature.SignerCertificate) {
        $signer = [string]$signature.SignerCertificate.Subject
        $sha256 = [System.Security.Cryptography.SHA256]::Create()
        try {
            $digest = $sha256.ComputeHash($signature.SignerCertificate.RawData)
            $signerSha256 = [BitConverter]::ToString($digest).Replace('-', '').ToLowerInvariant()
        } finally { $sha256.Dispose() }
    }
    [pscustomobject]@{
        Path = [string]$path
        FileVersion = '{0}.{1}.{2}.{3}' -f $info.FileMajorPart, $info.FileMinorPart, $info.FileBuildPart, $info.FilePrivatePart
        CompanyName = [string]$info.CompanyName
        SignatureStatus = [string]$signature.Status
        SignatureType = [string]$signature.SignatureType
        SignerSha256 = $signerSha256
        Signer = $signer
    }
}
ConvertTo-Json -InputObject @($records) -Depth 3 -Compress
"""


def _dlls(root: Path) -> list[Path]:
    dlls: list[Path] = []
    for path in root.rglob("*"):
        if path.is_symlink() or path.is_junction():
            raise ValueError("Unexpected link in the Windows runtime")
        if path.suffix.casefold() == ".dll" and path.is_file():
            dlls.append(path)
    return dlls


def _inspect(paths: list[Path]) -> dict[Path, dict[str, str]]:
    system = os.environ.get("SystemRoot")
    if not system:
        raise RuntimeError("Windows runtime verification requires SystemRoot")
    powershell = Path(system) / _POWERSHELL
    request = json.dumps([str(path) for path in paths]).encode("utf-8")
    completed = subprocess.run(
        [str(powershell), "-NoProfile", "-NonInteractive", "-Command", _SCRIPT],
        input=request,
        capture_output=True,
        check=True,
    )
    items = json.loads(completed.stdout.decode("utf-8-sig"))
    by_text = {str(path): path for path in paths}
    records: dict[Path, dict[str, str]] = {}
    for item in items:
        path = by_text.get(item["Path"])
        if path is None or path in records:
            raise ValueError("Unexpected Windows runtime inspection output")
        records[path] = item
    if len(records) != len(paths):
        raise ValueError("Incomplete Windows runtime inspection output")
    return records


def _is_microsoft(record: dict[str, str]) -> bool:
    return (
        record["CompanyName"] == _MICROSOFT_COMPANY
        or _MICROSOFT_SIGNER.match(record["Signer"]) is not None
        or any(record.get("SignerSha256") == pin.signer_sha256 for pin in _PINNED.values())
    )


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_pinned(relative: str, pin: _Pin, path: Path, record: dict[str, str]) -> None:
    digest = _sha256(path)
    kind = record.get("SignatureType", "")
    signer = record.get("SignerSha256", "")
    # Only emit bounded evidence, never the subject, absolute path or arbitrary inspection text.
    safe_kind = kind if kind in ("Authenticode", "Catalog", "None") else "unknown"
    safe_signer = signer if re.fullmatch("[0-9a-f]{64}", signer) else "missing-or-malformed"
    detail = f"{relative} (type={safe_kind}, signer_sha256={safe_signer}, file_sha256={digest})"
    if record["SignatureStatus"] != "Valid":
        raise ValueError(f"Invalid Microsoft signature for {detail}")
    if kind != "Authenticode":
        raise ValueError(f"Unexpected signature type for {detail}")
    if signer != pin.signer_sha256:
        raise ValueError(f"Unexpected signer for {detail}")
    if record["FileVersion"] != pin.version:
        raise ValueError(f"Unexpected version for {detail}")
    if digest != pin.sha256:
        raise ValueError(f"SHA-256 mismatch for {detail}")


def verify_windows_runtime(payload: Path, *, runtime: str = "cpu") -> None:
    """Fail closed unless the pinned VC++ DLLs are exact, Microsoft-signed, and no other Microsoft runtime DLL is present."""
    root = payload.resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    for relative in _PINNED:
        if not (root / relative).is_file():
            raise FileNotFoundError(root / relative)
    records = _inspect(_dlls(root))
    if runtime not in {"cpu", "cuda"}:
        raise ValueError("Unknown Windows search runtime")
    allowed = _CUDA if runtime == "cuda" else _OPEN_SOURCE
    if runtime == "cuda" and any(root / relative not in records for relative in _CUDA):
        raise ValueError("Missing ONNX CUDA runtime DLL")
    for path, record in records.items():
        relative = path.relative_to(root).as_posix()
        pin = _PINNED.get(relative)
        if pin is not None:
            _verify_pinned(relative, pin, path, record)
        elif relative in allowed:
            if _sha256(path) != allowed[relative]:
                raise ValueError(f"Unexpected Microsoft runtime DLL: {relative}")
        elif relative in _CUDA:
            raise ValueError(f"Unselected CUDA runtime DLL: {relative}")
        elif _is_microsoft(record) or _VC_FAMILY.match(path.name):
            raise ValueError(f"Unexpected Microsoft runtime DLL: {relative}")
