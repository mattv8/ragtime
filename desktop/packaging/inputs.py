"""Acquire pinned desktop build inputs without extracting or executing them."""

import hashlib
import json
import re
import time
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

SOURCES = Path(__file__).with_name("sources.json")
_ATTEMPTS = 4
_RETRY_DELAY = 5


def _acquire(source: dict[str, str], output: Path) -> Path:
    url = source["url"]
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
        raise ValueError("Expected a public HTTPS input URL")
    filename = source.get("filename", parsed.path.rsplit("/", 1)[-1])
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", filename):
        raise ValueError(f"Invalid input filename: {filename}")
    expected = source["sha256"]
    if not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise ValueError(f"Invalid SHA-256 pin for {filename}")

    destination = output / filename
    if not destination.is_symlink() and destination.is_file():
        with destination.open("rb") as cached:
            if hashlib.file_digest(cached, "sha256").hexdigest() == expected:
                return destination

    for attempt in range(1, _ATTEMPTS + 1):
        try:
            _download(url, expected, destination)
            break
        except (OSError, HTTPException) as error:
            permanent = isinstance(error, HTTPError) and error.code < 500 and error.code not in (408, 429)
            if permanent or attempt == _ATTEMPTS:
                raise
            time.sleep(_RETRY_DELAY * attempt)
    return destination


def _download(url: str, expected: str, destination: Path) -> None:
    digest = hashlib.sha256()
    with NamedTemporaryFile(dir=destination.parent, delete_on_close=False) as temporary:
        request = Request(url, headers={"User-Agent": "Ragtime-Desktop-Packaging/1.0"})
        if urlsplit(url).hostname == "api.github.com":
            request.add_header("Accept", "application/octet-stream")
        with urlopen(request, timeout=120) as response:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                temporary.write(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {destination.name}: got {digest.hexdigest()}")
        temporary.close()
        Path(temporary.name).replace(destination)


def acquire_inputs(target: str, output: Path) -> dict[str, Path]:
    """Return verified common and native inputs, refreshing invalid cached files."""
    sources = json.loads(SOURCES.read_text(encoding="utf-8"))
    if target == "common" or target not in sources:
        raise ValueError(f"Unsupported desktop target: {target}")
    output.mkdir(parents=True, exist_ok=True)
    selected = sources["common"] | sources[target]
    return {name: _acquire(source, output) for name, source in selected.items()}
