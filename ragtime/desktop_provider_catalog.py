"""Transactional storage for Desktop's verified provider model metadata."""

import hashlib
import hmac
import json
import re
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from ragtime.core.model_providers import LLM_PROVIDER_NAMES
from ragtime.core.profiles import desktop_launch

_VERSION = 1
_MAX_BYTES = 131072
_MAX_MODELS = 2048
_MAX_ID_LENGTH = 512
_IDENTITY = re.compile(r"[0-9a-f]{64}\Z")


def _canonical_endpoint(endpoint: str) -> str:
    if not endpoint:
        return ""
    try:
        url = urlsplit(endpoint)
        port = url.port
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
            or port == 0
            or url.netloc.endswith(":")
            or any(char.isspace() or ord(char) < 32 for char in endpoint)
        ):
            raise ValueError
        return urlunsplit((url.scheme, url.netloc.lower(), url.path.rstrip("/"), "", ""))
    except ValueError:
        raise ValueError("Invalid provider endpoint") from None


def connection_identity(provider: str, endpoint: str, credential: str) -> str:
    """Bind a verified connection to this profile without retaining its credential."""
    launch = desktop_launch()
    if launch is None or not launch.encryption_key:
        raise ValueError("Desktop profile unavailable")
    if provider not in LLM_PROVIDER_NAMES or not isinstance(endpoint, str) or not isinstance(credential, str):
        raise ValueError("Invalid provider identity")
    fields = [provider, _canonical_endpoint(endpoint), credential]
    payload = json.dumps(fields, ensure_ascii=True, separators=(",", ":")).encode()
    return hmac.new(launch.encryption_key.encode(), b"desktop-provider-identity-v1\0" + payload, hashlib.sha256).hexdigest()


def identity_matches(identity: str, provider: str, endpoint: str, credential: str) -> bool:
    try:
        if not isinstance(identity, str) or not _IDENTITY.fullmatch(identity):
            return False
        return hmac.compare_digest(identity, connection_identity(provider, endpoint, credential))
    except (TypeError, ValueError):
        return False


def _validate(entries: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(entries, dict) or len(entries) > len(LLM_PROVIDER_NAMES):
        raise ValueError("Invalid verified model catalog")
    model_count = 0
    for provider, entry in entries.items():
        if provider not in LLM_PROVIDER_NAMES or not isinstance(entry, dict) or set(entry) != {"identity", "models"}:
            raise ValueError("Invalid verified model catalog")
        identity, models = entry["identity"], entry["models"]
        if not isinstance(identity, str) or not _IDENTITY.fullmatch(identity) or not isinstance(models, dict):
            raise ValueError("Invalid verified model catalog")
        model_count += len(models)
        if model_count > _MAX_MODELS:
            raise ValueError("Invalid verified model catalog")
        for scoped, context in models.items():
            prefix = f"{provider}::"
            if (
                not isinstance(scoped, str)
                or not scoped.startswith(prefix)
                or len(scoped) <= len(prefix)
                or len(scoped) > _MAX_ID_LENGTH
                or any(ord(char) < 32 for char in scoped)
                or type(context) is not int
                or not 0 < context < 2**63
            ):
                raise ValueError("Invalid verified model catalog")
    try:
        encoded = json.dumps({"version": _VERSION, "providers": entries}, ensure_ascii=True, separators=(",", ":"))
    except (TypeError, ValueError):
        raise ValueError("Invalid verified model catalog") from None
    if len(encoded.encode()) > _MAX_BYTES:
        raise ValueError("Invalid verified model catalog")
    return entries


async def load(tx: Any) -> dict[str, dict[str, Any]]:
    """Read through a caller-owned transaction; corrupt data raises ValueError."""
    rows = await tx.query_raw("SELECT catalog FROM desktop_verified_models WHERE id = 1")
    if not rows:
        return {}
    document = rows[0]["catalog"]
    if isinstance(document, str):
        if len(document.encode()) > _MAX_BYTES:
            raise ValueError("Invalid verified model catalog")
        try:
            document = json.loads(document)
        except (ValueError, RecursionError):
            raise ValueError("Invalid verified model catalog") from None
    if not isinstance(document, dict) or set(document) != {"version", "providers"} or type(document["version"]) is not int or document["version"] != _VERSION:
        raise ValueError("Invalid verified model catalog")
    return _validate(document["providers"])


async def save(tx: Any, entries: dict[str, dict[str, Any]]) -> None:
    """Write within the caller's transaction; never commit it here."""
    _validate(entries)
    document = json.dumps({"version": _VERSION, "providers": entries}, ensure_ascii=True, separators=(",", ":"))
    await tx.execute_raw(
        "INSERT INTO desktop_verified_models (id, catalog) VALUES (1, $1::jsonb) ON CONFLICT (id) DO UPDATE SET catalog = EXCLUDED.catalog",
        document,
    )
