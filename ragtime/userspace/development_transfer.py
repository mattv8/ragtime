"""Transfer grants for upload and export bytes; the service moves bytes only.

Issuance and every redemption re-check the bound identity live: the credential
or OAuth grant must still resolve to the bound user, the bound workspace (when
the principal is workspace-bound) and the required scope, and the user must
still hold the workspace role. Content authorization uses the stored origin
surface and route with the workspace as resource, under a fixed tool name per
direction. Store calls are synchronous and are offloaded to a worker thread.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from ragtime.config.settings import settings
from ragtime.content_protection.external import authorize_external_content
from ragtime.userspace.development_access import DevelopmentPrincipal
from ragtime.userspace.development_transfer_identity import (
    DevelopmentTransferIdentityError,
    development_transfer_binding_reference,
    resolve_transfer_principal,
)
from ragtime.userspace.development_transfer_store import (
    GRANT_SECONDS,
    MAX_BYTES,
    Binding,
    Transfer,
    TransferError,
    TransferStore,
)
from ragtime.userspace.service import userspace_service

TRANSFER_PATH_PREFIX = "/indexes/userspace/development/transfers"
UPLOAD_CONTENT_TYPE = "application/json; charset=utf-8"
UPLOAD_SCOPE = "write"
EXPORT_SCOPE = "read"
# Fixed server-side tool names; the store binding records only surface and route.
UPLOAD_TOOL = "transfer_stage_create"
STAGED_TOOL = "files_apply"
EXPORT_TOOL = "files_export"


class TransferRejected(Exception):
    """A request is malformed or violates a fixed byte rule; the code is public."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(code)
        self.status_code = status_code
        self.code = code
        self.message = message


class TransferBackendFailure(TransferError):
    """An unexpected identity or role backend failure with a fixed category."""

    def __init__(self, category: str) -> None:
        super().__init__("transfer unavailable")
        self.category = category


@dataclass(frozen=True)
class IssuedGrant:
    """A one-time bearer for one resource. The path is relative: no origin or host."""

    resource_id: str
    bearer: str = field(repr=False)
    direction: str
    bytes: int
    expires_in: int

    @property
    def method(self) -> str:
        return "PUT" if self.direction == "upload" else "GET"

    @property
    def path(self) -> str:
        return f"{TRANSFER_PATH_PREFIX}/{self.resource_id}"


class TransferService:
    def __init__(self, store: TransferStore) -> None:
        self._store = store

    async def cleanup_expired(self) -> None:
        await asyncio.to_thread(self._store.cleanup_expired)

    async def revoke_bearers(self, bearers: list[str]) -> None:
        await asyncio.to_thread(self._store.revoke_bearers, bearers)

    async def issue_upload(self, principal: DevelopmentPrincipal, *, workspace_id: str, sha256: str, size: int, surface: str, route: str) -> IssuedGrant:
        binding = await self._issuance_binding(principal, workspace_id, UPLOAD_SCOPE, surface, route)
        resource, bearer = await asyncio.to_thread(self._store.issue, binding, "upload", sha256, size)
        return IssuedGrant(resource, bearer, "upload", size, GRANT_SECONDS)

    async def issue_export(self, principal: DevelopmentPrincipal, *, workspace_id: str, payload: bytes, surface: str, route: str) -> IssuedGrant:
        """Authorize the exact export JSON bytes, then store them before exposing the bearer."""
        binding = await self._issuance_binding(principal, workspace_id, EXPORT_SCOPE, surface, route)
        candidate = _parse_json(payload)
        await _authorize_content(candidate, "outbound", principal, binding, EXPORT_TOOL, "transfer_export")
        digest = hashlib.sha256(payload).hexdigest()
        resource, bearer = await asyncio.to_thread(self._store.issue, binding, "download", digest, len(payload))
        await asyncio.to_thread(self._store.store_export, resource, payload, binding)
        return IssuedGrant(resource, bearer, "download", len(payload), GRANT_SECONDS)

    async def redeem_upload(
        self,
        resource_id: str,
        bearer: str,
        *,
        content_type: str | None,
        content_encoding: str | None,
        content_length: int | None,
        chunks: AsyncIterator[bytes],
    ) -> None:
        transfer = await self._lookup(resource_id, bearer, "upload")
        if content_type != UPLOAD_CONTENT_TYPE:
            raise TransferRejected(415, "unsupported_media_type", "Upload content type is not accepted.")
        if content_encoding is not None:
            raise TransferRejected(415, "unsupported_encoding", "Upload content encoding is not accepted.")
        if content_length is not None and content_length != transfer.bytes:
            raise TransferRejected(400, "size_mismatch", "Upload size does not match the grant.")
        principal = await _live_principal(transfer.binding, UPLOAD_SCOPE)
        await asyncio.to_thread(self._store.claim, resource_id, bearer)
        data = await _read_exact(chunks, transfer.bytes)
        if hashlib.sha256(data).hexdigest() != transfer.sha256:
            raise TransferRejected(400, "digest_mismatch", "Upload digest does not match the grant.")
        await _authorize_content(_parse_json(data), "inbound", principal, transfer.binding, UPLOAD_TOOL, "transfer_upload")
        await asyncio.to_thread(self._store.store_upload, resource_id, data)

    async def redeem_download(self, resource_id: str, bearer: str) -> bytes:
        transfer = await self._lookup(resource_id, bearer, "download")
        principal = await _live_principal(transfer.binding, EXPORT_SCOPE)
        await asyncio.to_thread(self._store.claim, resource_id, bearer)
        data = await asyncio.to_thread(self._store.take_export, resource_id, transfer.binding)
        await _authorize_content(_parse_json(data), "outbound", principal, transfer.binding, EXPORT_TOOL, "transfer_download")
        return data

    async def take_staged(self, resource_id: str, principal: DevelopmentPrincipal, *, workspace_id: str, surface: str, route: str) -> bytes:
        binding = await self._issuance_binding(principal, workspace_id, UPLOAD_SCOPE, surface, route)
        read = await asyncio.to_thread(self._store.read_staged, resource_id, binding)
        principal = await _live_principal(binding, UPLOAD_SCOPE)
        await _authorize_content(_parse_json(read), "inbound", principal, binding, STAGED_TOOL, "files_apply")
        taken = await asyncio.to_thread(self._store.take_staged, resource_id, binding)
        if taken != read:
            raise TransferError("transfer unavailable")
        return taken

    async def _issuance_binding(self, principal: DevelopmentPrincipal, workspace_id: str, scope: str, surface: str, route: str) -> Binding:
        """Check the caller's principal and build the binding it may issue under."""
        _check_claims(principal, workspace_id, scope)
        await _enforce_role(workspace_id, principal, scope)
        auth_kind, auth_ref = _call_identity(development_transfer_binding_reference, principal)
        return Binding(workspace_id, str(principal.user_id), scope, auth_kind, auth_ref, surface, route)

    async def _lookup(self, resource_id: str, bearer: str, direction: str) -> Transfer:
        transfer = await asyncio.to_thread(self._store.lookup, resource_id, bearer)
        if transfer.direction != direction:
            raise TransferError("transfer unavailable")
        return transfer


async def _live_principal(binding: Binding, scope: str) -> DevelopmentPrincipal:
    """Resolve the binding's credential or grant again, then recheck user, workspace, scope and role."""
    principal = await _call_identity_async(resolve_transfer_principal, binding.auth_kind, binding.auth_ref)
    if str(principal.user_id) != binding.user_id:
        raise TransferError("transfer unavailable")
    _check_claims(principal, binding.workspace_id, scope)
    await _enforce_role(binding.workspace_id, principal, scope)
    return principal


def _check_claims(principal: DevelopmentPrincipal, workspace_id: str, scope: str) -> None:
    """Account OAuth principals carry no workspace; a non-null workspace must match."""
    if principal.workspace_id is not None and principal.workspace_id != workspace_id:
        raise TransferError("transfer unavailable")
    if scope not in principal.scopes:
        raise TransferError("transfer unavailable")


async def _enforce_role(workspace_id: str, principal: DevelopmentPrincipal, scope: str) -> None:
    required_role = "viewer" if scope == EXPORT_SCOPE else "editor"
    try:
        await userspace_service.enforce_workspace_role(
            workspace_id,
            str(principal.user_id),
            required_role,
            is_admin=bool(principal.is_admin),
            sync_runtime_bootstrap=False,
        )
    except HTTPException:
        raise TransferError("transfer unavailable") from None
    except Exception:
        raise TransferBackendFailure("role") from None


def _call_identity(function: Callable[..., Any], *args: Any) -> Any:
    try:
        return function(*args)
    except DevelopmentTransferIdentityError:
        raise TransferError("transfer unavailable") from None
    except Exception:
        raise TransferBackendFailure("identity") from None


async def _call_identity_async(function: Callable[..., Awaitable[DevelopmentPrincipal]], *args: Any) -> DevelopmentPrincipal:
    try:
        return await function(*args)
    except DevelopmentTransferIdentityError:
        raise TransferError("transfer unavailable") from None
    except Exception:
        raise TransferBackendFailure("identity") from None


async def _authorize_content(
    candidate: Any,
    direction: str,
    principal: DevelopmentPrincipal,
    binding: Binding,
    tool_id: str,
    operation: str,
) -> None:
    # Core classification caps (per-candidate size ceilings) apply inside authorize_content.
    await authorize_external_content(
        candidate,
        direction=direction,
        principal=principal,
        surface=binding.surface,
        mcp_route=binding.route,
        tool_id=tool_id,
        resource_id=binding.workspace_id,
        operation=operation,
    )


async def _read_exact(chunks: AsyncIterator[bytes], expected: int) -> bytes:
    """Accumulate at most ``expected`` bytes, stopping at the first overflow."""
    data = bytearray()
    async for chunk in chunks:
        if len(data) + len(chunk) > expected:
            raise TransferRejected(413, "too_large", "Upload exceeds the granted size.")
        data.extend(chunk)
    if len(data) != expected:
        raise TransferRejected(400, "size_mismatch", "Upload size does not match the grant.")
    return bytes(data)


def _parse_json(data: bytes) -> Any:
    if len(data) > MAX_BYTES:
        raise TransferRejected(413, "too_large", "Transfer exceeds the size limit.")
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise TransferRejected(400, "invalid_json", "Transfer is not valid JSON.") from exc


@lru_cache(maxsize=1)
def get_transfer_service() -> TransferService:
    """Default service backed by the private store under ``INDEX_DATA_PATH``."""
    base = Path(os.environ.get("INDEX_DATA_PATH", settings.index_data_path))
    return TransferService(TransferStore(base))
