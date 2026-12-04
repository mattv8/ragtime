"""Byte endpoints for transfer grants. The grant header is the only authority.

Cookies, Authorization headers and CORS are never consulted, query strings are
refused, and error bodies use fixed codes without candidate or grant data.
"""

from __future__ import annotations

import asyncio
import re
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.middleware.cors import CORSMiddleware

from ragtime.content_protection.external import public_error_detail
from ragtime.userspace.development_transfer import (
    TRANSFER_PATH_PREFIX,
    TransferRejected,
    TransferService,
    get_transfer_service,
)
from ragtime.userspace.development_transfer_store import TransferError

router = APIRouter(prefix=TRANSFER_PATH_PREFIX, tags=["User Space Development"])
GRANT_HEADER = "X-Ragtime-Transfer-Grant"
STREAM_CHUNK_BYTES = 64 * 1024
MAX_CONCURRENT_REQUESTS = 8
UPLOAD_TIMEOUT_SECONDS = 30
_active_requests = 0
_admission_lock = threading.Lock()
_UNAVAILABLE = {"code": "transfer_unavailable", "message": "Transfer is unavailable."}
_NO_STORE = {"Cache-Control": "private, no-store", "Referrer-Policy": "no-referrer", "X-Content-Type-Options": "nosniff"}
_RESOURCE_ID = re.compile(r"[0-9a-f]{32}\Z")
_BEARER = re.compile(r"[A-Za-z0-9_-]{43}\Z")


class TransferCORSMiddleware(CORSMiddleware):
    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        root = scope.get("root_path", "").rstrip("/")
        if root and (path == root or path.startswith(root + "/")):
            path = path[len(root) :]
        if scope["type"] != "http" or not (path == TRANSFER_PATH_PREFIX or path.startswith(TRANSFER_PATH_PREFIX + "/")):
            await super().__call__(scope, receive, send)
            return

        async def send_no_store(message):
            if message["type"] == "http.response.start":
                headers = [(key, value) for key, value in message.get("headers", []) if key.lower() != b"cache-control"]
                message = {**message, "headers": [*headers, (b"cache-control", b"private, no-store")]}
            await send(message)

        await self.app(scope, receive, send_no_store)


def _grant(request: Request, resource_id: str) -> str:
    origins = request.headers.getlist("origin")
    if origins:
        try:
            origin = urlsplit(origins[0])
            expected = urlsplit(str(request.base_url))
            same_origin = (
                len(origins) == 1
                and origin.scheme in {"http", "https"}
                and not origin.username
                and not origin.password
                and not origin.path
                and not origin.query
                and not origin.fragment
                and (origin.scheme, origin.hostname, origin.port or (443 if origin.scheme == "https" else 80))
                == (expected.scheme, expected.hostname, expected.port or (443 if expected.scheme == "https" else 80))
            )
        except ValueError:
            same_origin = False
        if not same_origin:
            raise HTTPException(status_code=403, detail=_UNAVAILABLE)
    if request.url.query:
        raise HTTPException(status_code=400, detail={"code": "invalid_transfer_request", "message": "Transfer requests take no query."})
    values = request.headers.getlist(GRANT_HEADER)
    if len(values) != 1 or not values[0]:
        raise HTTPException(status_code=401, detail={"code": "transfer_grant_required", "message": "A transfer grant is required."})
    if not _RESOURCE_ID.fullmatch(resource_id) or not _BEARER.fullmatch(values[0]):
        raise HTTPException(status_code=404, detail=_UNAVAILABLE)
    return values[0]


async def _stream(data: bytes) -> AsyncIterator[bytes]:
    view = memoryview(data)
    for start in range(0, len(view), STREAM_CHUNK_BYTES):
        yield bytes(view[start : start + STREAM_CHUNK_BYTES])


@asynccontextmanager
async def _admit():
    global _active_requests
    with _admission_lock:
        if _active_requests >= MAX_CONCURRENT_REQUESTS:
            raise HTTPException(status_code=503, detail=_UNAVAILABLE)
        _active_requests += 1
    try:
        yield
    finally:
        with _admission_lock:
            _active_requests -= 1


async def _timed_chunks(request: Request) -> AsyncIterator[bytes]:
    try:
        async with asyncio.timeout(UPLOAD_TIMEOUT_SECONDS):
            async for chunk in request.stream():
                yield chunk
    except TimeoutError:
        raise TransferRejected(408, "upload_timeout", "Upload timed out.") from None


def _public_failure(exc: Exception) -> HTTPException:
    if isinstance(exc, TransferRejected):
        return HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message})
    if callable(getattr(exc, "public_detail", None)):
        # Content-protection denials carry a fixed envelope; the candidate is never echoed.
        detail = public_error_detail(exc)
        status = {"content_denied": 403, "operation_completed_response_withheld": 403, "content_unclassifiable": 422, "policy_changed": 409}.get(
            detail.get("code") or "", 503
        )
        return HTTPException(status_code=status, detail=detail)
    if isinstance(exc, TransferError):
        return HTTPException(status_code=404, detail=_UNAVAILABLE)
    return HTTPException(status_code=503, detail={"code": "transfer_failed", "message": "Transfer could not be completed."})


@router.put("/{resource_id}")
async def upload_transfer(
    resource_id: str,
    request: Request,
    service: TransferService = Depends(get_transfer_service),
) -> dict[str, str]:
    grant = _grant(request, resource_id)
    declared_length = _content_length(request)
    try:
        async with _admit():
            await service.redeem_upload(
                resource_id,
                grant,
                content_type=request.headers.get("content-type"),
                content_encoding=request.headers.get("content-encoding"),
                content_length=declared_length,
                chunks=_timed_chunks(request),
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise _public_failure(exc) from None
    return {"status": "staged"}


@router.get("/{resource_id}")
async def download_transfer(
    resource_id: str,
    request: Request,
    service: TransferService = Depends(get_transfer_service),
) -> StreamingResponse:
    grant = _grant(request, resource_id)
    try:
        async with _admit():
            data = await service.redeem_download(resource_id, grant)
    except HTTPException:
        raise
    except Exception as exc:
        raise _public_failure(exc) from None
    return StreamingResponse(
        _stream(data),
        media_type="application/json",
        headers={**_NO_STORE, "Content-Length": str(len(data))},
    )


def _content_length(request: Request) -> int | None:
    value = request.headers.get("content-length")
    if value is None:
        return None
    if len(value) > 8 or not value.isascii() or not value.isdigit():
        raise HTTPException(status_code=400, detail={"code": "size_mismatch", "message": "Upload size does not match the grant."})
    return int(value)
