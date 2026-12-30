"""Private desktop sign-in router for GitHub Copilot and OpenAI Codex device flows.

Each app lifespan owns one ``DesktopDeviceAuth`` with its own pending requests.
Only vendor public deployments are offered. Failures are reduced to fixed
messages at this boundary, and no token leaves through a response.

Ordering per provider:

* ``_op_locks`` serialize start and poll. Poll holds one through its network
  exchange, and cancel, clear and close never wait on it.
* Every settings write runs as a commit task that is tracked per provider and
  shielded from its caller. The task takes ``_commit_locks``, checks admission,
  performs the write-only seam, and records the decision from the write's own
  exit. Cancel and close wait only for that decision.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from ragtime import desktop_models
from ragtime.core.app_settings import invalidate_settings_cache
from ragtime.core.copilot_api import COPILOT_DEFAULT_BASE_URL
from ragtime.core.copilot_auth import exchange_github_token_for_copilot_token
from ragtime.core.logging import get_logger
from ragtime.core.openai_codex_auth import OPENAI_CODEX_DEFAULT_BASE_URL, OPENAI_CODEX_ISSUER
from ragtime.core.provider_device_flow import DeviceFlowError, GithubCopilotDeviceFlow, OpenAICodexDeviceFlow
from ragtime.indexer.repository import repository as default_repository
from ragtime.rag import rag

logger = get_logger(__name__)

GITHUB_COPILOT = "github_copilot"
OPENAI_CODEX = "openai_codex"
PROVIDERS = (GITHUB_COPILOT, OPENAI_CODEX)
PROVIDER_LABELS = {GITHUB_COPILOT: "GitHub Copilot", OPENAI_CODEX: "OpenAI Codex"}
PUBLIC_DEPLOYMENTS = {GITHUB_COPILOT: "github.com", OPENAI_CODEX: "openai.com"}
VERIFICATION_HOSTS = {GITHUB_COPILOT: "github.com", OPENAI_CODEX: urlsplit(OPENAI_CODEX_ISSUER).hostname or ""}
# Same default and environment override as the Web route constant.
GITHUB_COPILOT_CLIENT_ID = os.getenv("GITHUB_COPILOT_CLIENT_ID", "Iv1.b507a08c87ecfe98")

_CLEAR_FIELDS: dict[str, dict[str, Any]] = {
    GITHUB_COPILOT: {
        "github_copilot_access_token": "",
        "github_copilot_refresh_token": "",
        "github_copilot_oauth_refresh_token": "",
        "github_copilot_token_expires_at": None,
        "github_copilot_enterprise_url": "",
        "github_copilot_base_url": COPILOT_DEFAULT_BASE_URL,
    },
    OPENAI_CODEX: {
        "openai_codex_access_token": "",
        "openai_codex_refresh_token": "",
        "openai_codex_token_expires_at": None,
        "openai_codex_account_id": "",
        "openai_codex_base_url": OPENAI_CODEX_DEFAULT_BASE_URL,
    },
}


class DeviceAuthStatus(BaseModel):
    connected: bool
    base_url: str
    token_expires_at: datetime | None = None
    deployment_type: str | None = None
    enterprise_url: str | None = None


class DeviceStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deployment_type: str | None = None
    enterprise_url: None = None


class DeviceStartResponse(BaseModel):
    success: bool
    request_id: str
    verification_uri: str
    verification_uri_complete: str | None = None
    user_code: str
    interval: int
    expires_in: int
    deployment_type: str | None = None
    enterprise_url: str | None = None


class DeviceRequestRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1, max_length=256)


class DevicePollResponse(BaseModel):
    success: bool
    status: Literal["pending", "connected", "failed", "expired"]
    message: str
    retry_after_seconds: int | None = None


class DeviceCancelResponse(BaseModel):
    """``outcome`` says who won: ``won`` (nothing saved), ``too_late`` (saved first),
    ``already_ended`` (ended without a saved connection), or ``unknown`` (the write's
    result could not be determined; check status before signing in again)."""

    success: bool
    status: Literal["cancelled", "connected", "unknown"]
    outcome: Literal["won", "too_late", "already_ended", "unknown"]
    message: str


class DeviceClearResponse(BaseModel):
    success: bool
    message: str


@dataclass(frozen=True)
class _Commit:
    decision: Literal["committed", "failed", "blocked", "unknown"]
    failure: BaseException | None = None


class _SignInCancelled(Exception):
    """Raised inside a poll when its request was stale at admission."""


class _CommitUnknown(Exception):
    """Raised inside a poll when the write ended without a known decision."""


class _GuardedRepository:
    """Settings writer admitted only for a request that is still current.

    The write runs in a shielded commit task, so a caller that disconnects after
    admission does not change its outcome. The decision comes from that task.
    """

    def __init__(self, auth: DesktopDeviceAuth, provider: str, request_id: str, generation: int) -> None:
        self._auth = auth
        self._provider = provider
        self._request_id = request_id
        self._generation = generation
        self.blocked = False
        self.unknown = False

    async def update_settings(self, values: dict) -> None:
        task = self._auth._spawn_commit(self._provider, values, self._request_id, self._generation)
        commit = await asyncio.shield(task)
        if commit.decision == "committed":
            return
        if commit.decision == "blocked":
            self.blocked = True
            raise _SignInCancelled()
        if commit.decision == "failed" and commit.failure is not None:
            raise commit.failure
        self.unknown = True
        raise _CommitUnknown()


def _trusted_https_url(value: str, host: str) -> bool:
    """Accept only an HTTPS URL on the provider's expected host, without credentials."""
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError:
        return False
    return parts.scheme == "https" and parts.hostname == host and parts.username is None and parts.password is None and port in (None, 443)


class DesktopDeviceAuth:
    """Launch-scoped device sign-in state for Copilot and Codex."""

    def __init__(self, *, repository: Any = default_repository, copilot_client_id: str = GITHUB_COPILOT_CLIENT_ID) -> None:
        self._repository = repository
        self._copilot_pending: dict[str, dict[str, Any]] = {}
        self._codex_pending: dict[str, dict[str, Any]] = {}
        self._copilot = GithubCopilotDeviceFlow(client_id=copilot_client_id, pending=self._copilot_pending)
        self._codex = OpenAICodexDeviceFlow(pending=self._codex_pending)
        self._pending = {GITHUB_COPILOT: self._copilot_pending, OPENAI_CODEX: self._codex_pending}
        self._op_locks = {provider: asyncio.Lock() for provider in PROVIDERS}
        self._commit_locks = {provider: asyncio.Lock() for provider in PROVIDERS}
        self._tasks: dict[str, set[asyncio.Task]] = {provider: set() for provider in PROVIDERS}
        self._request_tasks: dict[str, dict[str, asyncio.Task]] = {provider: {} for provider in PROVIDERS}
        self._decisions: dict[str, dict[str, str]] = {provider: {} for provider in PROVIDERS}
        self._writing: dict[str, str | None] = dict.fromkeys(PROVIDERS)
        self._generations: dict[str, int] = dict.fromkeys(PROVIDERS, 0)
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise HTTPException(503, "Desktop sign-in is shutting down")

    def _admits(self, provider: str, request_id: str, generation: int) -> bool:
        return not self._closed and self._generations[provider] == generation and request_id in self._pending[provider]

    def _invalidate(self, provider: str) -> None:
        """Mark every pending request stale; an admitted write is not affected."""
        self._generations[provider] += 1
        self._pending[provider].clear()

    def _spawn_commit(
        self,
        provider: str,
        values: dict[str, Any],
        request_id: str | None = None,
        generation: int | None = None,
    ) -> asyncio.Task:
        """Start a tracked commit task; ``request_id`` None means an unconditional clear."""
        task = asyncio.ensure_future(self._commit(provider, values, request_id, generation))
        self._tasks[provider].add(task)
        task.add_done_callback(self._tasks[provider].discard)
        if request_id is not None:
            tracked_request_id = request_id
            self._request_tasks[provider][tracked_request_id] = task

            def _discard_request(_done: object, p: str = provider, r: str = tracked_request_id) -> None:
                self._request_tasks[p].pop(r, None)

            task.add_done_callback(_discard_request)
        return task

    async def _commit(
        self,
        provider: str,
        values: dict[str, Any],
        request_id: str | None,
        generation: int | None,
    ) -> _Commit:
        async with self._commit_locks[provider]:
            if request_id is None:
                self._decisions[provider].clear()
            elif not self._admits(provider, request_id, generation or 0):
                self._decisions[provider][request_id] = "blocked"
                return _Commit("blocked")
            self._writing[provider] = request_id
            decision: Literal["committed", "failed", "unknown"] = "unknown"
            failure: BaseException | None = None
            try:
                async with desktop_models.selection_lock:
                    await self._repository.write_settings(values)
                    decision = "committed"
                    self._publish_auth_change(provider, values)
            except Exception as error:
                if decision != "committed":
                    decision, failure = "failed", error
                else:
                    raise
            finally:
                # Runs on caller cancellation too, so a write that reached its
                # exit still records its real decision.
                self._writing[provider] = None
                if request_id is not None:
                    self._decisions[provider][request_id] = decision
                    if decision == "committed":
                        self._pending[provider].pop(request_id, None)
            return _Commit(decision, failure)

    async def status(self, provider: str) -> dict[str, Any]:
        settings = await self._repository.get_settings()
        if provider == GITHUB_COPILOT:
            enterprise_url = settings.github_copilot_enterprise_url or None
            return {
                "connected": bool((settings.github_copilot_access_token or "").strip()),
                "deployment_type": "enterprise" if enterprise_url else "github.com",
                "enterprise_url": enterprise_url,
                "base_url": settings.github_copilot_base_url or COPILOT_DEFAULT_BASE_URL,
                "token_expires_at": settings.github_copilot_token_expires_at,
            }
        connected = bool((settings.openai_codex_access_token or "").strip() or (settings.openai_codex_refresh_token or "").strip())
        return {
            "connected": connected,
            "base_url": settings.openai_codex_base_url or OPENAI_CODEX_DEFAULT_BASE_URL,
            "token_expires_at": settings.openai_codex_token_expires_at,
        }

    async def start(self, provider: str) -> dict[str, Any]:
        async with self._op_locks[provider]:
            self._ensure_open()
            label = PROVIDER_LABELS[provider]
            try:
                if provider == GITHUB_COPILOT:
                    payload = await self._copilot.start(deployment_type="github.com", enterprise_url=None)
                else:
                    payload = await self._codex.start()
            except DeviceFlowError as error:
                logger.warning("%s device start rejected (%s)", label, error.status_code)
                raise HTTPException(502, f"{label} sign-in could not start. Try again.") from error
            except Exception as error:
                logger.warning("%s device start failed (%s)", label, type(error).__name__)
                raise HTTPException(502, f"{label} sign-in could not start. Try again.") from error

            request_id = payload["request_id"]
            verification = payload.get("verification_uri")
            complete = payload.get("verification_uri_complete") or None
            host = VERIFICATION_HOSTS[provider]
            if not (
                isinstance(verification, str)
                and _trusted_https_url(verification, host)
                and (complete is None or (isinstance(complete, str) and _trusted_https_url(complete, host)))
            ):
                self._pending[provider].pop(request_id, None)
                raise HTTPException(502, f"{label} sign-in returned an unexpected verification address.")
            if self._closed:
                # Close ran during the device request; do not leave a live request behind.
                self._pending[provider].pop(request_id, None)
                self._ensure_open()
            return {
                "success": True,
                "request_id": request_id,
                "verification_uri": verification,
                "verification_uri_complete": complete,
                "user_code": payload.get("user_code", ""),
                "interval": payload["interval"],
                "expires_in": payload["expires_in"],
                "deployment_type": payload.get("deployment_type"),
                "enterprise_url": payload.get("enterprise_url"),
            }

    async def poll(self, provider: str, request_id: str) -> dict[str, Any]:
        async with self._op_locks[provider]:
            self._ensure_open()
            label = PROVIDER_LABELS[provider]
            guard = _GuardedRepository(self, provider, request_id, self._generations[provider])
            try:
                if provider == GITHUB_COPILOT:
                    payload = await self._copilot.poll(
                        request_id,
                        repository=guard,
                        exchange_token=exchange_github_token_for_copilot_token,
                    )
                else:
                    payload = await self._codex.poll(request_id, repository=guard)
            except DeviceFlowError as error:
                raise HTTPException(error.status_code, error.detail) from error
            except _SignInCancelled:
                return self._stale_outcome(provider, label)
            except _CommitUnknown:
                return self._unknown_outcome(label)
            except Exception as error:
                logger.warning("%s device poll failed (%s)", label, type(error).__name__)
                self._pending[provider].pop(request_id, None)
                return _poll_outcome(success=False, status="failed", message=f"{label} sign-in failed. Start again.")

            if guard.blocked:
                return self._stale_outcome(provider, label)
            if guard.unknown:
                return self._unknown_outcome(label)
            status = payload.get("status")
            if status not in ("pending", "connected", "failed", "expired"):
                status = "failed"
            if status != "pending":
                self._pending[provider].pop(request_id, None)
            if status == "failed":
                return _poll_outcome(success=False, status=status, message=f"{label} sign-in failed. Start again.")
            return _poll_outcome(
                success=bool(payload.get("success")),
                status=status,
                message=str(payload.get("message", "")),
                retry_after_seconds=payload.get("retry_after_seconds"),
            )

    def _stale_outcome(self, provider: str, label: str) -> dict[str, Any]:
        if self._closed:
            message = f"{label} sign-in ended because Desktop is shutting down."
        else:
            message = f"{label} sign-in was cancelled. Start again."
        return _poll_outcome(success=False, status="failed", message=message)

    @staticmethod
    def _unknown_outcome(label: str) -> dict[str, Any]:
        return _poll_outcome(
            success=False,
            status="failed",
            message=f"{label} sign-in result is unknown. Check status before signing in again.",
        )

    async def cancel(self, provider: str, request_id: str) -> dict[str, Any]:
        self._ensure_open()
        was_pending = request_id in self._pending[provider]
        # Invalidate before admission: a commit that has not started is blocked.
        self._pending[provider].pop(request_id, None)
        task = self._request_tasks[provider].get(request_id)
        if task is not None and not task.done():
            # Admitted or queued: wait for the actual decision, not for the network.
            await asyncio.wait({task})
        return self._settled(provider, request_id, was_pending)

    def _settled(self, provider: str, request_id: str, was_pending: bool) -> dict[str, Any]:
        decision = self._decisions[provider].get(request_id)
        if decision == "committed":
            return {
                "success": True,
                "status": "connected",
                "outcome": "too_late",
                "message": "Sign-in finished before cancel; the connection was saved.",
            }
        if decision == "unknown":
            return {
                "success": True,
                "status": "unknown",
                "outcome": "unknown",
                "message": "The sign-in write ended without a known result. Check status.",
            }
        if decision == "blocked" or (decision is None and was_pending):
            return {"success": True, "status": "cancelled", "outcome": "won", "message": "Sign-in cancelled."}
        return {
            "success": True,
            "status": "cancelled",
            "outcome": "already_ended",
            "message": "Sign-in had already ended without saving a connection.",
        }

    @asynccontextmanager
    async def hold_for_disconnect(self, provider: str) -> AsyncIterator[None]:
        """Stop provider sign-in work and keep commits out while a disconnect runs.

        Pending requests go stale at once. Commits already admitted finish first, and
        no commit for this provider can start until the block exits.
        """
        self._invalidate(provider)
        admitted = list(self._tasks[provider])
        if admitted:
            await asyncio.gather(*admitted, return_exceptions=True)
        async with self._commit_locks[provider]:
            self._decisions[provider].clear()
            yield

    async def clear(self, provider: str) -> dict[str, Any]:
        self._ensure_open()
        self._invalidate(provider)
        commit = await asyncio.shield(self._spawn_commit(provider, _CLEAR_FIELDS[provider]))
        if commit.decision != "committed":
            logger.warning("%s credential clear did not commit (%s)", PROVIDER_LABELS[provider], commit.decision)
            raise HTTPException(500, f"{PROVIDER_LABELS[provider]} credentials could not be cleared.")
        return {"success": True, "message": f"{PROVIDER_LABELS[provider]} credentials cleared."}

    def _publish_auth_change(self, provider: str, values: dict[str, Any]) -> None:
        """Publish changed credentials and retire the old verified account."""
        settings = rag._app_settings
        if not isinstance(settings, dict):
            return
        updates: dict[str, Any] = dict(values)
        verified = settings.get("_desktop_verified_models")
        if isinstance(verified, dict):
            prefix = f"{provider}::"
            updates["_desktop_verified_models"] = {key: value for key, value in verified.items() if not str(key).startswith(prefix)}
        identities = settings.get("_desktop_verified_identities")
        if isinstance(identities, dict):
            updates["_desktop_verified_identities"] = {key: value for key, value in identities.items() if key != provider}
        rag._app_settings = {**settings, **updates}
        invalidate_settings_cache()
        if settings.get("llm_provider") != provider:
            return
        rag.llm = None
        rag.desktop_context = None
        rag.agent_executor = rag.agent_executor_ui = None
        rag._request_prompt_cache.clear()
        if rag.desktop_tools is not None:
            rag.desktop_tools.clear()

    async def close(self) -> None:
        """Refuse new work, mark pending requests stale, and wait for commit tasks to decide."""
        self._closed = True
        for provider in PROVIDERS:
            self._invalidate(provider)
        tasks = [task for provider in PROVIDERS for task in list(self._tasks[provider])]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


def _poll_outcome(
    *,
    success: bool,
    status: str,
    message: str,
    retry_after_seconds: int | None = None,
) -> dict[str, Any]:
    return {"success": success, "status": status, "message": message, "retry_after_seconds": retry_after_seconds}


@asynccontextmanager
async def desktop_device_auth_lifetime(app: FastAPI) -> AsyncIterator[None]:
    """Create one device-auth service per app lifespan; close it on shutdown."""
    auth = DesktopDeviceAuth()
    app.state.desktop_device_auth = auth
    try:
        yield
    finally:
        await auth.close()


def _device_auth(request: Request) -> DesktopDeviceAuth:
    auth = getattr(request.app.state, "desktop_device_auth", None)
    if not isinstance(auth, DesktopDeviceAuth) or auth.closed:
        raise HTTPException(503, "Desktop sign-in is not available")
    return auth


def _provider(provider: str) -> str:
    if provider not in PROVIDERS:
        raise HTTPException(404, "Unknown provider sign-in")
    return provider


def _require_public_deployment(provider: str, body: DeviceStartRequest | None) -> None:
    if body is None or body.deployment_type in (None, PUBLIC_DEPLOYMENTS[provider]):
        return
    raise HTTPException(400, "Only the public provider deployment is available on Desktop")


router = APIRouter(prefix="/desktop/provider-auth")


@router.get("/{provider}/status")
async def get_device_auth_status(provider: str, auth: DesktopDeviceAuth = Depends(_device_auth)) -> DeviceAuthStatus:
    return DeviceAuthStatus(**(await auth.status(_provider(provider))))


@router.post("/{provider}/start")
async def start_device_auth(
    provider: str,
    body: DeviceStartRequest | None = None,
    auth: DesktopDeviceAuth = Depends(_device_auth),
) -> DeviceStartResponse:
    canonical = _provider(provider)
    _require_public_deployment(canonical, body)
    return DeviceStartResponse(**(await auth.start(canonical)))


@router.post("/{provider}/poll")
async def poll_device_auth(
    provider: str,
    body: DeviceRequestRef,
    auth: DesktopDeviceAuth = Depends(_device_auth),
) -> DevicePollResponse:
    return DevicePollResponse(**(await auth.poll(_provider(provider), body.request_id)))


@router.post("/{provider}/cancel")
async def cancel_device_auth(
    provider: str,
    body: DeviceRequestRef,
    auth: DesktopDeviceAuth = Depends(_device_auth),
) -> DeviceCancelResponse:
    return DeviceCancelResponse(**(await auth.cancel(_provider(provider), body.request_id)))


@router.post("/{provider}/clear")
async def clear_device_auth(provider: str, auth: DesktopDeviceAuth = Depends(_device_auth)) -> DeviceClearResponse:
    return DeviceClearResponse(**(await auth.clear(_provider(provider))))
