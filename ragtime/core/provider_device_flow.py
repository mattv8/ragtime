"""Reusable GitHub Copilot and OpenAI Codex device-authorization flows.

Each flow instance owns its pending requests, so web routes and other
launch-scoped callers can each pass their own dictionary. Persistence is
injected at call time through a settings repository. Failures that are
client-visible are raised as ``DeviceFlowError``; callers convert them to
their own transport error type.
"""

from __future__ import annotations

import re
import secrets
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from ragtime.core.app_settings import invalidate_settings_cache
from ragtime.core.copilot_api import COPILOT_DEFAULT_BASE_URL
from ragtime.core.logging import get_logger
from ragtime.core.openai_codex_auth import (
    OPENAI_CODEX_CLIENT_ID,
    OPENAI_CODEX_DEFAULT_BASE_URL,
    OPENAI_CODEX_ISSUER,
    extract_openai_codex_account_id,
)

logger = get_logger(__name__)

OAUTH_POLLING_SAFETY_MARGIN_SECONDS = 3

ExchangeCopilotToken = Callable[[str], Awaitable[tuple[str, datetime | None]]]


class DeviceFlowError(Exception):
    """Client-visible device flow failure carrying an HTTP-compatible status."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def normalize_github_domain(url_or_domain: str) -> str:
    """Normalize enterprise URL/domain to plain host."""
    value = (url_or_domain or "").strip()
    if not value:
        return ""
    value = re.sub(r"^https?://", "", value, flags=re.IGNORECASE)
    return value.rstrip("/")


def copilot_base_url_for_domain(domain: str) -> str:
    """Resolve Copilot API base URL for github.com vs enterprise domains."""
    normalized = normalize_github_domain(domain)
    if not normalized or normalized == "github.com":
        return COPILOT_DEFAULT_BASE_URL
    return f"https://copilot-api.{normalized}"


def _poll_result(
    *,
    success: bool,
    status: str,
    message: str,
    retry_after_seconds: int | None = None,
) -> dict[str, Any]:
    return {
        "success": success,
        "status": status,
        "message": message,
        "retry_after_seconds": retry_after_seconds,
    }


class GithubCopilotDeviceFlow:
    """GitHub device flow that stores a Copilot token on success."""

    def __init__(self, *, client_id: str, pending: dict[str, dict[str, Any]] | None = None) -> None:
        self.client_id = client_id
        self.pending: dict[str, dict[str, Any]] = {} if pending is None else pending

    async def start(self, *, deployment_type: str, enterprise_url: str | None) -> dict[str, Any]:
        """Request a device code and remember it for polling."""
        normalized_type = (deployment_type or "github.com").strip().lower()
        if normalized_type not in {"github.com", "enterprise"}:
            raise DeviceFlowError(400, "deployment_type must be 'github.com' or 'enterprise'")

        domain = "github.com"
        resolved_enterprise_url = None
        if normalized_type == "enterprise":
            domain = normalize_github_domain(enterprise_url or "")
            if not domain:
                raise DeviceFlowError(400, "enterprise_url is required for enterprise deployment")
            resolved_enterprise_url = domain

        device_code_url = f"https://{domain}/login/device/code"

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                headers = {
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                    "User-Agent": "ragtime",
                }

                # GitHub OAuth Apps do not always accept `models:read` in device flow.
                # Try broader scope first, then gracefully fall back to read:user.
                response = await client.post(
                    device_code_url,
                    headers=headers,
                    json={
                        "client_id": self.client_id,
                        "scope": "read:user models:read",
                    },
                )
                if response.status_code == 400:
                    logger.warning("GitHub device flow rejected models:read scope; retrying with read:user")
                    response = await client.post(
                        device_code_url,
                        headers=headers,
                        json={
                            "client_id": self.client_id,
                            "scope": "read:user",
                        },
                    )
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as e:
            raise DeviceFlowError(502, f"GitHub device flow request failed ({e.response.status_code})") from e
        except Exception as e:
            raise DeviceFlowError(502, f"Failed to start GitHub device flow: {str(e)}") from e

        request_id = secrets.token_urlsafe(24)
        interval = max(int(data.get("interval", 5)), 1)
        expires_in = max(int(data.get("expires_in", 900)), 60)
        self.pending[request_id] = {
            "device_code": data.get("device_code", ""),
            "domain": domain,
            "deployment_type": normalized_type,
            "enterprise_url": resolved_enterprise_url,
            "interval": interval,
            "expires_at": datetime.now(timezone.utc) + timedelta(seconds=expires_in),
        }

        return {
            "success": True,
            "request_id": request_id,
            "verification_uri": data.get("verification_uri", "https://github.com/login/device"),
            "verification_uri_complete": data.get("verification_uri_complete"),
            "user_code": data.get("user_code", ""),
            "interval": interval,
            "expires_in": expires_in,
            "deployment_type": normalized_type,
            "enterprise_url": resolved_enterprise_url,
        }

    async def poll(
        self,
        request_id: str,
        *,
        repository: Any,
        exchange_token: ExchangeCopilotToken,
    ) -> dict[str, Any]:
        """Poll GitHub for the device token and persist the Copilot token on success."""
        state = self.pending.get(request_id)
        if not state:
            raise DeviceFlowError(404, "Device authorization request not found")

        now = datetime.now(timezone.utc)
        if now >= state["expires_at"]:
            self.pending.pop(request_id, None)
            return _poll_result(success=False, status="expired", message="Device authorization code expired. Start again.")

        access_token_url = f"https://{state['domain']}/login/oauth/access_token"

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                response = await client.post(
                    access_token_url,
                    headers={
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                        "User-Agent": "ragtime",
                    },
                    json={
                        "client_id": self.client_id,
                        "device_code": state["device_code"],
                        "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    },
                )
                if not response.is_success:
                    return _poll_result(
                        success=False,
                        status="failed",
                        message=f"GitHub OAuth token request failed ({response.status_code}).",
                    )
                data = response.json()
        except Exception as e:
            return _poll_result(success=False, status="failed", message=f"GitHub OAuth polling failed: {str(e)}")

        access_token = data.get("access_token")
        if access_token:
            oauth_expires_in = data.get("expires_in")
            oauth_expires_at = None
            if isinstance(oauth_expires_in, (int, float)) and int(oauth_expires_in) > 0:
                oauth_expires_at = datetime.now(timezone.utc) + timedelta(seconds=int(oauth_expires_in))

            # Capture the OAuth refresh_token (ghr_*) if present.  GitHub Apps
            # with token expiration enabled return this alongside the access_token.
            # It can be used to obtain a new ghu_* after the original expires.
            oauth_refresh_token = (data.get("refresh_token") or "").strip()

            # Prefer Copilot bearer tokens for model/chat APIs.
            # Keep the raw OAuth token in refresh_token so we can re-exchange later.
            copilot_access_token = access_token
            copilot_expires_at = oauth_expires_at
            try:
                exchanged_token, exchanged_expires_at = await exchange_token(access_token)
                copilot_access_token = exchanged_token
                copilot_expires_at = exchanged_expires_at or oauth_expires_at
            except Exception as exchange_error:
                logger.warning(
                    "GitHub->Copilot token exchange failed; using OAuth token directly: %s",
                    exchange_error,
                )

            base_url = copilot_base_url_for_domain(state["domain"])
            settings_update: dict = {
                "github_copilot_access_token": copilot_access_token,
                # Keep OAuth token for future exchange refresh attempts.
                "github_copilot_refresh_token": access_token,
                "github_copilot_token_expires_at": copilot_expires_at,
                "github_copilot_enterprise_url": state.get("enterprise_url"),
                "github_copilot_base_url": base_url,
            }
            # Always write, so a sign-in without a refresh token cannot inherit
            # the previous account's OAuth refresh token.
            settings_update["github_copilot_oauth_refresh_token"] = oauth_refresh_token
            await repository.update_settings(settings_update)
            invalidate_settings_cache()
            self.pending.pop(request_id, None)
            return _poll_result(success=True, status="connected", message="GitHub Copilot connected successfully.")

        oauth_error = data.get("error")
        if oauth_error == "authorization_pending":
            retry_after = max(
                int(state.get("interval", 5)) + OAUTH_POLLING_SAFETY_MARGIN_SECONDS,
                1,
            )
            return _poll_result(
                success=True,
                status="pending",
                message="Waiting for authorization in browser...",
                retry_after_seconds=retry_after,
            )

        if oauth_error == "slow_down":
            new_interval = int(data.get("interval") or state.get("interval", 5)) + 5
            state["interval"] = max(new_interval, 1)
            retry_after = state["interval"] + OAUTH_POLLING_SAFETY_MARGIN_SECONDS
            return _poll_result(
                success=True,
                status="pending",
                message="GitHub requested slower polling; retrying...",
                retry_after_seconds=retry_after,
            )

        if oauth_error:
            self.pending.pop(request_id, None)
            return _poll_result(success=False, status="failed", message=f"GitHub OAuth failed: {oauth_error}")

        return _poll_result(success=False, status="failed", message="GitHub OAuth did not return a token.")

    def cancel(self, request_id: str) -> None:
        """Forget a pending request so a later poll cannot save its token."""
        self.pending.pop(request_id, None)


class OpenAICodexDeviceFlow:
    """OpenAI Codex device flow that stores Codex tokens on success."""

    def __init__(self, *, pending: dict[str, dict[str, Any]] | None = None) -> None:
        self.pending: dict[str, dict[str, Any]] = {} if pending is None else pending

    async def start(self) -> dict[str, Any]:
        """Request a device code and remember it for polling."""
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                response = await client.post(
                    f"{OPENAI_CODEX_ISSUER}/api/accounts/deviceauth/usercode",
                    headers={
                        "Content-Type": "application/json",
                        "User-Agent": "ragtime",
                    },
                    json={"client_id": OPENAI_CODEX_CLIENT_ID},
                )
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as e:
            raise DeviceFlowError(502, f"OpenAI Codex device flow request failed ({e.response.status_code})") from e
        except Exception as e:
            raise DeviceFlowError(502, f"Failed to start OpenAI Codex device flow: {str(e)}") from e

        request_id = secrets.token_urlsafe(24)
        interval = max(int(data.get("interval") or 5), 1)
        expires_in = max(int(data.get("expires_in") or data.get("expiresIn") or 900), 60)
        user_code = str(data.get("user_code") or data.get("userCode") or "").strip()
        self.pending[request_id] = {
            "device_auth_id": data.get("device_auth_id") or data.get("deviceAuthId") or "",
            "user_code": user_code,
            "interval": interval,
            "expires_at": datetime.now(timezone.utc) + timedelta(seconds=expires_in),
        }

        verification_uri = f"{OPENAI_CODEX_ISSUER}/codex/device"
        return {
            "success": True,
            "request_id": request_id,
            "verification_uri": verification_uri,
            "verification_uri_complete": verification_uri,
            "user_code": user_code,
            "interval": interval,
            "expires_in": expires_in,
        }

    async def poll(self, request_id: str, *, repository: Any) -> dict[str, Any]:
        """Poll OpenAI for the device authorization and persist tokens on success."""
        state = self.pending.get(request_id)
        if not state:
            raise DeviceFlowError(404, "Device authorization request not found")

        now = datetime.now(timezone.utc)
        if now >= state["expires_at"]:
            self.pending.pop(request_id, None)
            return _poll_result(success=False, status="expired", message="Device authorization code expired. Start again.")

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                token_probe = await client.post(
                    f"{OPENAI_CODEX_ISSUER}/api/accounts/deviceauth/token",
                    headers={
                        "Content-Type": "application/json",
                        "User-Agent": "ragtime",
                    },
                    json={
                        "device_auth_id": state["device_auth_id"],
                        "user_code": state["user_code"],
                    },
                )

                if token_probe.status_code in {403, 404}:
                    retry_after = int(state.get("interval", 5)) + OAUTH_POLLING_SAFETY_MARGIN_SECONDS
                    return _poll_result(
                        success=True,
                        status="pending",
                        message="Waiting for authorization in browser...",
                        retry_after_seconds=retry_after,
                    )
                if not token_probe.is_success:
                    self.pending.pop(request_id, None)
                    return _poll_result(
                        success=False,
                        status="failed",
                        message=f"OpenAI Codex OAuth polling failed ({token_probe.status_code}).",
                    )

                probe_data = token_probe.json()
                authorization_code = str(probe_data.get("authorization_code") or "").strip()
                code_verifier = str(probe_data.get("code_verifier") or "").strip()
                if not authorization_code or not code_verifier:
                    return _poll_result(success=False, status="failed", message="OpenAI Codex OAuth response was incomplete.")

                token_response = await client.post(
                    f"{OPENAI_CODEX_ISSUER}/oauth/token",
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    data={
                        "grant_type": "authorization_code",
                        "code": authorization_code,
                        "redirect_uri": f"{OPENAI_CODEX_ISSUER}/deviceauth/callback",
                        "client_id": OPENAI_CODEX_CLIENT_ID,
                        "code_verifier": code_verifier,
                    },
                )
                token_response.raise_for_status()
                tokens = token_response.json()
        except httpx.HTTPStatusError as e:
            self.pending.pop(request_id, None)
            return _poll_result(
                success=False,
                status="failed",
                message=f"OpenAI Codex token exchange failed ({e.response.status_code}).",
            )
        except Exception as e:
            return _poll_result(success=False, status="failed", message=f"OpenAI Codex OAuth polling failed: {str(e)}")

        access_token = str(tokens.get("access_token") or "").strip()
        refresh_token = str(tokens.get("refresh_token") or "").strip()
        if not access_token or not refresh_token:
            return _poll_result(success=False, status="failed", message="OpenAI Codex OAuth did not return usable tokens.")

        expires_in = int(tokens.get("expires_in") or 3600)
        try:
            await repository.update_settings(
                {
                    "openai_codex_access_token": access_token,
                    "openai_codex_refresh_token": refresh_token,
                    "openai_codex_token_expires_at": datetime.now(timezone.utc) + timedelta(seconds=max(expires_in, 60)),
                    "openai_codex_account_id": extract_openai_codex_account_id(tokens),
                    "openai_codex_base_url": OPENAI_CODEX_DEFAULT_BASE_URL,
                }
            )
        except Exception:
            logger.exception("Failed to persist OpenAI Codex OAuth tokens")
            self.pending.pop(request_id, None)
            return _poll_result(
                success=False,
                status="failed",
                message="OpenAI Codex OAuth succeeded, but Ragtime could not save the connection. Please try connecting again.",
            )
        invalidate_settings_cache()
        self.pending.pop(request_id, None)
        return _poll_result(success=True, status="connected", message="OpenAI Codex connected successfully.")

    def cancel(self, request_id: str) -> None:
        """Forget a pending request so a later poll cannot save its tokens."""
        self.pending.pop(request_id, None)
