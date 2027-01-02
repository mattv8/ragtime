import json
import sys
import types
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest import mock

from ragtime.userspace import routes
from ragtime.userspace.models import CloudOAuthCallbackRequest, UserCloudOAuthAccount
from ragtime.userspace.service import UserSpaceService

if "ragtime.rag.prompts" not in sys.modules:
    fake_rag_package = types.ModuleType("ragtime.rag")
    fake_prompts_module = types.ModuleType("ragtime.rag.prompts")
    setattr(fake_prompts_module, "build_workspace_scm_setup_prompt", lambda *args, **kwargs: "")
    setattr(fake_rag_package, "prompts", fake_prompts_module)
    sys.modules.setdefault("ragtime.rag", fake_rag_package)
    sys.modules["ragtime.rag.prompts"] = fake_prompts_module


class _CloudOAuthService(UserSpaceService):
    def __init__(self) -> None:
        super().__init__()
        self.callback_request: CloudOAuthCallbackRequest | None = None

    async def complete_user_cloud_oauth(
        self,
        user_id: str,
        request: CloudOAuthCallbackRequest,
    ) -> UserCloudOAuthAccount:
        self.callback_request = request
        now = datetime(2026, 5, 7, tzinfo=timezone.utc)
        return UserCloudOAuthAccount(
            id="account-1",
            provider=request.provider,
            account_email="user@example.com",
            created_at=now,
            updated_at=now,
        )


class UserSpaceCloudOAuthTests(unittest.IsolatedAsyncioTestCase):
    async def test_browser_callback_pages(self) -> None:
        user = SimpleNamespace(id="user-1")
        account = SimpleNamespace(id="account-1", provider="google_drive", account_email="user@example.com", account_name=None)
        with (
            mock.patch.object(routes.userspace_service, "complete_user_cloud_oauth_browser_callback", mock.AsyncMock(return_value=account)),
            mock.patch.object(routes.secrets, "token_urlsafe", return_value="nonce"),
        ):
            success = await routes.complete_user_cloud_oauth_browser_callback(code="code", state="state", error=None, error_description=None, user=user)
            failure = await routes.complete_user_cloud_oauth_browser_callback(
                code=None, state=None, error="bad", error_description="</script><script>alert(1)</script>", user=user
            )
        body = bytes(success.body).decode()
        self.assertIn('data-tone="success"', body)
        self.assertIn("user@example.com", body)
        self.assertIn("postMessage(", body)
        self.assertIn("window.close()", body)
        self.assertIn("script-src 'nonce-nonce'", success.headers["content-security-policy"])
        payload, separator, _ = body.split("postMessage(", 1)[1].partition(",window.location.origin);")
        self.assertTrue(separator)
        self.assertEqual(
            json.loads(payload),
            {
                "type": "ragtime-cloud-oauth-complete",
                "message": "Connected user@example.com. You can close this window.",
                "account_id": "account-1",
                "provider": "google_drive",
            },
        )
        body = bytes(failure.body).decode()
        self.assertIn('data-tone="error"', body)
        self.assertIn("&lt;/script&gt;&lt;script&gt;", body)
        self.assertNotIn("</script><script>", body)
        self.assertIn("\\u003c/script\\u003e\\u003cscript\\u003e", body)
        self.assertNotIn("window.close()", body)
        payload, separator, _ = body.split("postMessage(", 1)[1].partition(",window.location.origin);")
        self.assertTrue(separator)
        self.assertEqual(
            json.loads(payload),
            {"type": "ragtime-cloud-oauth-error", "message": "OAuth provider returned bad: </script><script>alert(1)</script>"},
        )

    async def test_browser_callback_uses_redirect_uri_from_state(self) -> None:
        service = _CloudOAuthService()
        service._cloud_oauth_states["state-1"] = {
            "user_id": "user-1",
            "provider": "google_drive",
            "redirect_uri": "http://localhost:8001/indexes/userspace/cloud-oauth/callback",
            "workspace_id": None,
            "expires_at": datetime.now(timezone.utc) + timedelta(minutes=10),
        }

        await service.complete_user_cloud_oauth_browser_callback(
            "user-1",
            code="code-1",
            state="state-1",
        )

        self.assertIsNotNone(service.callback_request)
        assert service.callback_request is not None
        self.assertIsNone(service.callback_request.redirect_uri)


if __name__ == "__main__":
    unittest.main()
