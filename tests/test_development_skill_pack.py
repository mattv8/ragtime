import io
import zipfile
from unittest import mock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from ragtime.config.settings import settings
from ragtime.content_protection.models import ContentProtectionError
from ragtime.userspace.development_access import DevelopmentPrincipal, resolve_development_principal
from ragtime.userspace.development_bootstrap import build_user_skill_pack, skills_revision
from ragtime.userspace.development_skill_pack_routes import router

app = FastAPI()
app.include_router(router)


@pytest.fixture
def client():
    app.dependency_overrides[resolve_development_principal] = lambda: DevelopmentPrincipal(user_id="user-1", is_admin=False, auth_source="user")
    with mock.patch("ragtime.content_protection.external.service.authorize_content", new_callable=mock.AsyncMock):
        yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.mark.parametrize("suffix", ["", "/manifest"])
def test_skill_pack_requires_https_when_enabled(client, monkeypatch, suffix):
    monkeypatch.setattr(settings, "enable_https", True)
    path = "/indexes/userspace/development/skill-pack" + suffix
    response = client.get(path, params={"client": "codex"})
    assert response.status_code == 403
    assert response.json()["detail"] == {"code": "https_required"}
    assert client.get(path, params={"client": "codex"}, headers={"x-forwarded-proto": "https"}).status_code == 200


@pytest.mark.parametrize("profile", ["opencode", "claude-code", "codex"])
def test_manifest_and_deterministic_download(client, profile):
    manifest = client.get("/indexes/userspace/development/skill-pack/manifest", params={"client": profile})
    assert manifest.status_code == 200
    data = manifest.json()
    response = client.get("/indexes/userspace/development/skill-pack", params={"client": profile, "revision": data["skills_revision"]})
    again = client.get("/indexes/userspace/development/skill-pack", params={"client": profile})
    assert response.status_code == 200
    assert response.content == again.content
    assert len(response.content) == data["bytes"]
    assert response.headers["x-ragtime-guidance-revision"] == data["skills_revision"]
    assert data["skills_revision"] == skills_revision()
    assert response.headers["etag"]
    assert response.headers["etag"] == f'"{data["skills_revision"]}"'
    assert response.headers["cache-control"] == "private, no-store"
    assert data["filename"] in response.headers["content-disposition"]
    assert data["filename"] == f"ragtime-skills-{profile}-{data['skills_revision'][:8]}.zip"
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        names = archive.namelist()
        assert names == sorted(names)
        assert len([name for name in names if name.endswith("/SKILL.md")]) == data["skill_count"]
        assert "INSTALL.md" in names
        assert names and all((name == "INSTALL.md" or name.startswith("ragtime-")) and ".." not in name.split("/") for name in names)
        assert all(not name.endswith((".json", ".env")) for name in names)
        assert {name: archive.read(name).decode("utf-8") for name in names if name != "INSTALL.md"} == build_user_skill_pack()
        install = archive.read("INSTALL.md").decode("utf-8")
        assert data["install_dir"] in install
        assert data["windows_install_dir"] in install
        assert data["reload"] in install
        assert data["skills_revision"] in install
        assert "ragtime-workspace/scripts/ragtime_mirror.py" in names
        assert data["skills_revision"] in archive.read("ragtime-workspace/references/000.md").decode("utf-8")


def test_stale_revision_and_unknown_client_rejected(client):
    stale = client.get("/indexes/userspace/development/skill-pack", params={"client": "codex", "revision": "old"})
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "stale_revision"
    assert client.get("/indexes/userspace/development/skill-pack/manifest", params={"client": "../bad"}).status_code in (400, 422)


def test_workspace_credential_rejected(client):
    app.dependency_overrides[resolve_development_principal] = lambda: DevelopmentPrincipal(
        user_id="user-1", is_admin=False, auth_source="workspace_credential", credential_id="id", workspace_id="workspace"
    )
    assert client.get("/indexes/userspace/development/skill-pack", params={"client": "codex"}).status_code == 403
    assert client.get("/indexes/userspace/development/skill-pack/manifest", params={"client": "codex"}).status_code == 403


def test_missing_session_is_rejected():
    with mock.patch("ragtime.userspace.development_access.get_current_user", side_effect=HTTPException(status_code=401)):
        response = TestClient(app).get("/indexes/userspace/development/skill-pack", params={"client": "codex"})
    assert response.status_code == 401


def test_invalid_session_is_rejected():
    with mock.patch("ragtime.userspace.development_access.get_current_user", side_effect=HTTPException(status_code=401)):
        response = TestClient(app).get(
            "/indexes/userspace/development/skill-pack/manifest",
            params={"client": "codex"},
            headers={"Authorization": "Bearer invalid"},
        )
    assert response.status_code == 401


@pytest.mark.parametrize("blocked_direction", ["inbound", "outbound"])
def test_content_policy_refuses_metadata_or_actual_file(client, blocked_direction):
    async def authorize(candidate, *, direction, **kwargs):
        if direction == blocked_direction and (direction == "inbound" or isinstance(candidate, dict) and "ragtime-workspace/SKILL.md" in candidate):
            raise ContentProtectionError("content_denied", "request-1")

    with mock.patch("ragtime.userspace.development_skill_pack_routes.authorize_external_content", side_effect=authorize):
        response = client.get("/indexes/userspace/development/skill-pack", params={"client": "codex"})
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "content_denied"
