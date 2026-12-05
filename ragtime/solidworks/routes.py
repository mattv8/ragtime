"""Administrative SolidWorks host management endpoints."""

import logging
import unicodedata

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, SecretStr, field_validator

from ragtime.core.request_body import RequestBodyDisconnected, RequestBodyTooLarge, read_bounded_request_body
from ragtime.core.security import require_admin
from ragtime.indexer.models import ToolType
from ragtime.indexer.repository import repository
from ragtime.solidworks.host_artifact import get_host_artifact, verify_host_artifact
from ragtime.solidworks.host_installer import HostArtifactUnavailableError
from ragtime.solidworks.pdm_access import pdm_access_service
from ragtime.solidworks.pdm_link import normalize_vault_folder
from ragtime.solidworks.pdm_rights import PdmToolNotFound, pdm_rights_service
from ragtime.solidworks.pdm_sandbox import create_sandbox
from ragtime.solidworks.service import solidworks_service

router = APIRouter(prefix="/indexes/solidworks", tags=["SolidWorks"], dependencies=[Depends(require_admin)])
logger = logging.getLogger(__name__)


class PdmRightsRequest(BaseModel):
    pdm_tool_id: str
    folders: list[str] = Field(max_length=25)

    @field_validator("folders")
    @classmethod
    def validate_folders(cls, folders: list[str]) -> list[str]:
        return [normalize_vault_folder(folder) for folder in folders]


class PdmFoldersRequest(BaseModel):
    pdm_tool_id: str
    path: str = Field(default="\\", min_length=1, max_length=260)
    offset: int = Field(default=0, ge=0)
    snapshot: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @field_validator("path")
    @classmethod
    def validate_path(cls, path: str) -> str:
        if any(ord(char) < 32 or ord(char) == 127 for char in path):
            raise ValueError("A vault path cannot contain control characters.")
        return path


class PdmSandboxRequest(BaseModel):
    pdm_tool_id: str
    parent: str
    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9 ._-]*$")

    @field_validator("parent")
    @classmethod
    def validate_parent(cls, value: str) -> str:
        value = normalize_vault_folder(value)
        if value == "\\":
            raise ValueError("The vault root cannot be the parent.")
        return value

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if value.endswith((".", " ")):
            raise ValueError("The folder name cannot end in a dot or space.")
        return value


class PdmAccessCheckRequest(BaseModel):
    pdm_tool_id: str


class PdmAccessPreviewRequest(PdmAccessCheckRequest):
    admin_user: str = Field(min_length=1, max_length=128)
    admin_password: SecretStr = Field(max_length=256)

    @field_validator("admin_user")
    @classmethod
    def validate_admin_user(cls, value: str) -> str:
        if any(unicodedata.category(char) == "Cc" for char in value):
            raise ValueError("Administrator name cannot contain control characters.")
        return value

    @field_validator("admin_password")
    @classmethod
    def validate_admin_password(cls, value: SecretStr) -> SecretStr:
        if "\0" in value.get_secret_value():
            raise ValueError("Invalid administrator password.")
        return value


class PdmAccessApplyRequest(PdmAccessPreviewRequest):
    plan_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    write_scope_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class _SensitiveValidationRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def safe_handler(request: Request):
            is_check = request.url.path.endswith("/pdm/access/check")
            try:
                if request.url.path.endswith(("/preview", "/apply")):
                    _, receive = await read_bounded_request_body(request.receive, request.headers.get("content-length"), 16 * 1024)
                    request = Request(request.scope, receive)
                response = await handler(request)
            except RequestBodyDisconnected:
                response = JSONResponse(status_code=400, content={"code": "incomplete_request"})
            except RequestBodyTooLarge:
                response = JSONResponse(status_code=413, content={"code": "request_too_large"})
            except RequestValidationError:
                response = JSONResponse(status_code=422, content={"detail": "Invalid request.", **({"host_key_pinned": False} if is_check else {})})
            except HTTPException as exc:
                response = JSONResponse(
                    status_code=exc.status_code, content={"detail": exc.detail, **({"host_key_pinned": False} if is_check else {})}, headers=exc.headers
                )
            except Exception as exc:
                logger.error("PDM access route failed: phase=handler exception=%s", type(exc).__name__)
                response = JSONResponse(
                    status_code=500, content={"detail": "The request could not be completed.", **({"host_key_pinned": False} if is_check else {})}
                )
            if request.url.path.endswith(("/preview", "/apply")):
                response.headers["Cache-Control"] = "no-store"
            return response

        return safe_handler


access_router = APIRouter(route_class=_SensitiveValidationRoute)


@access_router.post("/tools/{tool_id}/pdm/access/check")
async def pdm_access_check(tool_id: str, body: PdmAccessCheckRequest):
    config = await _tool_config(tool_id)
    try:
        return await pdm_access_service.check(config, body.pdm_tool_id)
    except HTTPException as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "host_key_pinned": bool((config.get("connection_config") or {}).get("host_keys"))},
            headers=exc.headers,
        )
    except Exception as exc:
        logger.error("PDM access check failed: phase=handler exception=%s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "The request could not be completed.", "host_key_pinned": bool((config.get("connection_config") or {}).get("host_keys"))},
        )


@access_router.post("/tools/{tool_id}/pdm/access/preview")
async def pdm_access_preview(tool_id: str, body: PdmAccessPreviewRequest, user=Depends(require_admin)):
    return await pdm_access_service.preview(await _tool_config(tool_id), body.pdm_tool_id, body.admin_user, body.admin_password, principal_id=user.id)


@access_router.post("/tools/{tool_id}/pdm/access/apply")
async def pdm_access_apply(tool_id: str, body: PdmAccessApplyRequest, user=Depends(require_admin)):
    return await pdm_access_service.apply(
        await _tool_config(tool_id), body.pdm_tool_id, body.admin_user, body.admin_password, body.plan_hash, body.write_scope_hash, principal_id=user.id
    )


router.include_router(access_router)


async def _tool_config(tool_id: str) -> dict:
    config = await repository.get_tool_config(tool_id)
    if config is None or config.tool_type != ToolType.SOLIDWORKS:
        raise HTTPException(status_code=404, detail="Tool configuration not found")
    return config.model_dump()


@router.get("/host/artifact")
async def host_artifact():
    artifact = get_host_artifact()
    return {
        "available": artifact is not None,
        "host_version": artifact.host_version if artifact else None,
        "protocol": artifact.protocol if artifact else None,
        "sha256": artifact.sha256 if artifact else None,
        "size_bytes": artifact.size_bytes if artifact else None,
    }


@router.get("/host/download")
async def host_download():
    artifact = get_host_artifact()
    if artifact is None:
        raise HTTPException(status_code=503, detail="SolidWorks agent package unavailable")
    if not verify_host_artifact(artifact):
        raise HTTPException(status_code=503, detail="SolidWorks agent package failed its integrity check")
    return FileResponse(artifact.path, media_type="application/zip", filename=artifact.file_name)


@router.get("/tools/{tool_id}/host")
async def host_status(tool_id: str):
    return await solidworks_service.host_status(await _tool_config(tool_id))


@router.post("/tools/{tool_id}/host/install")
async def install_host(tool_id: str):
    config = await _tool_config(tool_id)
    try:
        return await solidworks_service.install_host(config)
    except HostArtifactUnavailableError as exc:
        raise HTTPException(status_code=503, detail="SolidWorks agent package unavailable") from exc


@router.post("/tools/{tool_id}/host/uninstall")
async def uninstall_host(tool_id: str):
    return await solidworks_service.uninstall_host(await _tool_config(tool_id))


@router.post("/tools/{tool_id}/pdm/rights")
async def pdm_rights(tool_id: str, body: PdmRightsRequest):
    config = await _tool_config(tool_id)
    try:
        return await pdm_rights_service.rights(config, body.pdm_tool_id, body.folders)
    except PdmToolNotFound as exc:
        raise HTTPException(status_code=404, detail="PDM tool not found") from exc


@router.post("/tools/{tool_id}/pdm/folders")
async def pdm_folders(tool_id: str, body: PdmFoldersRequest):
    config = await _tool_config(tool_id)
    try:
        return await pdm_rights_service.folders(config, body.pdm_tool_id, body.path, body.offset, body.snapshot)
    except PdmToolNotFound as exc:
        raise HTTPException(status_code=404, detail="PDM tool not found") from exc


@router.post("/tools/{tool_id}/pdm/sandbox")
async def pdm_sandbox(tool_id: str, body: PdmSandboxRequest):
    try:
        normalize_vault_folder(body.parent + "\\" + body.name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return await create_sandbox(tool_id, body.pdm_tool_id, body.parent, body.name)
