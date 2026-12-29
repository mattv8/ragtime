"""Local engineering controls. No model or renderer may supply a destination path."""

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from ragtime.desktop_tools import DesktopTools

router = APIRouter(prefix="/desktop/engineering")


class DocumentSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(max_length=32_767)


class VaultSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vault: str = Field(min_length=1, max_length=255)
    identity: str = Field(min_length=1, max_length=512)


class EngineeringOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: str = Field(max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)


def _tools(request: Request) -> DesktopTools:
    return request.app.state.desktop_tools


@router.get("/selection")
async def selection_status(request: Request) -> dict:
    tools = _tools(request)
    vault = None
    if tools.vault and tools.vault_user:
        vault = {"vault": tools.vault[0], "user": tools.vault_user, "identity": tools.vault[1]}
    return {"document": tools.document, "vault": vault}


@router.post("/document")
async def select_document(request: Request, selection: DocumentSelection) -> dict:
    tools = _tools(request)
    tools.clear()
    tools.document = None
    result = await tools.engineering.select_document(Path(selection.path))
    if result["ok"]:
        tools.document = result["result"]["file_name"]
    return result


@router.delete("/document", status_code=204)
async def revoke_document(request: Request) -> Response:
    _tools(request).revoke_document()
    return Response(status_code=204)


@router.post("/vault")
async def select_vault(request: Request, selection: VaultSelection) -> dict:
    tools = _tools(request)
    tools.clear()
    tools.vault = None
    tools.vault_user = None
    result = await tools.engineering.select_vault(selection.vault, selection.identity)
    if result["ok"]:
        tools.vault = (selection.vault, selection.identity)
        tools.vault_user = result["result"]["user"]
    return result


@router.delete("/vault", status_code=204)
async def revoke_vault(request: Request) -> Response:
    _tools(request).revoke_vault()
    return Response(status_code=204)


@router.post("/execute")
async def execute(request: Request, operation: EngineeringOperation) -> dict:
    return await _tools(request).engineering_read(operation.operation, operation.arguments)


@router.get("/artifact/{artifact_id}")
async def artifact(request: Request, artifact_id: str) -> Response:
    try:
        name, data = await _tools(request).engineering.read_artifact(artifact_id)
    except FileNotFoundError:
        _tools(request).revoke_document()
        raise HTTPException(404, "This artifact is unavailable.") from None
    return Response(data, media_type="application/octet-stream", headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.get("/preview/{artifact_id}")
async def preview(request: Request, artifact_id: str) -> Response:
    content = await artifact(request, artifact_id)
    if not bytes(content.body).startswith(b"\x89PNG\r\n\x1a\n"):
        raise HTTPException(415, "This artifact is not a PNG preview.")
    return Response(content.body, media_type="image/png")
