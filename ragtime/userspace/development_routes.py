"""HTTP adapter for the external development operation registry."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from ragtime.content_protection.external import authorize_external_content, public_error_detail
from ragtime.userspace.development_access import DevelopmentPrincipal, resolve_development_principal
from ragtime.userspace.development_bootstrap import build_bootstrap_manifest, get_bootstrap_artifact
from ragtime.userspace.development_service import development_service

router = APIRouter(prefix="/indexes/userspace/development/workspaces/{workspace_id}", tags=["User Space Development"])
_MCP_ONLY_OPERATIONS = frozenset({"files_export", "transfer_stage_create"})


def _http_operations(operations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for item in operations:
        if item["name"] in _MCP_ONLY_OPERATIONS:
            continue
        if item["name"] == "files_apply":
            item = deepcopy(item)
            item["description"] = "Apply a strict inline batch of file writes, patches, deletes and moves."
            schema = item["input_schema"]
            schema["properties"].pop("staged_id", None)
            schema.pop("oneOf", None)
            schema["required"] = ["changes"]
        result.append(item)
    return result


class DevelopmentOperationRequest(BaseModel):
    arguments: dict[str, Any] = Field(default_factory=dict)


@router.get("/context")
async def get_context(workspace_id: str, principal: DevelopmentPrincipal = Depends(resolve_development_principal)) -> dict[str, Any]:
    return await development_service.execute(principal, workspace_id, "context", {})


@router.get("/operations")
async def get_operations(workspace_id: str, principal: DevelopmentPrincipal = Depends(resolve_development_principal)) -> dict[str, Any]:
    operations = await development_service.list_authorized_operations(principal, workspace_id)
    return {"operations": _http_operations(operations)}


@router.get("/bootstrap")
async def get_bootstrap(workspace_id: str, request: Request, principal: DevelopmentPrincipal = Depends(resolve_development_principal)) -> dict[str, Any]:
    """Discover generated setup assets after fresh workspace authorization."""
    try:
        await authorize_external_content(
            {"workspace_id": workspace_id, "operation": "bootstrap"},
            direction="inbound",
            principal=principal,
            surface="development",
            resource_id=workspace_id,
            operation="bootstrap",
        )
        await development_service._workspace(principal, workspace_id, "read")
        result = build_bootstrap_manifest(origin=str(request.base_url).rstrip("/"), workspace_id=workspace_id, scopes=principal.scopes)
        await authorize_external_content(
            result,
            direction="outbound",
            principal=principal,
            surface="development",
            resource_id=workspace_id,
            operation="bootstrap",
        )
        return result
    except Exception as exc:
        if hasattr(exc, "public_detail"):
            raise HTTPException(status_code=403, detail=public_error_detail(exc)) from exc
        raise


@router.get("/bootstrap/files/{artifact_id:path}")
async def get_bootstrap_file(
    workspace_id: str, artifact_id: str, request: Request, revision: str | None = None, principal: DevelopmentPrincipal = Depends(resolve_development_principal)
) -> Response:
    """Download one generated artifact; all calls reauthorize the credential."""
    try:
        await authorize_external_content(
            {"workspace_id": workspace_id, "artifact_id": artifact_id, "revision": revision},
            direction="inbound",
            principal=principal,
            surface="development",
            resource_id=workspace_id,
            operation="bootstrap_file",
        )
        await development_service._workspace(principal, workspace_id, "read")
        artifact = get_bootstrap_artifact(artifact_id=artifact_id, revision=revision, origin=str(request.base_url).rstrip("/"), workspace_id=workspace_id)
        await authorize_external_content(
            artifact["content"],
            direction="outbound",
            principal=principal,
            surface="development",
            resource_id=workspace_id,
            operation="bootstrap_file",
        )
    except Exception as exc:
        if hasattr(exc, "public_detail"):
            raise HTTPException(status_code=403, detail=public_error_detail(exc)) from exc
        raise
    return Response(
        content=artifact["content"].encode("utf-8"),
        media_type=artifact["content_type"],
        headers={"ETag": artifact["sha256"], "X-Ragtime-Guidance-Revision": artifact["guidance_revision"]},
    )


@router.post("/operations/{operation}")
async def execute_operation(
    workspace_id: str, operation: str, body: DevelopmentOperationRequest, principal: DevelopmentPrincipal = Depends(resolve_development_principal)
) -> Any:
    if operation in _MCP_ONLY_OPERATIONS or (operation == "files_apply" and "staged_id" in body.arguments):
        raise HTTPException(status_code=403, detail={"code": "operation_not_allowed"})
    target = body.arguments.get("operation")
    if operation == "operation_describe" and isinstance(target, str) and target in _MCP_ONLY_OPERATIONS:
        raise HTTPException(status_code=403, detail={"code": "operation_not_allowed"})
    result = await development_service.execute(principal, workspace_id, operation, body.arguments)
    if operation == "operation_describe":
        return _http_operations([result])[0]
    return result
