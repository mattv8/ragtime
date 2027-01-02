"""The system-browser handoff is available only to the native shell."""

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from ragtime.tools.ragtime_connection import PairingError

paired_servers_router = APIRouter(prefix="/desktop/paired-servers")
router = paired_servers_router


class PairingStart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resource: str
    redirect: str
    operation_id: str
    server_id: str | None = None


class PairingFinish(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation_id: str
    code: str
    state: str


class PairingCancel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation_id: str


@paired_servers_router.get("")
async def paired_servers(request: Request) -> dict:
    return {"servers": request.app.state.desktop_tools.paired_servers.list_views()}


@paired_servers_router.get("/events")
async def paired_server_events(request: Request) -> StreamingResponse:
    return StreamingResponse(request.app.state.desktop_tools.paired_servers.subscribe_local_events(), media_type="text/event-stream")


@paired_servers_router.post("/begin")
async def begin_pairing(request: Request, body: PairingStart) -> dict:
    try:
        return await request.app.state.desktop_tools.paired_servers.begin(
            body.resource, body.redirect, operation_id=body.operation_id, server_id=body.server_id
        )
    except PairingError as exc:
        raise HTTPException(422, detail=exc.to_detail()) from exc


@paired_servers_router.post("/finish")
async def finish_pairing(request: Request, body: PairingFinish) -> dict:
    try:
        return await request.app.state.desktop_tools.paired_servers.finish(operation_id=body.operation_id, code=body.code, state=body.state)
    except PairingError as exc:
        raise HTTPException(422, detail=exc.to_detail()) from exc


@paired_servers_router.post("/cancel", status_code=204)
async def cancel_pairing(request: Request, body: PairingCancel) -> None:
    request.app.state.desktop_tools.paired_servers.cancel(body.operation_id)


@paired_servers_router.post("/{server_id}/refresh")
async def refresh_paired_server(request: Request, server_id: str) -> dict:
    try:
        return await request.app.state.desktop_tools.paired_servers.refresh_server(server_id)
    except KeyError as exc:
        raise HTTPException(404, detail={"code": "not_found", "message": "Paired server not found."}) from exc
    except PairingError as exc:
        raise HTTPException(422, detail=exc.to_detail()) from exc


@paired_servers_router.delete("/{server_id}")
async def disconnect_paired_server(request: Request, server_id: str) -> dict:
    tools = request.app.state.desktop_tools
    try:
        result = await tools.paired_servers.disconnect(server_id)
        tools.remove_server_choices(server_id)
        return result
    except KeyError as exc:
        raise HTTPException(404, detail={"code": "not_found", "message": "Paired server not found."}) from exc
    except PairingError as exc:
        raise HTTPException(422, detail=exc.to_detail()) from exc
