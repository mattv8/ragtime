"""Authenticated desktop pairing endpoints."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from ragtime.desktop_pairing.auth import PairedPrincipal, authenticate_paired_desktop
from ragtime.desktop_pairing.execution import execute_paired_tool, read_paired_skill
from ragtime.desktop_pairing.models import HostedSkillReadRequest, HostedSkillReadResponse, HostedToolCallRequest, HostedToolCallResponse

router = APIRouter(prefix="/desktop-pairing/v1", tags=["Desktop Pairing"])


@router.get("/catalog")
async def catalog(principal: PairedPrincipal = Depends(authenticate_paired_desktop)):
    from ragtime.desktop_pairing.catalog import build_paired_catalog

    return await build_paired_catalog(principal)


@router.get("/events")
async def events(request: Request, principal: PairedPrincipal = Depends(authenticate_paired_desktop)):
    from ragtime.desktop_pairing.catalog import stream_paired_events

    return StreamingResponse(
        stream_paired_events(request, principal), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/call", response_model=HostedToolCallResponse)
async def call(req: HostedToolCallRequest, principal: PairedPrincipal = Depends(authenticate_paired_desktop)):
    return await execute_paired_tool(principal, req)


@router.post("/skills/read", response_model=HostedSkillReadResponse)
async def skill_read(req: HostedSkillReadRequest, principal: PairedPrincipal = Depends(authenticate_paired_desktop)):
    return await read_paired_skill(principal, req)
