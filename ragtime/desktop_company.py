"""The system-browser handoff is available only to the native shell."""

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict

router = APIRouter(prefix="/desktop/company")


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resource: str
    redirect: str


class Complete(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str
    state: str


@router.get("")
async def status(request: Request) -> dict:
    company = request.app.state.desktop_tools.company
    return {"resource": company.resource, "tools": list(company.choices().values())}


@router.post("/begin")
async def begin(request: Request, start: Start) -> dict:
    try:
        authorization = await request.app.state.desktop_tools.company.begin(start.resource, start.redirect)
        return {"authorization": authorization}
    except Exception:
        raise HTTPException(422, "This route does not support company sign-in.") from None


@router.post("/finish")
async def finish(request: Request, complete: Complete) -> dict:
    try:
        tools = request.app.state.desktop_tools
        tools.clear()
        await tools.company.finish(complete.code, complete.state)
        return await status(request)
    except Exception:
        raise HTTPException(422, "The company sign-in could not be verified.") from None


@router.post("/refresh")
async def refresh(request: Request) -> dict:
    try:
        await request.app.state.desktop_tools.company.catalog()
        return await status(request)
    except Exception:
        raise HTTPException(503, "Company tools are unavailable.") from None


@router.delete("")
async def disconnect(request: Request) -> None:
    tools = request.app.state.desktop_tools
    tools.clear()
    try:
        await tools.company.disconnect()
    except Exception:
        raise HTTPException(502, "Local grant removed. Revoke the remote grant in your account.") from None
