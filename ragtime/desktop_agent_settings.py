"""Private desktop agent behavior settings."""

import asyncio

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from ragtime import desktop_models
from ragtime.core.app_settings import invalidate_settings_cache
from ragtime.indexer.repository import repository
from ragtime.rag.components import rag

router = APIRouter(prefix="/desktop/agent-settings")


class AgentSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_iterations: int = Field(strict=True, ge=1, le=100)
    max_tool_output_chars: int = Field(strict=True, ge=0, le=50000)
    scratchpad_window_size: int = Field(strict=True, ge=0, le=30)
    tool_skills_enabled: bool = Field(strict=True)


def _clamp_int(value: object, low: int, high: int, default: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        return default
    return min(high, max(low, value))


@router.get("")
async def get_agent_settings() -> AgentSettings:
    async with desktop_models.selection_lock:
        saved = await repository.get_settings()
        return AgentSettings(
            max_iterations=_clamp_int(saved.max_iterations, 1, 100, 30),
            max_tool_output_chars=_clamp_int(saved.max_tool_output_chars, 0, 50000, 5000),
            scratchpad_window_size=_clamp_int(saved.scratchpad_window_size, 0, 30, 6),
            tool_skills_enabled=bool(saved.tool_skills_enabled),
        )


async def _save(settings: AgentSettings, request: Request) -> AgentSettings:
    async with desktop_models.selection_lock:
        if getattr(request.app.state, "quiescing", False) or getattr(request.app.state, "provider_stopping", False):
            raise HTTPException(503, "Desktop is stopping")
        updates = settings.model_dump()
        published = {**(rag._app_settings or {}), **updates}
        await repository.update_settings(updates)
        rag._app_settings = published
        rag.agent_executor = rag.agent_executor_ui = None
        rag._request_prompt_cache.clear()
        invalidate_settings_cache()
        return settings


@router.put("")
async def put_agent_settings(settings: AgentSettings, request: Request) -> AgentSettings:
    task = asyncio.create_task(_save(settings, request))
    interrupted = False
    try:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                interrupted = True
        return task.result()
    finally:
        if interrupted:
            raise asyncio.CancelledError
