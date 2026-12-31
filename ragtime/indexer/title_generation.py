"""Generate and apply chat titles using the LLM."""

import asyncio
import json
import re
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from ragtime import desktop_models
from ragtime.content_protection.hosted import (
    authorize_auxiliary,
)
from ragtime.content_protection.hosted import (
    bind_context as bind_content_protection_context,
)
from ragtime.content_protection.hosted import (
    hosted_context as content_protection_context,
)
from ragtime.core.event_bus import task_event_bus
from ragtime.core.generation_policy import GenerationSurface, generation_context, require_generation
from ragtime.core.logging import get_logger
from ragtime.core.ollama import KEEP_ALIVE, NUM_GPU
from ragtime.core.profiles import desktop_launch
from ragtime.indexer.repository import repository
from ragtime.rag import rag

logger = get_logger(__name__)

# Short, LLM-friendly instruction for concise titles
_TITLE_PROMPT = (
    "You create short, specific chat titles (maximum 6 words) that summarize the user's question. "
    'Avoid quotes or trailing punctuation. Respond with JSON: {"title": "..."}.'
)


class TitleResponse(BaseModel):
    title: str


def _extract_text(message: str) -> str:
    """Extract plain text from a message payload that may contain multimodal parts."""
    try:
        data = json.loads(message)
    except Exception:
        return message

    if isinstance(data, list):
        parts: list[str] = []
        for item in data:
            if isinstance(item, dict) and item.get("type") == "text":
                text = str(item.get("text", "")).strip()
                if text:
                    parts.append(text)
        if parts:
            return " ".join(parts)

    return message


def _clean_title(raw: str) -> str:
    title = raw.strip().strip('"').strip("'")
    title = title.replace("\n", " ")
    title = re.sub(r"\s+", " ", title).strip()
    if title.endswith("."):
        title = title[:-1].rstrip()
    if len(title) > 80:
        title = title[:80].rstrip()
    return title


def _strip_code_fences(text: str) -> str:
    """Strip markdown code fences (```json ... ```) from LLM output."""
    stripped = text.strip()
    # Match ```json ... ``` or ``` ... ```
    m = re.match(r"^```(?:json)?\s*\n?(.*?)```\s*$", stripped, re.DOTALL)
    if m:
        return m.group(1).strip()
    return stripped


def _extract_json_title(content: str) -> Optional[str]:
    """Try to extract a title from JSON in LLM output, handling code fences."""
    # Strip markdown code fences first
    cleaned = _strip_code_fences(content)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and "title" in parsed:
            return str(parsed["title"])
    except Exception:
        pass
    # Last resort: try to find a JSON object embedded in the text
    m = re.search(r'\{[^{}]*"title"\s*:\s*"([^"]+)"[^{}]*\}', content)
    if m:
        return m.group(1)
    return None


def _is_ollama_llm(llm: object) -> bool:
    """Check if the LLM instance is a ChatOllama model."""
    try:
        from langchain_ollama import ChatOllama

        return isinstance(llm, ChatOllama)
    except ImportError:
        return False


async def _generate_title(
    question_text: str, *, user_id: str | None = None, surface: GenerationSurface = "chat", conversation_model: str | None = None
) -> Optional[str]:
    if not question_text.strip():
        return None

    await require_generation(user_id, surface="userspace" if surface == "userspace" else "chat")
    desktop = desktop_launch() is not None
    view = await desktop_models.snapshot(rag) if desktop else rag
    if desktop and conversation_model:
        settings = view._app_settings or {}
        if conversation_model not in (settings.get("default_chat_model"), settings.get("llm_model")):
            return None
    llm = getattr(view, "llm", None)
    if not llm or not getattr(view, "is_ready", False):
        logger.debug("LLM not ready for title generation")
        return None

    messages = [
        SystemMessage(content=_TITLE_PROMPT),
        HumanMessage(content=question_text.strip()),
    ]

    # Ollama needs special handling: use format="json" directly with reasoning
    # disabled so thinking tokens don't leak into the output, and the model
    # is constrained to produce valid JSON without needing tool-calling support.
    if _is_ollama_llm(llm):
        try:
            from langchain_ollama import ChatOllama

            ollama_type = desktop_models.DesktopOllama if desktop else ChatOllama
            title_llm = ollama_type(
                model=llm.model,  # type: ignore[attr-defined]
                base_url=llm.base_url,  # type: ignore[attr-defined]
                temperature=0,
                format="json",
                num_gpu=getattr(llm, "num_gpu", NUM_GPU),  # type: ignore[attr-defined]
                keep_alive=getattr(llm, "keep_alive", KEEP_ALIVE),  # type: ignore[attr-defined]
                reasoning=False,
            )
            response = await title_llm.ainvoke(messages)
            content = response.content
            if isinstance(content, list):
                content = "".join(block.get("text", "") if isinstance(block, dict) else str(block) for block in content)
            parsed_title = _extract_json_title(str(content))
            if parsed_title:
                title = _clean_title(parsed_title)
                return title or None
            # JSON parse failed; use raw content as last resort
            title = _clean_title(str(content))
            return title or None
        except Exception as exc:
            if desktop:
                desktop_models.log_failure(exc, desktop_models.failure_code(exc))
            else:
                logger.warning("Ollama title generation failed: %s", exc)
            return None

    # Prefer native structured output for OpenAI/Anthropic
    if hasattr(llm, "with_structured_output"):
        try:
            structured_llm = llm.with_structured_output(TitleResponse)
            result = await structured_llm.ainvoke(messages)
            title = _clean_title(result.title)
            return title or None
        except Exception as exc:
            if desktop:
                desktop_models.log_failure(exc, desktop_models.safe_failure(exc)[0])
                if desktop_models.chat_failure(exc):
                    return None
            else:
                logger.warning("Structured title generation failed, falling back: %s", exc)

    try:
        response = await llm.ainvoke(messages)
    except Exception as exc:
        if desktop:
            desktop_models.log_failure(exc, desktop_models.safe_failure(exc)[0])
        else:
            logger.warning("Failed to generate chat title: %s", exc)
        return None

    content = response.content
    if isinstance(content, list):
        content = "".join(block.get("text", "") if isinstance(block, dict) else str(block) for block in content)

    # Attempt to parse JSON output (handling code fences)
    parsed_title = _extract_json_title(str(content))
    raw_title = parsed_title or str(content)
    title = _clean_title(raw_title)
    return title or None


async def update_conversation_title_from_question(
    conversation_id: str, user_message: str, *, user_id: str | None = None, protection_surface: str = "chat"
) -> None:
    """Update the conversation title if it is still the default."""
    conv = await repository.get_conversation(conversation_id)
    if not conv or conv.title != "Untitled Chat":
        return

    question_text = _extract_text(user_message).strip()
    if not question_text:
        return

    try:
        context = content_protection_context(user_id=user_id or conv.user_id, owner_user_id=conv.user_id, surface=protection_surface)
        surface: GenerationSurface = "userspace" if getattr(conv, "workspace_id", None) else "chat"
        with generation_context(surface, user_id or conv.user_id, conv.user_id), bind_content_protection_context(context):
            title = await _generate_title(
                question_text,
                user_id=user_id or conv.user_id,
                surface=surface,
                **({"conversation_model": conv.model} if desktop_launch() is not None else {}),
            )
            if title:
                await authorize_auxiliary(title, context=context, operation="title_generation")
    except Exception as exc:
        # Disabled hosted execution must not turn into a deterministic title.
        detail = getattr(exc, "detail", None)
        if isinstance(detail, dict) and detail.get("code") in {"chat_generation_disabled", "userspace_generation_disabled"}:
            return
        raise
    if not title:
        # Fallback to truncated question if LLM is unavailable
        title = question_text[:50] + ("..." if len(question_text) > 50 else "")
        await authorize_auxiliary(title, context=context, operation="title_generation")

    try:
        await repository.update_conversation_title(conversation_id, title)
        await task_event_bus.publish(f"conversation:{conversation_id}", {"type": "title_update", "title": title})
    except Exception as exc:
        if desktop_launch() is not None:
            desktop_models.log_failure(exc, "provider_error")
        else:
            logger.warning("Could not update conversation title: %s", exc)


# Strong references for fire-and-forget tasks so they are not garbage-collected.
_background_tasks: set[asyncio.Task] = set()


def schedule_title_generation(conversation_id: str, user_message: str, *, user_id: str | None = None, protection_surface: str = "chat") -> None:
    """Fire-and-forget task to generate a chat title."""

    async def _runner() -> None:
        try:
            await update_conversation_title_from_question(conversation_id, user_message, user_id=user_id, protection_surface=protection_surface)
        except Exception as exc:  # pragma: no cover - best effort
            if desktop_launch() is not None:
                desktop_models.log_failure(exc, desktop_models.safe_failure(exc)[0])
            else:
                logger.warning("Title generation task failed for %s: %s", conversation_id, exc)

    task = asyncio.create_task(_runner())
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
