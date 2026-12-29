"""
Background task service for async chat message processing.

Handles running chat tasks in the background so they persist across
client disconnections, page switches, and server restarts.

Also handles scheduled filesystem re-indexing tasks.
"""

import asyncio
import contextlib
import contextvars
import copy
import json
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Awaitable, Dict, List, Optional, Union, cast

import httpx
import openai
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

try:
    # LangChain propagates the active `astream_events` callback collector through
    # this contextvar. Background tasks reset it so a subagent task (started from
    # inside the parent's `astream_events` tool call) does not inherit the
    # parent's stream and leak the child's tokens/tool calls into it.
    from langchain_core.runnables.config import var_child_runnable_config as _LC_CHILD_RUNNABLE_CONFIG_VAR
except Exception:  # pragma: no cover - defensive import guard
    _LC_CHILD_RUNNABLE_CONFIG_VAR: contextvars.ContextVar[Any] | None = None  # type: ignore[no-redef]

from ragtime.content_protection.hosted import (
    authorize_auxiliary,
    authorize_history,
    authorize_inbound,
)
from ragtime.content_protection.hosted import (
    bind_context as bind_content_protection_context,
)
from ragtime.content_protection.hosted import (
    hosted_context as content_protection_context,
)
from ragtime.content_protection.models import ContentProtectionError
from ragtime.core.app_settings import SettingsCache
from ragtime.core.datetimes import coerce_utc_datetime, utc_now
from ragtime.core.event_bus import task_event_bus
from ragtime.core.generation_policy import GenerationSurface, generation_context, require_generation
from ragtime.core.logging import get_logger
from ragtime.core.model_providers import normalize_provider_name
from ragtime.core.profiles import desktop_launch
from ragtime.core.scheduling import is_anchored_schedule_due
from ragtime.core.sql_utils import strip_table_metadata
from ragtime.core.usage_accounting import (
    _estimate_output_tokens,
    bind_usage_attempt_task,
    finalize_stale_attempts_for_tasks,
    finalize_usage_attempt,
)
from ragtime.indexer.chat_attachments import cleanup_expired_chat_attachments
from ragtime.indexer.chat_events import append_reasoning_event, finalize_reasoning_block
from ragtime.indexer.denial_notices import is_denial_notice, persist_chat_denial
from ragtime.indexer.models import (
    ChatMessage,
    ChatTaskStatus,
    ConversationBranchKind,
    FilesystemConnectionConfig,
    SchemaIndexConfig,
)
from ragtime.indexer.repository import repository
from ragtime.indexer.schema_service import SCHEMA_INDEXER_CAPABLE_TYPES, schema_indexer
from ragtime.indexer.task_policy import activity_summary, policy_requires_action, required_action_termination
from ragtime.indexer.utils import safe_tool_name
from ragtime.rag import rag
from ragtime.solidworks.artifacts import cleanup_expired_artifacts

if TYPE_CHECKING or desktop_launch() is None:
    from ragtime.indexer.filesystem_service import filesystem_indexer
    from ragtime.indexer.service import indexer

logger = get_logger(__name__)

_successful_chat_completion_handler: Callable[[str], Awaitable[None]] | None = None
_detached_completion_handlers: set[asyncio.Task[None]] = set()


def register_successful_chat_completion_handler(handler: Callable[[str], Awaitable[None]]) -> None:
    """Register the route-layer queue dispatcher without importing routes here."""
    global _successful_chat_completion_handler
    _successful_chat_completion_handler = handler


async def _run_successful_completion_handler(handler: Callable[[str], Awaitable[None]], conversation_id: str) -> None:
    await handler(conversation_id)


def _schedule_successful_completion_handler(
    conversation_id: str,
    service: "BackgroundTaskService | None" = None,
) -> None:
    handler = _successful_chat_completion_handler
    if handler is None:
        return
    if service is not None and service._shutdown:
        return
    task: asyncio.Task[None] = contextvars.Context().run(lambda: asyncio.create_task(_run_successful_completion_handler(handler, conversation_id)))
    handlers = service._detached_completion_handlers if service is not None else _detached_completion_handlers
    handlers.add(task)

    def report_error(completed: asyncio.Task[None]) -> None:
        handlers.discard(completed)
        if completed.cancelled():
            return
        try:
            completed.result()
        except Exception:
            logger.exception("Queued-message dispatch failed after successful task completion")

    task.add_done_callback(report_error)


DEV_SERVER_INTERRUPT_MESSAGE = "Chat run interrupted by dev server reload or shutdown before it finished."


def _explicit_provider_from_model(model: object) -> str | None:
    """Return only an explicit persisted provider prefix, never a model-family guess."""
    value = str(model or "").strip().lower()
    prefix, separator, _ = value.partition("::")
    if not separator:
        return None
    return "openrouter" if prefix == "or" else (normalize_provider_name(prefix) or None)


def _generic_exception_error(exc: BaseException, provider: str | None) -> tuple[str, str] | None:
    """Keep terminal generic-provider exception text safe without changing classifiers."""
    if desktop_launch() is not None:
        from ragtime.desktop_models import chat_failure  # inline-import: keep

        return chat_failure(exc)
    if provider != "openai_compatible":
        return None
    code = str(getattr(exc, "code", "") or "")
    status_code = getattr(getattr(exc, "response", None), "status_code", None)
    recognized = {"authentication", "rate_limited", "timeout", "unavailable", "model_not_found", "invalid_base_url", "invalid_catalog", "invalid_model_limits"}
    if code not in recognized:
        if status_code in {401, 403}:
            code = "authentication"
        elif status_code == 429:
            code = "rate_limited"
        elif status_code == 408:
            code = "timeout"
        elif isinstance(exc, (openai.APITimeoutError, asyncio.TimeoutError, TimeoutError, httpx.TimeoutException)):
            code = "timeout"
        elif isinstance(exc, (openai.APIError, httpx.HTTPError)):
            code = "unavailable"
        else:
            return None
    messages = {
        "authentication": "The configured OpenAI-compatible provider rejected its credentials.",
        "rate_limited": "The configured OpenAI-compatible provider is rate limited. Please retry shortly.",
        "timeout": "The configured OpenAI-compatible provider timed out. Please retry shortly.",
        "model_not_found": "The configured OpenAI-compatible provider did not list this model.",
        "invalid_base_url": "The configured OpenAI-compatible provider URL is invalid.",
        "invalid_catalog": "The configured OpenAI-compatible provider returned an invalid model catalog.",
        "invalid_model_limits": "The configured OpenAI-compatible provider model limits are invalid.",
        "unavailable": "The configured OpenAI-compatible provider is unavailable. Please retry later.",
    }
    return code, messages[code]


WRAPPED_PROCESSING_ERROR_PREFIX = "I encountered an error processing your request:"
WRAPPED_CONTEXTUAL_PROCESSING_ERROR_PREFIX = "I encountered an error processing your request"


# Throttle "task_progress" events published to per-conversation SSE channels.
# Per-task token streaming continues to fan out at full rate on the
# task-scoped channel; conversation subscribers (especially anonymous shared
# chat viewers without per-task SSE access) only need a coarser progress
# heartbeat to know when to refresh.
_CONV_PROGRESS_THROTTLE_S = 0.5
_LAST_CONV_PROGRESS_TS: Dict[str, float] = {}
COMPACTION_TASK_USER_MESSAGE = "__ragtime_compaction__"


def is_compaction_task_message(user_message: str | None) -> bool:
    return (user_message or "").strip() == COMPACTION_TASK_USER_MESSAGE


def _find_compaction_split_index(messages: list[ChatMessage], keep_recent_pairs: int) -> tuple[int, list[ChatMessage]]:
    last_compaction_index = max((idx for idx, msg in enumerate(messages) if msg.role == "compaction"), default=-1)
    summary_start = last_compaction_index if last_compaction_index >= 0 else 0
    uncompacted_start = last_compaction_index + 1
    if keep_recent_pairs <= 0:
        return len(messages), messages[summary_start:]
    recent_user_turns = 0

    for idx in range(len(messages) - 1, uncompacted_start - 1, -1):
        if messages[idx].role != "user":
            continue
        recent_user_turns += 1
        if recent_user_turns >= keep_recent_pairs:
            split_index = idx
            return split_index, messages[summary_start:split_index]

    return len(messages), []


def _find_compaction_split_index_with_fallback(
    messages: list[ChatMessage],
    preferred_keep_recent_pairs: int,
    *,
    min_summary_messages: int = 2,
) -> tuple[int, list[ChatMessage]]:
    max_keep_recent_pairs = max(0, int(preferred_keep_recent_pairs))
    for keep_recent_pairs in range(max_keep_recent_pairs, -1, -1):
        split_index, messages_to_summarize = _find_compaction_split_index(messages, keep_recent_pairs)
        if len(messages_to_summarize) >= min_summary_messages:
            return split_index, messages_to_summarize
    return len(messages), []


async def _notify_conversation_progress(conversation_id: str, task_id: str) -> None:
    now = time.monotonic()
    last = _LAST_CONV_PROGRESS_TS.get(conversation_id, 0.0)
    if now - last < _CONV_PROGRESS_THROTTLE_S:
        return
    _LAST_CONV_PROGRESS_TS[conversation_id] = now
    await task_event_bus.publish(
        f"conversation:{conversation_id}",
        {
            "event": "task_progress",
            "task_id": task_id,
            "conversation_id": conversation_id,
        },
    )


def _extract_wrapped_processing_error(full_response: str) -> Optional[str]:
    """Return wrapped internal error detail if response is the generic error shell."""
    text = (full_response or "").strip()
    if not text.startswith(WRAPPED_PROCESSING_ERROR_PREFIX):
        if not text.startswith(WRAPPED_CONTEXTUAL_PROCESSING_ERROR_PREFIX):
            return None

        detail = text[len(WRAPPED_CONTEXTUAL_PROCESSING_ERROR_PREFIX) :].strip()
        if detail.startswith(":"):
            detail = detail[1:].strip()
        return detail or "Internal processing error"

    detail = text[len(WRAPPED_PROCESSING_ERROR_PREFIX) :].strip()
    return detail or "Internal processing error"


def _synthesize_incomplete_response(
    events: list[dict[str, Any]],
    tool_calls: list[dict[str, Any]],
    hit_max_iterations: bool,
) -> Optional[str]:
    """Build a visible fallback only when a run ended cleanly without final text."""
    had_tool_activity = bool(tool_calls) or any(ev.get("type") == "tool" for ev in events)
    had_reasoning_activity = any(ev.get("type") == "reasoning" for ev in events)

    if not (had_tool_activity or had_reasoning_activity):
        return None

    last_tool_name = next(
        (str(ev.get("tool")) for ev in reversed(events) if ev.get("type") == "tool" and ev.get("tool")),
        "tool",
    )

    if hit_max_iterations:
        return (
            "I finished this run without emitting a final answer text "
            "before hitting the iteration limit. "
            "Please send Continue so I can resume from the current state."
        )

    if had_tool_activity:
        return (
            "I completed tool activity but did not emit a final answer text "
            f"(last tool: {last_tool_name}). "
            "Please send Continue and I will finalize the response."
        )

    return "I emitted reasoning but no final answer text in this run. Please send Continue and I will complete the response."


def _has_recoverable_stream_activity(
    full_response: str,
    events: list[dict[str, Any]],
    tool_calls: list[dict[str, Any]],
    running_tool_indices: dict[str, int],
) -> bool:
    """Return True when a stalled stream has enough activity to persist gracefully."""
    return bool(full_response.strip()) or bool(events) or bool(tool_calls) or bool(running_tool_indices)


def _mark_running_tools_completed(
    events: list[dict[str, Any]],
    running_tool_indices: dict[str, int],
) -> None:
    """Close unresolved tool rows so persisted event logs do not show them forever running."""
    for tool_idx in list(running_tool_indices.values()):
        if 0 <= tool_idx < len(events) and events[tool_idx].get("type") == "tool" and "output" not in events[tool_idx]:
            events[tool_idx]["output"] = "Tool completed or stream ended without a final tool_end event."
    running_tool_indices.clear()


async def _persist_partial_assistant_message(
    conversation_id: str,
    full_response: str,
    events: list[dict[str, Any]],
) -> bool:
    """Persist any partial assistant turn that has text or structured events."""
    has_partial_text = bool(full_response.strip())
    has_partial_activity = bool(events)
    if not has_partial_text and not has_partial_activity:
        return False

    persisted = await repository.add_message(
        conversation_id,
        "assistant",
        full_response,
        events=events if events else None,
    )
    try:
        await repository.link_assistant_snapshot_tool_calls(
            persisted,
            getattr(persisted, "workspace_id", None) if persisted else None,
        )
    except Exception as link_err:
        logger.warning(f"Failed to link agent-created snapshot to assistant message: {link_err}")
    return True


async def _link_assistant_snapshot(persisted: Any) -> None:
    """Best-effort snapshot linking shared by every terminal outcome."""
    if not persisted:
        return
    try:
        await repository.link_assistant_snapshot_tool_calls(persisted, getattr(persisted, "workspace_id", None))
    except Exception as link_err:
        logger.warning("Failed to link agent-created snapshot to assistant message: %s", link_err)


async def _close_stream_handles(
    stream_iter: Any,
    stream: Any,
    task_id: str,
) -> None:
    """Best-effort close of async stream handles to stop upstream generation."""
    closers: list[tuple[str, Any]] = []

    iter_aclose = getattr(stream_iter, "aclose", None)
    if callable(iter_aclose):
        closers.append(("stream iterator", iter_aclose))

    stream_aclose = getattr(stream, "aclose", None)
    if callable(stream_aclose) and stream is not stream_iter:
        closers.append(("stream", stream_aclose))

    for label, closer in closers:
        try:
            result = closer()
            if asyncio.iscoroutine(result) or isinstance(result, asyncio.Future):
                await result
        except Exception as close_err:
            logger.debug(
                "Failed to close %s for background task %s: %s",
                label,
                task_id,
                close_err,
            )


def parse_message_content(content: str) -> Union[str, List[Dict[str, Any]]]:
    """
    Parse message content that might be a JSON-encoded multimodal payload.

    Handles these shapes:
    - '[{"type":"text","text":"..."}, {"type":"image_url",...}]'
    - '{"content": [...]}'
    - '{"role": "user", "content": "[...]"}' (double-wrapped)
    - '{"type":"text","text":"..."}' (single part object)
    """
    if not content:
        return content

    trimmed = content.lstrip()
    if not trimmed or trimmed[0] not in "[{":
        return content

    try:
        parsed: Any = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return content

    # Direct list of content parts
    if isinstance(parsed, list):
        if parsed and isinstance(parsed[0], dict) and "type" in parsed[0]:
            logger.debug(
                "Parsed multimodal content: %s parts, types=%s",
                len(parsed),
                [part.get("type") if isinstance(part, dict) else type(part).__name__ for part in parsed],
            )
            return parsed
        return content

    if isinstance(parsed, dict):
        # Single content part dict
        if parsed.get("type"):
            return [parsed]

        # Wrapped with content field
        if "content" in parsed:
            inner = parsed["content"]
            if isinstance(inner, list):
                return inner
            if isinstance(inner, str) and inner != content:
                inner_parsed = parse_message_content(inner)
                return inner_parsed

    return content


def strip_images_from_content(
    content: Union[str, List[Dict[str, Any]]],
) -> Union[str, List[Dict[str, Any]]]:
    """
    Strip image_url parts from multimodal content to reduce token usage in history.

    Images in chat history are generally not needed - only the current message
    needs the actual image data. This significantly reduces tokens sent to the LLM.
    """
    if isinstance(content, str):
        return content

    if not isinstance(content, list):
        return content

    # Filter out image_url parts, keep text and file references
    stripped = []
    image_count = 0
    for part in content:
        if isinstance(part, dict) and part.get("type") == "image_url":
            image_count += 1
            # Replace with a placeholder text
            stripped.append({"type": "text", "text": "[image attachment]"})
        else:
            stripped.append(part)

    if image_count > 0:
        logger.debug(f"Stripped {image_count} images from chat history")

    return stripped if stripped else content


def _truncate_tool_output(output: str, max_chars: int = 5000) -> str:
    """Truncate tool output for inclusion in chat history."""
    if not output:
        return "(no output)"
    output = strip_table_metadata(output)
    if len(output) > max_chars:
        return output[:max_chars] + "... (truncated)"
    return output


def rebuild_tool_messages_from_events(
    events: list[dict[str, Any]],
    msg_idx: int,
    max_tool_output_chars: int = 5000,
) -> list[Any]:
    """Convert stored chronological events into native LangChain message objects.

    Produces ``AIMessage(tool_calls=[...])`` + ``ToolMessage(...)`` pairs for tool
    events, and regular ``AIMessage(content=...)`` for content blocks.  This format
    is what LangChain's agent executor expects and prevents the LLM from echoing
    tool-call metadata as conversational text.

    Args:
        events: Chronological event dicts from a stored assistant message.
        msg_idx: Index of the parent message in the conversation (used to
            generate deterministic ``tool_call_id`` values).
        max_tool_output_chars: Maximum characters per tool output before truncation.

    Returns:
        List of ``BaseMessage`` objects ready for the ``chat_history`` placeholder.
    """
    messages: list[Any] = []
    pending_content = ""
    tool_seq = 0

    for ev in events:
        ev_type = ev.get("type")

        if ev_type == "content":
            pending_content += ev.get("content", "")

        elif ev_type == "tool":
            # Flush accumulated text before this tool call
            if pending_content.strip():
                messages.append(AIMessage(content=pending_content))
                pending_content = ""

            tool_call_id = f"call_{msg_idx}_{tool_seq}"
            tool_seq += 1
            tool_name = ev.get("tool", "unknown")
            tool_args = ev.get("input") or {}
            tool_output = _truncate_tool_output(str(ev.get("output", "")), max_tool_output_chars)

            messages.append(
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": tool_name,
                            "args": tool_args,
                            "id": tool_call_id,
                        }
                    ],
                )
            )
            messages.append(
                ToolMessage(
                    content=tool_output,
                    tool_call_id=tool_call_id,
                )
            )

        elif ev_type == "reasoning":
            # Reasoning blocks are internal; skip in history
            continue

    # Flush any trailing content
    if pending_content.strip():
        messages.append(AIMessage(content=pending_content))

    return messages


def compaction_system_content(summary: str) -> str:
    return (
        "Earlier conversation history has been compacted. Use this continuity summary as the authoritative context "
        "for messages before this point, then continue with the uncompressed messages that follow.\n\n"
        f"{summary}"
    )


class BackgroundTaskService:
    """Service for managing background chat tasks."""

    def __init__(self) -> None:
        self._running_tasks: Dict[str, asyncio.Task] = {}
        self._subagent_children_by_parent_task: Dict[str, set[str]] = {}
        self._shutdown = False
        self._detached_completion_handlers: set[asyncio.Task[None]] = set()
        self._cleanup_task: Optional[asyncio.Task] = None
        self._filesystem_scheduler_task: Optional[asyncio.Task] = None
        self._schema_scheduler_task: Optional[asyncio.Task] = None
        self._git_scheduler_task: Optional[asyncio.Task] = None

    async def start(self):
        """Start the background task service."""
        await self.start_chat()
        self._filesystem_scheduler_task = asyncio.create_task(self._filesystem_reindex_scheduler())
        self._schema_scheduler_task = asyncio.create_task(self._schema_reindex_scheduler())
        self._git_scheduler_task = asyncio.create_task(self._git_reindex_scheduler())

    async def start_chat(self) -> None:
        """Start the shared chat recovery and maintenance without index schedulers."""
        logger.info("Background task service starting")
        self._shutdown = False
        # Resume any pending/running tasks from previous session
        await self._resume_stale_tasks()
        # Start cleanup task
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())

    async def stop(self):
        """Stop the background task service."""
        logger.info("Background task service stopping")
        self._shutdown = True

        detached_handlers = tuple(self._detached_completion_handlers)
        for task in detached_handlers:
            task.cancel()
        if detached_handlers:
            await asyncio.gather(*detached_handlers, return_exceptions=True)

        # Cancel cleanup task
        if self._cleanup_task and not self._cleanup_task.done():
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass

        # Cancel filesystem scheduler
        if self._filesystem_scheduler_task and not self._filesystem_scheduler_task.done():
            self._filesystem_scheduler_task.cancel()
            try:
                await self._filesystem_scheduler_task
            except asyncio.CancelledError:
                pass

        # Cancel schema scheduler
        if self._schema_scheduler_task and not self._schema_scheduler_task.done():
            self._schema_scheduler_task.cancel()
            try:
                await self._schema_scheduler_task
            except asyncio.CancelledError:
                pass

        # Cancel git scheduler
        if self._git_scheduler_task and not self._git_scheduler_task.done():
            self._git_scheduler_task.cancel()
            try:
                await self._git_scheduler_task
            except asyncio.CancelledError:
                pass

        # Cancel all running tasks
        for _, task in list(self._running_tasks.items()):
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        self._running_tasks.clear()

    async def _resume_stale_tasks(self):
        """Mark tasks that were running when server restarted as interrupted.

        Instead of automatically resuming tasks (which could cause issues if the
        conversation was modified or cleared), we mark them as 'interrupted' so
        the frontend can show a Continue button to the user.
        """
        try:
            db = await repository._get_db()
            stale_tasks = await db.chattask.find_many(where={"status": {"in": ["pending", "running"]}})

            if not stale_tasks:
                return

            count = 0
            for prisma_task in stale_tasks:
                # Mark as interrupted instead of resuming, without overwriting
                # a task another worker has already finalized.
                updated = await db.chattask.update_many(
                    where={"id": prisma_task.id, "status": {"in": ["pending", "running"]}},
                    data={
                        "status": "interrupted",
                        "completedAt": utc_now(),
                        "lastUpdateAt": utc_now(),
                    },
                )
                if updated:
                    await db.execute_raw(
                        f"UPDATE conversations SET active_task_id = NULL WHERE id = '{prisma_task.conversationId}' AND active_task_id = '{prisma_task.id}'"
                    )
                    count += 1

            if count > 0:
                logger.info(f"Marked {count} stale task(s) as interrupted")

                # Finalize any open usage attempts linked to these stale tasks
                stale_task_ids = [t.id for t in stale_tasks]
                usage_count = await finalize_stale_attempts_for_tasks(stale_task_ids)
                if usage_count > 0:
                    logger.info(f"Finalized {usage_count} stale usage attempt(s)")

        except Exception as e:
            logger.error(f"Failed to mark stale tasks as interrupted: {e}")

    async def _cleanup_loop(self):
        """Periodically clean up stale tasks."""
        while not self._shutdown:
            try:
                await asyncio.sleep(300)  # Every 5 minutes
                await repository.cleanup_stale_tasks(max_age_seconds=600)
                await cleanup_expired_chat_attachments()
                await cleanup_expired_artifacts()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in cleanup loop: {e}")

    async def _filesystem_reindex_scheduler(self):
        """
        Periodically check filesystem indexer tools and trigger re-indexing.

        Runs every hour and checks each filesystem_indexer tool config to see
        if it's due for re-indexing based on its configured interval.
        """
        # Initial delay to let the system stabilize
        await asyncio.sleep(60)

        while not self._shutdown:
            try:
                await self._check_and_trigger_filesystem_reindex()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in filesystem reindex scheduler: {e}")

            # Check every hour
            await asyncio.sleep(3600)

    async def _check_and_trigger_filesystem_reindex(self):
        """Check filesystem indexer tools and trigger re-indexing if due."""
        try:
            db = await repository._get_db()

            # Get all enabled filesystem_indexer tool configs
            tool_configs = await db.toolconfig.find_many(
                where={
                    "toolType": "filesystem_indexer",
                    "enabled": True,
                }
            )

            for config in tool_configs:
                try:
                    connection_config = config.connectionConfig
                    if not isinstance(connection_config, dict):
                        continue

                    # Parse the connection config
                    fs_config = FilesystemConnectionConfig(**connection_config)

                    # Skip if manual-only (interval = 0)
                    if fs_config.reindex_interval_hours <= 0:
                        continue

                    # Check if re-indexing is due
                    last_indexed = fs_config.last_indexed_at
                    anchored_due = is_anchored_schedule_due(
                        interval_seconds=fs_config.reindex_interval_hours * 3600,
                        start_minute=fs_config.reindex_start_minute,
                        timezone_name=fs_config.reindex_timezone,
                        last_run_at=last_indexed,
                    )
                    if anchored_due is False:
                        continue
                    if anchored_due is True:
                        pass
                    elif last_indexed:
                        next_reindex = last_indexed + timedelta(hours=fs_config.reindex_interval_hours)
                        # Use timezone-aware comparison (handle both naive and aware)
                        now = datetime.now(timezone.utc)
                        # Make last_indexed tz-aware if needed
                        if last_indexed.tzinfo is None:
                            last_indexed = last_indexed.replace(tzinfo=timezone.utc)
                            next_reindex = last_indexed + timedelta(hours=fs_config.reindex_interval_hours)
                        if now < next_reindex:
                            continue  # Not due yet

                    # Trigger re-indexing
                    logger.info(f"Triggering scheduled re-index for '{config.name}' (last indexed: {last_indexed or 'never'})")
                    await filesystem_indexer.trigger_index(
                        tool_config_id=config.id,
                        config=fs_config,
                        full_reindex=False,  # Incremental
                    )

                except Exception as e:
                    logger.warning(f"Error checking filesystem tool '{config.name}': {e}")

        except Exception as e:
            logger.error(f"Error in filesystem reindex check: {e}")

    async def _schema_reindex_scheduler(self):
        """
        Periodically check SQL database tools and trigger schema re-indexing.

        Runs every hour and checks each schema-capable tool config to see
        if it's due for schema re-indexing based on its configured interval.
        """
        # Initial delay to let the system stabilize
        await asyncio.sleep(120)  # 2 minutes

        while not self._shutdown:
            try:
                await self._check_and_trigger_schema_reindex()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in schema reindex scheduler: {e}")

            # Check every hour
            await asyncio.sleep(3600)

    async def _check_and_trigger_schema_reindex(self):
        """Check SQL database tools and trigger schema re-indexing if due."""
        try:
            # Use repository to get properly decrypted tool configs
            all_tools = await repository.list_tool_configs(enabled_only=True)

            # Filter for schema-capable tools (postgres, mssql, mysql)
            tool_configs = [t for t in all_tools if t.tool_type.value in SCHEMA_INDEXER_CAPABLE_TYPES]

            for config in tool_configs:
                try:
                    connection_config = config.connection_config
                    if not isinstance(connection_config, dict):
                        continue

                    # Parse into SchemaIndexConfig to handle type coercion and validation
                    # This properly handles cases where numeric values are stored as strings
                    try:
                        schema_config = SchemaIndexConfig(**connection_config)
                    except Exception:
                        continue

                    if not schema_config.schema_index_enabled:
                        continue

                    if schema_config.schema_index_interval_hours <= 0:
                        continue  # Manual only

                    # Check if re-indexing is due
                    last_indexed = schema_config.last_schema_indexed_at
                    anchored_due = is_anchored_schedule_due(
                        interval_seconds=schema_config.schema_index_interval_hours * 3600,
                        start_minute=schema_config.schema_index_start_minute,
                        timezone_name=schema_config.schema_index_timezone,
                        last_run_at=last_indexed,
                    )
                    if anchored_due is False:
                        continue
                    if anchored_due is True:
                        pass
                    elif last_indexed:
                        # Ensure timezone awareness for comparison
                        if last_indexed.tzinfo is None:
                            last_indexed = last_indexed.replace(tzinfo=timezone.utc)

                        next_reindex = last_indexed + timedelta(hours=schema_config.schema_index_interval_hours)
                        if datetime.now(timezone.utc) < next_reindex:
                            continue  # Not due yet

                    # Trigger schema re-indexing
                    if not config.id:
                        logger.warning("Skipping scheduled schema re-index for '%s': tool config has no id", config.name)
                        continue

                    logger.info(f"Triggering scheduled schema re-index for '{config.name}' (last indexed: {last_indexed or 'never'})")
                    await schema_indexer.trigger_index(
                        tool_config_id=config.id,
                        tool_type=config.tool_type.value,
                        connection_config=connection_config,
                        full_reindex=False,  # Use hash-based change detection
                        tool_name=safe_tool_name(config.name) or None,
                    )

                except Exception as e:
                    logger.warning(f"Error checking schema for tool '{config.name}': {e}")

        except Exception as e:
            logger.error(f"Error in schema reindex check: {e}")

    async def _git_reindex_scheduler(self):
        """
        Periodically check git-based indexes and trigger pull & re-indexing.

        Runs every hour and checks each git-based index to see
        if it's due for re-indexing based on its configured interval.
        """
        # Initial delay to let the system stabilize
        await asyncio.sleep(180)  # 3 minutes

        while not self._shutdown:
            try:
                await self._check_and_trigger_git_reindex()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in git reindex scheduler: {e}")

            # Check every hour
            await asyncio.sleep(3600)

    async def _check_and_trigger_git_reindex(self):
        """Check git-based indexes and trigger pull & re-indexing if due."""
        try:
            db = await repository._get_db()

            # Get all git-based index metadata
            git_indexes = await db.indexmetadata.find_many(where={"sourceType": "git"})

            for metadata in git_indexes:
                try:
                    # Get config snapshot
                    config_snapshot = metadata.configSnapshot
                    if not isinstance(config_snapshot, dict):
                        continue

                    if metadata.webhookId and metadata.webhookSecret:
                        continue

                    # Get reindex interval (default 0 = manual only)
                    interval_hours = config_snapshot.get("reindex_interval_hours", 0)
                    if interval_hours <= 0:
                        continue  # Manual only

                    # Check if re-indexing is due
                    last_modified = metadata.lastModified
                    anchored_due = is_anchored_schedule_due(
                        interval_seconds=int(interval_hours) * 3600,
                        start_minute=config_snapshot.get("reindex_start_minute"),
                        timezone_name=config_snapshot.get("reindex_timezone"),
                        last_run_at=last_modified,
                    )
                    if anchored_due is False:
                        continue
                    if anchored_due is True:
                        pass
                    elif last_modified:
                        next_reindex = coerce_utc_datetime(last_modified + timedelta(hours=interval_hours))
                        if utc_now() < next_reindex:
                            continue  # Not due yet

                    # Check if there's already a running job for this index
                    running_job = await db.indexjob.find_first(
                        where={
                            "name": metadata.name,
                            "status": {"in": ["pending", "processing"]},
                        }
                    )
                    if running_job:
                        logger.debug(f"Skipping scheduled git reindex for '{metadata.name}': job {running_job.id} already running")
                        continue

                    # Get stored token (decrypt if needed)
                    from ragtime.core.encryption import decrypt_secret

                    git_token = decrypt_secret(metadata.gitToken) if metadata.gitToken else None

                    # Build config from snapshot
                    from ragtime.indexer.models import IndexConfig, OcrMode, OcrProvider

                    # Handle legacy enable_ocr field and convert to ocr_mode
                    ocr_mode_str = config_snapshot.get("ocr_mode", "disabled")
                    if ocr_mode_str == "disabled" and config_snapshot.get("enable_ocr", False):
                        ocr_mode_str = "tesseract"  # Legacy compatibility

                    config = IndexConfig(
                        name=metadata.name,
                        description=metadata.description or "",
                        file_patterns=config_snapshot.get("file_patterns", ["**/*"]),
                        exclude_patterns=config_snapshot.get(
                            "exclude_patterns",
                            ["**/test/**", "**/tests/**", "**/__pycache__/**"],
                        ),
                        chunk_size=config_snapshot.get("chunk_size", 1000),
                        chunk_overlap=config_snapshot.get("chunk_overlap", 200),
                        max_file_size_kb=config_snapshot.get("max_file_size_kb", 500),
                        ocr_mode=OcrMode(ocr_mode_str),
                        ocr_provider=(OcrProvider(config_snapshot["ocr_provider"]) if config_snapshot.get("ocr_provider") else None),
                        ocr_vision_model=config_snapshot.get("ocr_vision_model"),
                        git_clone_timeout_minutes=config_snapshot.get("git_clone_timeout_minutes", 5),
                        git_history_depth=config_snapshot.get("git_history_depth", 1),
                        reindex_interval_hours=interval_hours,
                        reindex_start_minute=config_snapshot.get("reindex_start_minute"),
                        reindex_timezone=config_snapshot.get("reindex_timezone"),
                    )

                    # Trigger re-indexing
                    logger.info(f"Triggering scheduled git pull & re-index for '{metadata.name}' (last indexed: {last_modified or 'never'})")
                    await indexer.create_index_from_git(
                        git_url=metadata.source or "",
                        branch=metadata.gitBranch or "main",
                        config=config,
                        git_token=git_token,
                    )

                except Exception as e:
                    logger.warning(f"Error checking git index '{metadata.name}': {e}")

        except Exception as e:
            logger.error(f"Error in git reindex check: {e}")

    def start_task(
        self,
        conversation_id: str,
        user_message: str,
        existing_task_id: Optional[str] = None,
        blocked_tool_names: Optional[set[str]] = None,
        workspace_context: Optional[dict[str, Any]] = None,
        current_time_context: Optional[dict[str, Any]] = None,
        ui_theme_context: Optional[dict[str, Any]] = None,
        current_user_context: Optional[dict[str, Any]] = None,
        disabled_builtin_tool_ids: Optional[set[str]] = None,
        usage_attempt_id: Optional[str] = None,
        *,
        execution_policy: Optional[dict[str, Any]] = None,
        protection_surface: str = "chat",
        dispatch_ready: asyncio.Event | None = None,
    ) -> str:
        """
        Start a background task for processing a chat message.

        Args:
            conversation_id: The conversation ID
            user_message: The user's message to process
            existing_task_id: Optional existing task ID to resume
            usage_attempt_id: Optional usage tracking attempt ID

        Returns:
            The task ID
        """
        task_id = existing_task_id or ""
        desktop = desktop_launch() is not None

        def dispatch_allowed() -> bool:
            if not desktop:
                return True
            grant = current_user_context.get("desktop_grant") if current_user_context else None
            return not self._shutdown and rag.desktop_tools.can_dispatch(conversation_id, grant)

        async def run_with_policy_context() -> None:
            if dispatch_ready is not None:
                await dispatch_ready.wait()
            if not dispatch_allowed():
                await repository.cancel_chat_task(task_id)
                return
            # Keep both identities bound for every nested provider boundary,
            # including calls made after the request's ContextVar is gone.
            conversation = await repository.get_conversation(conversation_id)
            caller_user_id = str(current_user_context.get("user_id") or "").strip() if current_user_context else None
            owner_user_id = getattr(conversation, "user_id", None)
            protection_context = content_protection_context(user_id=caller_user_id, owner_user_id=owner_user_id, surface=protection_surface)
            surface: GenerationSurface = "userspace" if getattr(conversation, "workspace_id", None) else "chat"
            with generation_context(surface, caller_user_id, owner_user_id), bind_content_protection_context(protection_context):
                await run()

        async def run() -> None:
            nonlocal task_id
            effective_execution_policy = execution_policy
            full_response = ""
            events: list[dict[str, Any]] = []
            tool_calls: list[dict[str, Any]] = []
            partial_message_persisted = False
            reasoning_block_started_at: Optional[datetime] = None
            conv: Any = None
            app_settings: dict[str, Any] = {}
            try:
                # Queued tasks may be created by non-HTTP callers.  Check the
                # submitted body before a task row or message can retain it.
                await authorize_inbound(
                    user_message,
                    context=content_protection_context(
                        user_id=str(current_user_context.get("user_id") or "").strip() if current_user_context else None,
                        owner_user_id=getattr(await repository.get_conversation(conversation_id), "user_id", None),
                        surface=protection_surface,
                    ),
                )
                # Create or get the task
                if not task_id:
                    task = await repository.create_chat_task(conversation_id, user_message, execution_policy=execution_policy)
                    task_id = task.id
                else:
                    existing_task = await repository.get_chat_task(task_id)
                    if not existing_task:
                        logger.error(f"Task {task_id} not found")
                        return
                    stored_policy = getattr(existing_task, "execution_policy", None)
                    if stored_policy is not None:
                        effective_execution_policy = stored_policy

                # Update status to running
                if not dispatch_allowed():
                    await repository.cancel_chat_task(task_id)
                    return
                started = await repository.update_chat_task_status(task_id, ChatTaskStatus.running)
                if desktop and not started:
                    return
                if not dispatch_allowed():
                    await repository.cancel_chat_task(task_id)
                    return

                # Notify conversation subscribers (SSE) that a task has started.
                # Both authenticated ChatPanel and PublicSharedChatView listen on
                # `conversation:{id}` so they can react in real time without
                # frequent polling.
                await task_event_bus.publish(
                    f"conversation:{conversation_id}",
                    {
                        "event": "task_started",
                        "task_id": task_id,
                        "conversation_id": conversation_id,
                    },
                )

                # Bind usage attempt to this task
                if usage_attempt_id:
                    await bind_usage_attempt_task(usage_attempt_id, task_id)

                # Get conversation for chat history
                conv = await repository.get_conversation(conversation_id)
                if not conv:
                    await repository.update_chat_task_status(task_id, ChatTaskStatus.failed, "Conversation not found")
                    return

                # A queued task can outlive the request that created it. Resolve
                # policy afresh before it prepares or starts any model work.
                await require_generation(
                    str(current_user_context.get("user_id") or "") if current_user_context else None,
                    conv.user_id,
                )

                # Build chat history (exclude the user message we're about to process)
                # Include tool call information so the LLM has full context
                app_settings = await SettingsCache.get_instance().get_settings()
                max_tool_output_chars = int(app_settings.get("max_tool_output_chars", 5000))

                chat_history: list[BaseMessage] = []
                for msg_idx, msg in enumerate(conv.messages[:-1]):  # Exclude last (current user) message
                    if msg.role == "compaction":
                        chat_history = [SystemMessage(content=compaction_system_content(msg.content))]
                    elif msg.role == "user":
                        # Parse content in case it's a JSON-encoded multimodal array
                        parsed_content = parse_message_content(msg.content)
                        if not isinstance(parsed_content, str):
                            parsed_content, attachment_stats = await rag.preprocess_message_content_async(
                                parsed_content,
                                conversation_id=conversation_id,
                                user_id=conv.user_id,
                                workspace_id=getattr(conv, "workspace_id", None),
                                model_id=conv.model,
                            )
                            if attachment_stats:
                                logger.debug(
                                    "Expanded chat history attachments for conversation=%s files=%d included_chunks=%d",
                                    conversation_id,
                                    attachment_stats.get("file_count", 0),
                                    attachment_stats.get("included_chunk_count", 0),
                                )
                        # Strip images from history - they consume tokens but add little value
                        parsed_content = strip_images_from_content(parsed_content)
                        chat_history.append(HumanMessage(content=cast(str | list[str | dict[str, Any]], parsed_content)))
                    elif msg.role == "assistant":
                        if is_denial_notice(msg):
                            continue
                        if msg.events:
                            # Reconstruct native AIMessage(tool_calls) + ToolMessage pairs
                            chat_history.extend(rebuild_tool_messages_from_events(msg.events, msg_idx, max_tool_output_chars))
                        elif msg.content and msg.content.strip():
                            chat_history.append(AIMessage(content=msg.content))

                # Releasing persisted history to either the ordinary model or
                # a continuation is a protected read, not an implicit grant.
                await authorize_history(
                    chat_history,
                    context=content_protection_context(
                        user_id=str(current_user_context.get("user_id") or "").strip() if current_user_context else None,
                        owner_user_id=conv.user_id,
                        surface=protection_surface,
                    ),
                )

                if not rag.is_ready:
                    await repository.update_chat_task_status(task_id, ChatTaskStatus.failed, "RAG service not ready")
                    await task_event_bus.publish(
                        task_id,
                        {
                            "completed": True,
                            "status": "failed",
                            "error": "RAG service not ready",
                        },
                    )
                    await task_event_bus.publish(
                        f"conversation:{conversation_id}",
                        {
                            "event": "task_completed",
                            "task_id": task_id,
                            "status": "failed",
                            "error": "RAG service not ready",
                        },
                    )
                    return

                # Track running tools by run_id -> index in events list
                running_tool_indices: dict[str, int] = {}
                hit_max_iterations = False  # Track if we hit the iteration limit
                provider_error_code: str | None = None
                provider_error_content = ""
                provider_error_provider: str | None = None
                last_update = utc_now()
                current_version = 0  # Version counter for efficient client polling
                pending_streaming_publish = False
                streaming_publish_lock = asyncio.Lock()
                streaming_pending_flush_interval_s = 0.25

                async def emit_streaming_state(*, require_pending: bool = False) -> bool:
                    nonlocal current_version, last_update, pending_streaming_publish

                    async with streaming_publish_lock:
                        if require_pending and not pending_streaming_publish:
                            return False

                        events_snapshot = copy.deepcopy(events)
                        tool_calls_snapshot = copy.deepcopy(tool_calls)

                        result = await repository.update_chat_task_streaming_state(
                            task_id,
                            full_response,
                            events_snapshot,
                            tool_calls_snapshot,
                            hit_max_iterations,
                            current_version,
                        )
                        last_update = utc_now()
                        pending_streaming_publish = False
                        if result and result.streaming_state:
                            current_version = result.streaming_state.version
                            await task_event_bus.publish(task_id, result.streaming_state.dict())
                            await _notify_conversation_progress(conversation_id, task_id)
                            return True
                        return False

                async def flush_pending_streaming_state() -> None:
                    while True:
                        await asyncio.sleep(streaming_pending_flush_interval_s)
                        if not pending_streaming_publish:
                            continue
                        if (utc_now() - last_update).total_seconds() < streaming_pending_flush_interval_s:
                            continue
                        await emit_streaming_state(require_pending=True)

                # Use UI agent (with chart tool and enhanced prompt)
                # Parse user message in case it's a JSON-encoded multimodal array
                parsed_user_message = parse_message_content(user_message)

                # Inactivity timeout: if the LLM/agent stream yields no
                # events for this many seconds the task is considered stuck
                # (e.g. hung LLM API call during heavy server load).
                # Must exceed the maximum tool timeout (default 300s) since
                # tool execution blocks the event stream between tool_start
                # and tool_end.
                _STREAM_INACTIVITY_TIMEOUT = 600  # 10 minutes

                request_user_id = str(current_user_context.get("user_id") or "").strip() if current_user_context else ""

                if not dispatch_allowed():
                    raise asyncio.CancelledError
                _stream = rag.process_query_stream(
                    parsed_user_message,
                    chat_history,
                    is_ui=True,
                    blocked_tool_names=blocked_tool_names,
                    workspace_context=workspace_context,
                    current_time_context=current_time_context,
                    ui_theme_context=ui_theme_context,
                    current_user_context=current_user_context,
                    conversation_model=conv.model,
                    conversation_id=conversation_id,
                    user_id=request_user_id or conv.user_id,
                    chat_task_id=task_id,
                    message_index=len(conv.messages),
                    disabled_builtin_tool_ids=disabled_builtin_tool_ids,
                    protection_surface=protection_surface,
                )
                _stream_iter = _stream.__aiter__()
                pending_streaming_flusher = asyncio.create_task(flush_pending_streaming_state())
                try:
                    while True:
                        try:
                            event = await asyncio.wait_for(
                                _stream_iter.__anext__(),
                                timeout=_STREAM_INACTIVITY_TIMEOUT,
                            )
                        except StopAsyncIteration:
                            break
                        except asyncio.TimeoutError as exc:
                            if _has_recoverable_stream_activity(
                                full_response,
                                events,
                                tool_calls,
                                running_tool_indices,
                            ):
                                # Edge case: some provider streams can stall after
                                # emitting usable assistant text or structured
                                # reasoning/tool activity, never sending an explicit
                                # stream end event. Treat this as a clean end so the
                                # no-text fallback can emit a visible final message.
                                logger.warning(
                                    "Task %s stream inactive for %ss after partial activity; "
                                    "treating as graceful stream end "
                                    "(content_chars=%d, events=%d, tool_calls=%d, running_tools=%d)",
                                    task_id,
                                    _STREAM_INACTIVITY_TIMEOUT,
                                    len(full_response),
                                    len(events),
                                    len(tool_calls),
                                    len(running_tool_indices),
                                )

                                _mark_running_tools_completed(events, running_tool_indices)
                                break

                            raise TimeoutError(f"LLM/agent stream produced no output for {_STREAM_INACTIVITY_TIMEOUT}s - possible hung API call") from exc

                        if self._shutdown:
                            await repository.update_chat_task_status(
                                task_id,
                                ChatTaskStatus.interrupted,
                                error_message=DEV_SERVER_INTERRUPT_MESSAGE,
                            )
                            await task_event_bus.publish(
                                task_id,
                                {
                                    "completed": True,
                                    "status": "interrupted",
                                    "error": DEV_SERVER_INTERRUPT_MESSAGE,
                                },
                            )
                            await task_event_bus.publish(
                                f"conversation:{conversation_id}",
                                {
                                    "event": "task_completed",
                                    "task_id": task_id,
                                    "status": "interrupted",
                                    "error": DEV_SERVER_INTERRUPT_MESSAGE,
                                },
                            )
                            return

                        if not isinstance(event, dict):
                            # Text token
                            token = event
                            full_response += token

                            if reasoning_block_started_at is not None:
                                finalize_reasoning_block(events, reasoning_block_started_at)
                                reasoning_block_started_at = None

                            # Add to events
                            if events and events[-1].get("type") == "content":
                                events[-1]["content"] += token
                            else:
                                events.append(
                                    {
                                        "type": "content",
                                        "channel": "final",
                                        "content": token,
                                    }
                                )

                            # Update streaming state less frequently (every 400ms) for text tokens
                            # and let the periodic flusher publish the trailing text during quiet gaps.
                            pending_streaming_publish = True
                            now = utc_now()
                            if (now - last_update).total_seconds() > 0.4:
                                await emit_streaming_state()
                            continue

                        event_type = event.get("type")

                        # G emits structured provider failures so a payment stop
                        # cannot be mistaken for a text-only/synthetic success.
                        if event_type == "error":
                            code = str(event.get("code") or "").strip()
                            event_provider = str(event.get("provider") or "").strip().lower() or None
                            resolved_provider = (
                                event_provider or _explicit_provider_from_model(conv.model) or normalize_provider_name(app_settings.get("llm_provider", ""))
                            )
                            generic_terminal_codes = {
                                "authentication",
                                "rate_limited",
                                "timeout",
                                "unavailable",
                                "model_not_found",
                                "invalid_base_url",
                                "invalid_catalog",
                                "invalid_model_limits",
                            }
                            if desktop:
                                generic_terminal_codes.add("provider_error")
                            if code == "payment_required" or ((desktop or resolved_provider == "openai_compatible") and code in generic_terminal_codes):
                                provider_error_code = code
                                provider_error_content = str(event.get("content") or "").strip()
                                provider_error_provider = resolved_provider
                                break
                            # Unknown/advisory error codes: keep the safe text so it
                            # is not silently dropped from the persisted response.
                            fallback_content = str(event.get("content") or "").strip()
                            if fallback_content:
                                full_response += ("\n" if full_response else "") + fallback_content
                                events.append({"type": "content", "channel": "final", "content": fallback_content})
                            continue

                        if event_type == "tool_start":
                            run_id = event.get("run_id", "")
                            tool_name = event.get("tool")
                            # If the text throttle left final tokens unpublished, ship them
                            # before appending the running tool placeholder so the UI renders
                            # text completion and tool start as separate frames.
                            await emit_streaming_state(require_pending=True)
                            # Check if a ghost generating event already exists
                            # for this tool (created by tool_generating before
                            # on_tool_start fires).
                            ghost_idx = None
                            for gi in range(len(events) - 1, -1, -1):
                                gev = events[gi]
                                if gev.get("type") == "tool" and gev.get("tool") == tool_name and "output" not in gev and "input" not in gev:
                                    ghost_idx = gi
                                    break

                            if ghost_idx is not None:
                                # Upgrade the ghost event with full tool_start data
                                events[ghost_idx]["input"] = event.get("input")
                                events[ghost_idx]["connection"] = event.get("connection")
                                if event.get("mcp") is not None:
                                    events[ghost_idx]["mcp"] = event.get("mcp")
                                if event.get("presentation") is not None:
                                    events[ghost_idx]["presentation"] = event.get("presentation")
                                if run_id:
                                    running_tool_indices[run_id] = ghost_idx
                            else:
                                # Add tool call to events immediately (without output)
                                # This allows the frontend to show the hourglass/running state
                                tool_event = {
                                    "type": "tool",
                                    "channel": "commentary",
                                    "tool": tool_name,
                                    "input": event.get("input"),
                                    "connection": event.get("connection"),
                                    # No "output" key = running state
                                }
                                if event.get("mcp") is not None:
                                    tool_event["mcp"] = event.get("mcp")
                                if event.get("presentation") is not None:
                                    tool_event["presentation"] = event.get("presentation")
                                events.append(tool_event)
                                # Track this tool's index by run_id
                                if run_id:
                                    running_tool_indices[run_id] = len(events) - 1

                            # Force immediate update so the UI shows the running tool
                            await emit_streaming_state()

                        elif event_type == "tool_end":
                            run_id = event.get("run_id", "")
                            # Find the matching tool_start by run_id
                            tool_idx = running_tool_indices.pop(run_id, None)
                            if tool_idx is not None:
                                tool_output = event.get("output")
                                synthetic_recovery = bool(event.get("synthetic") or event.get("recovery"))
                                if isinstance(tool_output, str) and "Treat this as a failed tool result" in tool_output:
                                    synthetic_recovery = True
                                tool_failed = bool(event.get("failed")) or (isinstance(tool_output, str) and tool_output.startswith("Error:"))
                                # Update the existing tool event with output
                                events[tool_idx]["output"] = tool_output
                                if event.get("mcp") is not None:
                                    events[tool_idx]["mcp"] = event.get("mcp")
                                if event.get("presentation") is not None:
                                    events[tool_idx]["presentation"] = event.get("presentation")
                                tool_calls.append(
                                    {
                                        "tool": events[tool_idx]["tool"],
                                        "input": events[tool_idx].get("input"),
                                        "output": events[tool_idx].get("output"),
                                        "connection": events[tool_idx].get("connection"),
                                        "presentation": events[tool_idx].get("presentation"),
                                        "mcp": events[tool_idx].get("mcp"),
                                        "success": event.get("success"),
                                        "failed": tool_failed,
                                        "synthetic": synthetic_recovery,
                                    }
                                )

                                # Force immediate update so the UI shows the completed tool
                                await emit_streaming_state()

                        elif event_type == "max_iterations_reached":
                            hit_max_iterations = True
                            logger.info(f"Task {task_id} hit max iterations limit")
                            # Force immediate update
                            await emit_streaming_state()

                        elif event_type == "tool_generating":
                            # LLM is streaming tool call arguments - update
                            # the latest running tool event with line progress.
                            gen_tool = event.get("tool", "")
                            gen_lines = event.get("lines", 0)
                            updated_tool_progress = False
                            if gen_tool and gen_lines:
                                # Find the last running tool event matching this name
                                for i in range(len(events) - 1, -1, -1):
                                    ev = events[i]
                                    if ev.get("type") == "tool" and ev.get("tool") == gen_tool and "output" not in ev:
                                        ev["generating_lines"] = gen_lines
                                        updated_tool_progress = True
                                        break
                                else:
                                    # No matching running tool - emit a ghost
                                    # tool event so the frontend shows progress
                                    events.append(
                                        {
                                            "type": "tool",
                                            "channel": "commentary",
                                            "tool": gen_tool,
                                            "generating_lines": gen_lines,
                                            **({"presentation": event.get("presentation")} if event.get("presentation") is not None else {}),
                                        }
                                    )
                                    updated_tool_progress = True

                            if updated_tool_progress:
                                pending_streaming_publish = True

                            # Throttle updates to avoid flooding the SSE bus
                            now = utc_now()
                            if pending_streaming_publish and (now - last_update).total_seconds() > 0.6:
                                await emit_streaming_state()

                        elif event_type == "reasoning":
                            # Reasoning/thinking content from LLM
                            reasoning_text = event.get("content", "")
                            if reasoning_text:
                                reasoning_was_inactive = reasoning_block_started_at is None
                                reasoning_block_started_at = append_reasoning_event(
                                    events,
                                    reasoning_text,
                                    reasoning_block_started_at,
                                )
                                pending_streaming_publish = True

                                # Publish reasoning while it is still streaming. Without
                                # this, the UI only sees the thinking block after a later
                                # final/commentary/tool update flushes task state.
                                now = utc_now()
                                if reasoning_was_inactive or (now - last_update).total_seconds() > 0.4:
                                    await emit_streaming_state()
                finally:
                    pending_streaming_flusher.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await pending_streaming_flusher
                    await _close_stream_handles(_stream_iter, _stream, task_id)

                # Task completed successfully - save final state
                if provider_error_code:
                    if provider_error_content and not full_response.strip():
                        full_response = provider_error_content
                        events.append({"type": "content", "channel": "final", "content": full_response})
                    if reasoning_block_started_at is not None:
                        finalize_reasoning_block(events, reasoning_block_started_at)
                        reasoning_block_started_at = None
                    if not partial_message_persisted and await _persist_partial_assistant_message(conversation_id, full_response, events):
                        partial_message_persisted = True
                    from ragtime.core.provider_errors import provider_error_message

                    warning = None
                    if provider_error_code == "payment_required" and provider_error_provider == "openrouter":
                        from ragtime.core.openrouter_credits import note_openrouter_payment_required

                        warning = note_openrouter_payment_required()
                    safe_message = provider_error_content or provider_error_message(provider_error_code)
                    await repository.update_chat_task_status(
                        task_id,
                        ChatTaskStatus.failed,
                        safe_message,
                        response_content=full_response or None,
                        termination_reason=provider_error_code,
                        outcome_summary={
                            "activity": activity_summary(tool_calls),
                            "warnings": [warning] if warning else [],
                        },
                    )
                    await task_event_bus.publish(
                        task_id,
                        {
                            "completed": True,
                            "status": "failed",
                            "error": safe_message,
                            "content": full_response,
                            **({"termination_reason": provider_error_code} if desktop else {}),
                        },
                    )
                    await task_event_bus.publish(
                        f"conversation:{conversation_id}",
                        {"event": "task_completed", "task_id": task_id, "status": "failed", "error": safe_message},
                    )
                    if usage_attempt_id:
                        await finalize_usage_attempt(
                            usage_attempt_id,
                            status="failed",
                            failure_reason=provider_error_code,
                            output_tokens=_estimate_output_tokens(full_response, events),
                        )
                    return

                if not full_response.strip():
                    synthesized_response = _synthesize_incomplete_response(
                        events,
                        tool_calls,
                        hit_max_iterations,
                    )

                    if synthesized_response:
                        full_response = synthesized_response
                        events.append(
                            {
                                "type": "content",
                                "channel": "final",
                                "content": full_response,
                            }
                        )
                        logger.warning(
                            "Background task %s ended without assistant text; synthesized fallback response (events=%d, tool_calls=%d, hit_max_iterations=%s)",
                            task_id,
                            len(events),
                            len(tool_calls),
                            hit_max_iterations,
                        )
                    else:
                        error_message = "Model stream ended without assistant text output"
                        logger.warning(
                            "Background task %s ended with no assistant text (events=%d, tool_calls=%d, hit_max_iterations=%s)",
                            task_id,
                            len(events),
                            len(tool_calls),
                            hit_max_iterations,
                        )
                        await repository.update_chat_task_status(
                            task_id,
                            ChatTaskStatus.failed,
                            error_message,
                        )
                        await task_event_bus.publish(
                            task_id,
                            {
                                "completed": True,
                                "status": "failed",
                                "error": error_message,
                            },
                        )
                        if usage_attempt_id:
                            await finalize_usage_attempt(
                                usage_attempt_id,
                                status="failed",
                                failure_reason=error_message,
                                output_tokens=_estimate_output_tokens(full_response, events),
                            )
                        return

                wrapped_error_detail = _extract_wrapped_processing_error(full_response)
                if wrapped_error_detail is not None:
                    if reasoning_block_started_at is not None:
                        finalize_reasoning_block(events, reasoning_block_started_at)
                        reasoning_block_started_at = None
                    if not partial_message_persisted and await _persist_partial_assistant_message(
                        conversation_id,
                        full_response,
                        events,
                    ):
                        partial_message_persisted = True
                    await repository.update_chat_task_status(
                        task_id,
                        ChatTaskStatus.interrupted,
                        wrapped_error_detail,
                    )
                    await task_event_bus.publish(
                        task_id,
                        {
                            "completed": True,
                            "status": "interrupted",
                            "error": wrapped_error_detail,
                            "content": full_response,
                            "events": events,
                        },
                    )
                    await task_event_bus.publish(
                        f"conversation:{conversation_id}",
                        {
                            "event": "task_completed",
                            "task_id": task_id,
                            "status": "interrupted",
                            "error": wrapped_error_detail,
                        },
                    )
                    logger.warning(
                        "Background task %s produced wrapped internal error; marking interrupted (%s)",
                        task_id,
                        wrapped_error_detail,
                    )
                    if usage_attempt_id:
                        await finalize_usage_attempt(
                            usage_attempt_id,
                            status="interrupted",
                            failure_reason=wrapped_error_detail,
                            output_tokens=_estimate_output_tokens(
                                full_response,
                                events,
                            ),
                        )
                    return

                if reasoning_block_started_at is not None:
                    finalize_reasoning_block(events, reasoning_block_started_at)
                    reasoning_block_started_at = None

                # Persist the assistant response before releasing the active task slot.
                # Branch mutations reject active conversations, so releasing that slot
                # first can otherwise let a branch switch move the final response.
                persisted_conv = await repository.add_message(
                    conversation_id,
                    "assistant",
                    full_response,
                    events=events if events else None,
                )
                if not persisted_conv:
                    raise RuntimeError("Failed to persist final assistant response")
                partial_message_persisted = True

                activity = activity_summary(tool_calls)
                termination_reason = required_action_termination(effective_execution_policy, activity, hit_max_iterations)
                warnings: list[str] = []
                if hit_max_iterations and not policy_requires_action(effective_execution_policy):
                    warnings.append("The run reached its iteration limit before a verified final completion.")
                if termination_reason is not None:
                    await repository.update_chat_task_status(
                        task_id,
                        ChatTaskStatus.interrupted,
                        termination_reason=termination_reason,
                        outcome_summary={"activity": activity, "warnings": warnings},
                        response_content=full_response,
                    )
                    await task_event_bus.publish(task_id, {"completed": True, "status": "interrupted", "content": full_response})
                    await task_event_bus.publish(
                        f"conversation:{conversation_id}",
                        {"event": "task_completed", "task_id": task_id, "status": "interrupted"},
                    )
                    await _link_assistant_snapshot(persisted_conv)
                    if usage_attempt_id:
                        await finalize_usage_attempt(
                            usage_attempt_id,
                            status="interrupted",
                            failure_reason=termination_reason,
                            output_tokens=_estimate_output_tokens(full_response, events),
                        )
                    return

                await repository.complete_chat_task(
                    task_id,
                    full_response,
                    events,
                    tool_calls,
                    hit_max_iterations,
                    current_version,
                    termination_reason="max_iterations" if hit_max_iterations else None,
                    outcome_summary={"activity": activity, "warnings": warnings},
                )

                try:
                    await repository.link_assistant_snapshot_tool_calls(
                        persisted_conv,
                        (getattr(persisted_conv, "workspace_id", None) if persisted_conv else None),
                    )
                except Exception as link_err:
                    logger.warning(f"Failed to link agent-created snapshot to assistant message: {link_err}")

                # Notify completion
                await task_event_bus.publish(
                    task_id,
                    {
                        "completed": True,
                        "status": "completed",
                        "content": full_response,
                        "events": events,
                    },
                )
                await task_event_bus.publish(
                    f"conversation:{conversation_id}",
                    {
                        "event": "task_completed",
                        "task_id": task_id,
                        "status": "completed",
                    },
                )

                logger.info(f"Background task {task_id} completed successfully")

                # Finalize usage attempt on success
                if usage_attempt_id:
                    await finalize_usage_attempt(
                        usage_attempt_id,
                        status="completed",
                        output_tokens=_estimate_output_tokens(full_response, events),
                    )
                _schedule_successful_completion_handler(conversation_id, self)

            except asyncio.CancelledError:
                # Save partial response before cancelling
                try:
                    if reasoning_block_started_at is not None:
                        finalize_reasoning_block(events, reasoning_block_started_at)
                        reasoning_block_started_at = None
                    if not partial_message_persisted and await _persist_partial_assistant_message(
                        conversation_id,
                        full_response,
                        events,
                    ):
                        partial_message_persisted = True
                        logger.info(
                            "Saved partial assistant message for task %s (%s)",
                            task_id,
                            "cancelled",
                        )

                    # If shutting down (hot-reload/restart), mark as interrupted
                    # so user sees "continue?" prompt. Otherwise mark as cancelled.
                    if self._shutdown:
                        await repository.update_chat_task_status(
                            task_id,
                            ChatTaskStatus.interrupted,
                            error_message=DEV_SERVER_INTERRUPT_MESSAGE,
                            response_content=full_response or None,
                            termination_reason="interrupted",
                            outcome_summary={"activity": activity_summary(tool_calls), "warnings": []},
                        )
                        await task_event_bus.publish(
                            task_id,
                            {
                                "completed": True,
                                "status": "interrupted",
                                "error": DEV_SERVER_INTERRUPT_MESSAGE,
                            },
                        )
                        logger.info(f"Task {task_id} interrupted by shutdown")
                        if usage_attempt_id:
                            await finalize_usage_attempt(
                                usage_attempt_id,
                                status="interrupted",
                                failure_reason="Server shutdown",
                                output_tokens=_estimate_output_tokens(full_response, events),
                            )
                    else:
                        await repository.update_chat_task_status(
                            task_id,
                            ChatTaskStatus.cancelled,
                            response_content=full_response or None,
                            termination_reason="cancelled",
                            outcome_summary={"activity": activity_summary(tool_calls), "warnings": []},
                        )
                        await task_event_bus.publish(task_id, {"completed": True, "status": "cancelled"})
                        if usage_attempt_id:
                            await finalize_usage_attempt(
                                usage_attempt_id,
                                status="cancelled",
                                output_tokens=_estimate_output_tokens(full_response, events),
                            )
                except Exception as db_err:
                    logger.warning(f"Task {task_id}: Could not update task status (database may be disconnected): {db_err}")
                raise
            except Exception as e:
                protection_error = e if isinstance(e, ContentProtectionError) else None
                is_protection_error = protection_error is not None
                detail: dict[str, str] | None = None
                if is_protection_error:
                    # Do not include classifier/provider exception text in logs,
                    # persisted state, or SSE.  A denied turn is terminal.
                    logger.warning("Background task %s stopped by content protection", task_id)
                elif not desktop:
                    logger.exception(f"Background task {task_id} failed")
                try:
                    if protection_error is not None:
                        full_response = ""
                        events.clear()
                        tool_calls.clear()
                        try:
                            await persist_chat_denial(conversation_id, protection_error, task_id=task_id or None)
                        except Exception:
                            logger.warning("Could not persist content-protection denial for task %s", task_id)
                    elif reasoning_block_started_at is not None:
                        finalize_reasoning_block(events, reasoning_block_started_at)
                        reasoning_block_started_at = None
                    if (
                        not is_protection_error
                        and not partial_message_persisted
                        and await _persist_partial_assistant_message(
                            conversation_id,
                            full_response,
                            events,
                        )
                    ):
                        partial_message_persisted = True
                        logger.info(
                            "Saved partial assistant message for task %s (%s)",
                            task_id,
                            "failed",
                        )
                    try:
                        from ragtime.core.provider_errors import classify_provider_error

                        termination_reason = classify_provider_error(e)
                    except ImportError:
                        termination_reason = None
                    warnings = []
                    error_message = str(e)
                    resolved_provider = _explicit_provider_from_model(getattr(conv, "model", None)) or normalize_provider_name(
                        (app_settings or {}).get("llm_provider", "")
                    )
                    generic_error = _generic_exception_error(e, resolved_provider)
                    if generic_error and not termination_reason:
                        termination_reason, error_message = generic_error
                    if desktop and not is_protection_error:
                        from ragtime import desktop_models  # inline-import: keep

                        termination_reason, error_message = desktop_models.safe_failure(e)
                        desktop_models.log_failure(e, termination_reason)
                    if protection_error is not None:
                        detail = protection_error.public_detail()
                        error_message = str(detail.get("message") or "This content is not available under your access profile.")
                        termination_reason = str(detail.get("code") or "content_protection")
                    if termination_reason == "payment_required":
                        from ragtime.core.provider_errors import provider_error_message

                        error_message = provider_error_message(termination_reason)
                        if resolved_provider == "openrouter":
                            from ragtime.core.openrouter_credits import note_openrouter_payment_required

                            warning = note_openrouter_payment_required()
                            if warning:
                                warnings.append(warning)
                    await repository.update_chat_task_status(
                        task_id,
                        ChatTaskStatus.failed,
                        error_message,
                        # Only classified provider failures get a termination reason;
                        # an unclassified platform error must not be blamed on the provider.
                        termination_reason=termination_reason,
                        outcome_summary={
                            **({"activity": activity_summary(tool_calls), "warnings": warnings} if not is_protection_error else {}),
                            **({"refusal": detail} if detail else {}),
                        },
                        response_content=error_message if detail else full_response or None,
                        clear_streaming_state=is_protection_error,
                    )
                    await task_event_bus.publish(
                        task_id,
                        {
                            "completed": True,
                            "status": "failed",
                            "error": error_message,
                            **({"termination_reason": termination_reason} if desktop and termination_reason and not detail else {}),
                            **(detail or {}),
                            **({"refusal": detail} if detail else {}),
                        },
                    )
                    await task_event_bus.publish(
                        f"conversation:{conversation_id}",
                        {
                            "event": "task_completed",
                            "task_id": task_id,
                            "status": "failed",
                            "error": error_message,
                            **(detail or {}),
                            **({"refusal": detail} if detail else {}),
                        },
                    )
                    if usage_attempt_id:
                        await finalize_usage_attempt(
                            usage_attempt_id,
                            status="failed",
                            failure_reason=termination_reason or "provider_error",
                            output_tokens=_estimate_output_tokens(full_response, events),
                        )
                except Exception as db_err:
                    logger.warning(f"Task {task_id}: Could not update task status (database may be disconnected): {db_err}")
            finally:
                if not desktop or self._running_tasks.get(task_id) is asyncio.current_task():
                    self._running_tasks.pop(task_id, None)
                self._subagent_children_by_parent_task.pop(task_id, None)

        # Create and track the task.
        #
        # Every background task is a fresh top-level agent run. When a parent
        # agent spawns subagents, `spawn_subagents` runs *inside* the parent's
        # `astream_events` context, so a plain `create_task` would copy the
        # parent's LangChain callback contextvar into the child. That routes the
        # child's streamed tokens and tool calls (including its
        # `submit_subagent_handoff`) back into the parent's own event stream and
        # `response_content`. Run the task in a context where the LangChain
        # runnable-config contextvar is cleared so each task streams in isolation.
        task_context = contextvars.copy_context()
        if _LC_CHILD_RUNNABLE_CONFIG_VAR is not None:
            task_context.run(_LC_CHILD_RUNNABLE_CONFIG_VAR.set, None)
        asyncio_task = asyncio.create_task(run_with_policy_context(), context=task_context)

        # We need to get task_id synchronously, so we'll use a placeholder
        # The actual task ID will be set inside the coroutine
        # For now, we return empty and the caller should poll for it
        if existing_task_id:
            self._running_tasks[existing_task_id] = asyncio_task
            if desktop:
                # Cancellation can happen before the coroutine's first instruction.
                def forget_worker(done: asyncio.Task[None]) -> None:
                    if self._running_tasks.get(existing_task_id) is done:
                        self._running_tasks.pop(existing_task_id, None)

                asyncio_task.add_done_callback(forget_worker)
            return existing_task_id
        else:
            # Return placeholder - caller should create task first
            return ""

    async def start_compaction_async(
        self,
        conversation_id: str,
        *,
        model: str,
        messages_to_summarize: list[ChatMessage],
        compaction_index: int,
        snapshot_message_count: int,
        snapshot_tail_message_id: Optional[str],
        snapshot_user_id: str,
        snapshot_parent_branch_id: Optional[str],
        caller_user_id: Optional[str] = None,
        replace_message_id: Optional[str] = None,
        replace_message_index: Optional[int] = None,
        desktop_view: Any = None,
    ) -> str:
        """Start conversation compaction as a linked background task."""
        task = await repository.create_chat_task_if_idle(conversation_id, COMPACTION_TASK_USER_MESSAGE)
        if task is None:
            raise RuntimeError("Conversation is busy")

        asyncio_task = asyncio.create_task(
            self._run_compaction_task(
                task.id,
                conversation_id,
                model=model,
                messages_to_summarize=list(messages_to_summarize),
                compaction_index=compaction_index,
                snapshot_message_count=snapshot_message_count,
                snapshot_tail_message_id=snapshot_tail_message_id,
                snapshot_user_id=snapshot_user_id,
                snapshot_parent_branch_id=snapshot_parent_branch_id,
                caller_user_id=caller_user_id,
                replace_message_id=replace_message_id,
                replace_message_index=replace_message_index,
                **({"desktop_view": desktop_view} if desktop_view is not None else {}),
            )
        )
        self._running_tasks[task.id] = asyncio_task
        return task.id

    async def _run_compaction_task(
        self,
        task_id: str,
        conversation_id: str,
        *,
        model: str,
        messages_to_summarize: list[ChatMessage],
        compaction_index: int,
        snapshot_message_count: int,
        snapshot_tail_message_id: Optional[str],
        snapshot_user_id: str,
        snapshot_parent_branch_id: Optional[str],
        caller_user_id: Optional[str] = None,
        replace_message_id: Optional[str] = None,
        replace_message_index: Optional[int] = None,
        desktop_view: Any = None,
    ) -> None:
        try:
            conv = await repository.get_conversation(conversation_id)
            protection_context = content_protection_context(user_id=caller_user_id, owner_user_id=getattr(conv, "user_id", None))
            surface: GenerationSurface = "userspace" if getattr(conv, "workspace_id", None) else "chat"
            await require_generation(caller_user_id, getattr(conv, "user_id", None), surface=surface)
            await authorize_history(messages_to_summarize, context=protection_context)
            started = await repository.update_chat_task_status(task_id, ChatTaskStatus.running)
            if desktop_launch() is not None and (not started or self._shutdown):
                return
            await task_event_bus.publish(
                f"conversation:{conversation_id}",
                {
                    "event": "task_started",
                    "task_id": task_id,
                    "conversation_id": conversation_id,
                    "task_kind": "compaction",
                },
            )

            with (
                generation_context(surface, caller_user_id, getattr(conv, "user_id", None)),
                bind_content_protection_context(protection_context),
            ):
                summary = await (desktop_view or rag).summarize_for_compaction(messages_to_summarize, model)
                await authorize_auxiliary(summary, context=protection_context, operation="compaction")
            compacted = await repository.compact_conversation(
                conversation_id,
                compaction_index,
                summary,
                expected_message_count=snapshot_message_count,
                expected_tail_message_id=snapshot_tail_message_id,
                expected_active_task_id=task_id,
                snapshot_branch_kind=None if (replace_message_id or replace_message_index is not None) else ConversationBranchKind.REPLAY,
                snapshot_user_id=snapshot_user_id,
                snapshot_parent_branch_id=snapshot_parent_branch_id,
                replace_message_id=replace_message_id,
                replace_message_index=replace_message_index,
            )
            if not compacted:
                latest = await repository.get_conversation(conversation_id)
                if latest and latest.active_task_id and latest.active_task_id != task_id:
                    raise RuntimeError("Conversation is currently processing")
                if latest:
                    latest_tail_anchor_index = next(
                        (idx for idx, message in enumerate(latest.messages) if message.message_id == snapshot_tail_message_id),
                        None,
                    )
                    if len(latest.messages) < snapshot_message_count or latest_tail_anchor_index != snapshot_message_count - 1:
                        raise RuntimeError("Conversation changed while compaction was running. Please compact again.")
                raise RuntimeError("Failed to store compaction marker")

            await repository.complete_chat_task(task_id, "", [], [])
            await task_event_bus.publish(
                task_id,
                {"completed": True, "status": "completed", "task_kind": "compaction"},
            )
            await task_event_bus.publish(
                f"conversation:{conversation_id}",
                {
                    "event": "task_completed",
                    "task_id": task_id,
                    "conversation_id": conversation_id,
                    "status": "completed",
                    "task_kind": "compaction",
                },
            )
        except asyncio.CancelledError:
            await repository.update_chat_task_status(task_id, ChatTaskStatus.cancelled)
            await task_event_bus.publish(
                task_id,
                {"completed": True, "status": "cancelled", "task_kind": "compaction"},
            )
            raise
        except Exception as e:
            public_detail = getattr(e, "public_detail", None)
            desktop_reason = None
            detail: dict[str, str] | None = None
            if callable(public_detail):
                logger.warning("Compaction task %s stopped by content protection", task_id)
                detail = cast(Callable[[], dict[str, str]], public_detail)()
                error_message = str(detail.get("message") or "This content is not available under your access profile.")
            elif desktop_launch() is not None:
                from ragtime import desktop_models  # inline-import: keep

                desktop_reason, error_message = desktop_models.safe_failure(e)
                desktop_models.log_failure(e, desktop_reason)
            else:
                error_message = str(e)
                logger.warning(f"Compaction task {task_id} failed: {e}")
            await repository.update_chat_task_status(
                task_id,
                ChatTaskStatus.failed,
                error_message,
                response_content=error_message if detail else None,
                termination_reason=str(detail.get("code") or "content_protection") if detail else desktop_reason,
                outcome_summary={"refusal": detail} if detail else None,
            )
            await task_event_bus.publish(
                task_id,
                {
                    "completed": True,
                    "status": "failed",
                    "error": error_message,
                    "task_kind": "compaction",
                    **({"termination_reason": desktop_reason} if desktop_reason else {}),
                    **(detail or {}),
                    **({"refusal": detail} if detail else {}),
                },
            )
            await task_event_bus.publish(
                f"conversation:{conversation_id}",
                {
                    "event": "task_completed",
                    "task_id": task_id,
                    "conversation_id": conversation_id,
                    "status": "failed",
                    "error": error_message,
                    "task_kind": "compaction",
                    **({"termination_reason": desktop_reason} if desktop_reason else {}),
                    **(detail or {}),
                    **({"refusal": detail} if detail else {}),
                },
            )
        finally:
            self._running_tasks.pop(task_id, None)

    async def start_task_async(
        self,
        conversation_id: str,
        user_message: str,
        blocked_tool_names: Optional[set[str]] = None,
        workspace_context: Optional[dict[str, Any]] = None,
        current_time_context: Optional[dict[str, Any]] = None,
        ui_theme_context: Optional[dict[str, Any]] = None,
        current_user_context: Optional[dict[str, Any]] = None,
        disabled_builtin_tool_ids: Optional[set[str]] = None,
        usage_attempt_id: Optional[str] = None,
        *,
        execution_policy: Optional[dict[str, Any]] = None,
        protection_surface: str = "chat",
    ) -> str:
        """
        Start a background task asynchronously.

        Creates the task record first, then starts processing.

        Args:
            conversation_id: The conversation ID
            user_message: The user's message to process
            usage_attempt_id: Optional usage tracking attempt ID

        Returns:
            The task ID
        """
        # A task row retains the submitted message, so authorize before it is
        # created even for non-route callers.
        conversation = await repository.get_conversation(conversation_id)
        await authorize_inbound(
            user_message,
            context=content_protection_context(
                user_id=str(current_user_context.get("user_id") or "").strip() if current_user_context else None,
                owner_user_id=getattr(conversation, "user_id", None),
                surface=protection_surface,
            ),
        )
        # Create the task record first
        task = await repository.create_chat_task(conversation_id, user_message, execution_policy=execution_policy)

        # Start processing in background
        self.start_task(
            conversation_id,
            user_message,
            task.id,
            blocked_tool_names=blocked_tool_names,
            workspace_context=workspace_context,
            current_time_context=current_time_context,
            ui_theme_context=ui_theme_context,
            current_user_context=current_user_context,
            disabled_builtin_tool_ids=disabled_builtin_tool_ids,
            usage_attempt_id=usage_attempt_id,
            execution_policy=execution_policy,
            protection_surface=protection_surface,
        )

        return task.id

    async def settle_desktop_dispatch(self, task_id: str) -> None:
        """Join only the worker for this returned claim before clearing its slot."""
        worker = self._running_tasks.get(task_id)
        if worker is not None:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            if self._running_tasks.get(task_id) is worker:
                self._running_tasks.pop(task_id, None)
        await repository.cancel_chat_task(task_id)

    def cancel_task(self, task_id: str) -> bool:
        """
        Cancel a running task.

        Args:
            task_id: The task ID to cancel

        Returns:
            True if task was found and cancelled
        """
        self.cancel_subagent_children(task_id)
        if task_id in self._running_tasks:
            task = self._running_tasks[task_id]
            if not task.done():
                task.cancel()
                return True
        return False

    def register_subagent_children(self, parent_task_id: str, child_task_ids: list[str]) -> None:
        if not parent_task_id or not child_task_ids:
            return
        self._subagent_children_by_parent_task.setdefault(parent_task_id, set()).update(task_id for task_id in child_task_ids if task_id)

    def cancel_subagent_children(self, parent_task_id: str) -> None:
        child_task_ids = self._subagent_children_by_parent_task.pop(parent_task_id, set())
        for child_task_id in child_task_ids:
            task = self._running_tasks.get(child_task_id)
            if task and not task.done():
                task.cancel()

    async def await_task(self, task_id: str) -> None:
        task = self._running_tasks.get(task_id)
        if task is None:
            return
        await task

    def is_task_running(self, task_id: str) -> bool:
        """Check if a task is currently running."""
        if task_id in self._running_tasks:
            return not self._running_tasks[task_id].done()
        return False


# Global service instance
background_task_service = BackgroundTaskService()
