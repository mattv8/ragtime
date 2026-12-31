"""Desktop-only provider discovery and model settings."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import ssl
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from copy import copy
from functools import cached_property
from ipaddress import ip_address
from typing import Any, TypeVar, cast
from urllib.parse import urlsplit

import anthropic
import httpx
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.utils._merge import merge_lists
from langchain_ollama import ChatOllama
from langchain_openai.chat_models.base import _create_usage_metadata_responses
from pydantic import BaseModel, Field

from ragtime.core import model_limits, openai_compatible
from ragtime.core.logging import get_logger
from ragtime.core.model_providers import LLM_PROVIDER_NAMES
from ragtime.core.openai_compatible_client import CompatibleChatOpenAI, _request_hook, compatible_chat_options
from ragtime.core.provider_errors import classify_provider_error

OPENAI_API_ROOT = "https://api.openai.com/v1"
ANTHROPIC_API_ROOT = "https://api.anthropic.com"
HOSTED = ("openai", "anthropic")
HOSTED_OUTPUT_TOKENS = 32000
_CATALOG_TIMEOUT = 2
_CATALOG_RETRY_SECONDS = 300
_catalog_retry_at = 0.0
_catalog_lock = asyncio.Lock()
selection_lock = asyncio.Lock()
logger = get_logger(__name__)
_NON_CHAT = re.compile(
    r"(?:^|[-.:/])(embeddings?|whisper|tts|transcribe|dall-e|image|moderation|realtime|audio|sora|babbage|davinci|instruct)(?:$|[-.:/])", re.I
)
_MAX_PAGES = 20
_ANTHROPIC_TTL = 300
_T = TypeVar("_T")


async def snapshot(rag: _T) -> _T:
    """Pin the published settings, client and executors for this operation."""
    if getattr(rag, "_desktop_snapshot", False) is True:
        return rag
    async with selection_lock:
        view = copy(rag)
        setattr(view, "_desktop_snapshot", True)
        return view


def output_limit_notice() -> ChatGenerationChunk:
    # A plain string would mutate the previous list chunk on each LangChain merge.
    text = "\n\nThe model reached its output limit. Ask it to continue or request a shorter reply."
    return _incomplete_notice(text)


def _interrupted() -> ChatGenerationChunk:
    return _incomplete_notice("\n\nThe reply was interrupted. Please try again.")


def _incomplete_notice(text: str) -> ChatGenerationChunk:
    return ChatGenerationChunk(message=AIMessageChunk(content=[{"type": "text", "text": text}], additional_kwargs={"desktop_incomplete": True}))


def _completion_mark() -> ChatGenerationChunk:
    return ChatGenerationChunk(message=AIMessageChunk(content="", additional_kwargs={"desktop_complete": True}))


def confirmed_complete(message: BaseMessage) -> bool:
    """Whether the whole streamed reply ended cleanly. A missing mark is never a confirmation."""
    return message.additional_kwargs.get("desktop_complete") is True


class _ContradictoryReply(Exception):
    """An event does not fit the reply before it, so no call in that reply can be trusted."""


class ProviderFailure(openai_compatible.CompatibleProviderError):
    """Only provider adapters may classify a transport exception as an AI failure."""

    def __init__(self, code: str, origin: str) -> None:
        self.origin = origin
        super().__init__(code, _CHAT_MESSAGES[code])


@contextmanager
def provider_call() -> Iterator[None]:
    try:
        yield
    except ProviderFailure:
        raise
    except Exception as exc:
        code = failure_code(exc)
        raise ProviderFailure(code, type(exc).__name__) from None


def _tool_chunk(chunk: ChatGenerationChunk) -> bool:
    # LangChain keeps calls it could not convert only in additional_kwargs, where the agent would still find them.
    if getattr(chunk.message, "tool_call_chunks", None) or chunk.message.additional_kwargs.get("tool_calls"):
        return True
    blocks = chunk.message.content
    return isinstance(blocks, list) and any(
        isinstance(block, dict) and block.get("type") in ("tool_use", "function_call", "input_json_delta") for block in blocks
    )


def _sendable(value: Any) -> bool:
    """Whether a value can be sent back as strict JSON. Overflowed numbers, NaN and lone surrogates cannot."""
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
    except (TypeError, ValueError, RecursionError):
        return False
    return True


def _sendable_message(chunk: ChatGenerationChunk) -> bool:
    """Whether the text, reasoning and IDs that go back beside a tool result can be sent."""
    message = chunk.message
    return _sendable([message.id, message.content, message.additional_kwargs])


def _sendable_object(raw: str) -> bool:
    try:
        value = json.loads(raw)
    except (TypeError, ValueError, RecursionError):
        return False
    return isinstance(value, dict) and _sendable(value)


def _complete_calls(pending: list[ChatGenerationChunk]) -> list[ChatGenerationChunk] | None:
    """Return chunks that carry only whole, checked calls. LangChain repairs partial JSON, so it must never see a fragment."""
    identities: dict[tuple[int, str], str] = {}
    started: set[Any] = set()
    assembled: list[Any] = []
    for chunk in pending:
        fragments = getattr(chunk.message, "tool_call_chunks", None)
        if not fragments:
            return None
        # Anthropic and Responses resend these blocks, so each call may start only once and its arguments must come from the fragments.
        for block in chunk.message.content:
            if isinstance(block, dict) and "name" in block:
                if block.get("index") in started or block.get("input"):
                    return None
                started.add(block.get("index"))
        parts = [dict(fragment) for fragment in fragments]
        for part in parts:
            index = part.get("index")
            for field in ("id", "name"):
                value = part.get(field)
                if index is None or not value:
                    continue
                if identities.setdefault((index, field), value) != value:
                    return None
                # Merging joins text, so a repeated ID or name must count only once.
                if any(call.get("index") == index and call.get(field) for call in assembled):
                    part[field] = None
            assembled = merge_lists(assembled, [part]) or []
    for call in assembled:
        raw = call.get("args")
        if not call.get("name") or (raw and not _sendable_object(raw)):
            return None
    # A result can only be matched to its call by a distinct ID.
    assigned = [call.get("id") for call in assembled]
    if not all(assigned) or len(set(assigned)) != len(assigned) or not _sendable(assembled):
        return None
    return [_with_calls(chunk, [] if position else assembled) for position, chunk in enumerate(pending)]


def _with_calls(chunk: ChatGenerationChunk, calls: list[Any]) -> ChatGenerationChunk:
    # LangChain would otherwise rebuild calls from the raw fragments that providers also keep here.
    extras = {key: value for key, value in chunk.message.additional_kwargs.items() if key != "tool_calls"}
    fields = {**dict(chunk.message), "additional_kwargs": extras, "tool_call_chunks": calls, "tool_calls": [], "invalid_tool_calls": []}
    message = AIMessageChunk(**fields)
    return chunk.model_copy(update={"message": message})


# Some compatible servers, and OpenAI with a forced tool, end a complete call with "stop".
_CALL_FINISHES = ("tool_calls", "tool_use", "stop")
_CLEAN_FINISHES = (*_CALL_FINISHES, "end_turn")


def refuse_other_choices(event: dict[str, Any], chunk: ChatGenerationChunk) -> None:
    """Only one choice is requested, and LangChain drops the index that would show a second one."""
    choices = event.get("choices") or (event.get("chunk") or {}).get("choices") or ()
    if len(choices) > 1 or any(choice.get("index") for choice in choices):
        chunk.generation_info = {**(chunk.generation_info or {}), "finish_reason": "other_choice"}


async def _ordered_blocks(stream: Any) -> AsyncIterator[Any]:
    """Refuse an Anthropic reply with a block event that is out of order. LangChain does not show when a block closed."""
    seen: set[int] = set()
    still_open: set[int] = set()
    async with stream:
        async for event in stream:
            if event.type == "content_block_start":
                if event.index in seen:
                    raise _ContradictoryReply
                seen.add(event.index)
                still_open.add(event.index)
            elif event.type in ("content_block_delta", "content_block_stop"):
                if event.index not in still_open:
                    raise _ContradictoryReply
                if event.type == "content_block_stop":
                    still_open.remove(event.index)
            elif event.type == "message_delta" and still_open:
                raise _ContradictoryReply
            yield event


def _carries_reply(chunk: ChatGenerationChunk) -> bool:
    return bool(chunk.message.content) or any(chunk.message.additional_kwargs.values())


def _reasoning_texts(value: Any, field: str = "") -> Iterator[tuple[str, str]]:
    """Yield each text with its field, so parallel copies of split text are never mixed."""
    if isinstance(value, str):
        yield field, value
    elif isinstance(value, dict):
        for name, item in value.items():
            yield from _reasoning_texts(item, name)
    elif isinstance(value, list):
        for item in value:
            yield from _reasoning_texts(item, field)


_REASONED_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def sendable_call(name: Any, arguments: Any) -> bool:
    return bool(name) and isinstance(arguments, dict) and _sendable([name, arguments])


def _reasoned_calls_are_sendable(reasoning: dict[str, str]) -> bool:
    """Hold calls written in reasoning text to the rule for structured calls."""
    for block in (block for text in reasoning.values() for block in _REASONED_CALL.findall(text)):
        try:
            call = json.loads(block)
        except RecursionError:
            return False
        except ValueError:  # The XML form, whose arguments are plain text.
            continue
        if isinstance(call, dict) and "name" in call and not sendable_call(call["name"], call.get("arguments", call.get("args", {}))):
            return False
    return True


async def guarded_stream(stream: AsyncIterator[ChatGenerationChunk]) -> AsyncIterator[ChatGenerationChunk]:
    """Do not let the agent parse even complete JSON until a successful tool stop."""
    pending: list[ChatGenerationChunk] = []
    finish = None
    sendable = True
    continued = False
    reasoning: dict[str, str] = {}
    with provider_call():
        try:
            async for chunk in stream:
                for field, text in _reasoning_texts([chunk.message.additional_kwargs, chunk.message.content]):
                    reasoning[field] = reasoning.get(field, "") + text
                sendable = sendable and _sendable_message(chunk)
                continued = continued or (finish is not None and _carries_reply(chunk))
                info = chunk.generation_info or {}
                reported = info.get("finish_reason") or chunk.message.response_metadata.get("stop_reason")
                if info.get("done"):
                    reported = info.get("done_reason") or "stop"
                # Nothing may add to a call after the reply was declared finished.
                if finish in _CALL_FINISHES and _tool_chunk(chunk):
                    finish = "late_call"
                # A later success marker must not hide that the reply was cut off or refused.
                if finish is None or finish in _CALL_FINISHES or (finish in _CLEAN_FINISHES and reported not in _CLEAN_FINISHES):
                    finish = reported or finish
                if _tool_chunk(chunk):
                    if isinstance(chunk.message.content, str) and chunk.message.content:
                        yield ChatGenerationChunk(message=AIMessageChunk(content=chunk.message.content))
                        chunk = chunk.model_copy(update={"message": chunk.message.model_copy(update={"content": ""})})
                    pending.append(chunk)
                else:
                    yield chunk
        except _ContradictoryReply:
            finish = None
    calls = _complete_calls(pending) if sendable and finish in _CALL_FINISHES else None
    if calls:
        for chunk in calls:
            yield chunk
    elif finish in ("length", "max_tokens"):
        yield output_limit_notice()
    elif pending or not finish:
        yield _interrupted()
    elif finish in _CLEAN_FINISHES and sendable and not continued and _reasoned_calls_are_sendable(reasoning):
        yield _completion_mark()
    elif any("<tool_call>" in text for text in reasoning.values()):
        yield _interrupted()


def _call_fields(item: Any) -> dict[str, str]:
    return {"id": item.id, "call_id": item.call_id, "name": item.name, "arguments": item.arguments}


def _is_complete(result: Any) -> bool:
    return getattr(result, "status", None) in (None, "completed")


class _ResponseCalls:
    """Check that start, delta and final events describe the same calls in order. LangChain drops the item IDs that show this."""

    def __init__(self) -> None:
        self._kinds: dict[int, str] = {}
        self._calls: dict[int, dict[str, str]] = {}
        self._final_arguments: set[int] = set()
        self._closed: set[int] = set()
        self._consistent = True

    def add(self, event: Any) -> None:
        if hasattr(event, "output_index"):
            self._consistent = self._consistent and self._fits(event)

    def _fits(self, event: Any) -> bool:
        index = event.output_index
        kind = getattr(getattr(event, "item", None), "type", "")
        if event.type == "response.output_item.added":
            if index in self._kinds:
                return False
            self._kinds[index] = kind
            if kind == "function_call":
                self._calls[index] = _call_fields(event.item)
            return kind != "custom_tool_call"
        updates_arguments = event.type.startswith("response.function_call_arguments.")
        if index not in self._calls:
            return not updates_arguments and kind not in ("function_call", "custom_tool_call")
        if index in self._closed:
            return False
        if event.type == "response.output_item.done":
            self._closed.add(index)
            return kind == "function_call" and _is_complete(event.item) and self._calls[index] == _call_fields(event.item)
        return updates_arguments and self._fits_arguments(event, self._calls[index])

    def _fits_arguments(self, event: Any, call: dict[str, str]) -> bool:
        if event.item_id != call["id"]:
            return False
        if event.type == "response.function_call_arguments.delta":
            call["arguments"] += event.delta
            return event.output_index not in self._final_arguments
        self._final_arguments.add(event.output_index)
        return event.arguments == call["arguments"] and (getattr(event, "name", None) or call["name"]) == call["name"]

    def confirmed_by(self, response: Any) -> bool:
        final = {index: item for index, item in enumerate(response.output) if item.type == "function_call"}
        distinct = len({call["id"] for call in self._calls.values()}) == len(self._calls)
        complete = all(_is_complete(result) for result in (response, *final.values()))
        return self._consistent and distinct and complete and self._calls == {index: _call_fields(item) for index, item in final.items()}


async def stream_responses(
    model: Any, messages: list[Any], stop: list[str] | None = None, run_manager: Any = None, **kwargs: Any
) -> AsyncIterator[ChatGenerationChunk]:
    """LangChain drops response.incomplete before it reaches chat callbacks."""
    from ragtime.rag.responses_stream import _StableChunkConverter  # inline-import: keep

    kwargs["stream"] = True
    payload = model._get_request_payload(messages, stop=stop, **kwargs)
    converter = _StableChunkConverter()
    has_reasoning = False
    pending: list[ChatGenerationChunk] = []
    checked = _ResponseCalls()
    calls: list[ChatGenerationChunk] | None = None
    sendable = True
    async with await model.root_async_client.responses.create(**payload) as response:
        async for event in response:
            chunk: ChatGenerationChunk | None
            if event.type in ("response.failed", "error"):
                error = event.response.error if event.type == "response.failed" else event
                code = {"invalid_api_key": "authentication", "insufficient_quota": "payment_required", "rate_limit_exceeded": "rate_limited"}.get(
                    str(getattr(error, "code", "")), "provider_error"
                )
                raise ProviderFailure(code, type(event).__name__)
            checked.add(event)
            if event.type == "response.completed":
                calls = _complete_calls(pending) if sendable and checked.confirmed_by(event.response) else None
            if event.type == "response.incomplete" or (event.type == "response.completed" and calls is None):
                limited = event.type == "response.incomplete" and getattr(event.response.incomplete_details, "reason", None) == "max_output_tokens"
                chunk = output_limit_notice() if limited else _interrupted()
                if usage := getattr(event.response, "usage", None):
                    cast(AIMessageChunk, chunk.message).usage_metadata = _create_usage_metadata_responses(usage.model_dump())
                yield chunk
                return
            else:
                chunk, reasoning = converter.convert(
                    event, schema=kwargs.get("response_format"), metadata={}, has_reasoning=has_reasoning, output_version=model.output_version
                )
                has_reasoning = has_reasoning or reasoning
            if event.type == "response.completed":
                for call in calls or ():
                    yield call
            if chunk:
                sendable = sendable and _sendable_message(chunk)
                if _tool_chunk(chunk):
                    pending.append(chunk)
                    continue
                if run_manager:
                    await run_manager.on_llm_new_token(chunk.text, chunk=chunk)
                yield chunk
            if event.type == "response.completed":
                if sendable:
                    yield _completion_mark()
                return
    yield _interrupted()


class DesktopCompatible(CompatibleChatOpenAI):
    def _convert_chunk_to_generation_chunk(self, chunk: dict, *args: Any, **kwargs: Any) -> ChatGenerationChunk | None:
        result = super()._convert_chunk_to_generation_chunk(chunk, *args, **kwargs)
        if result is not None:
            refuse_other_choices(chunk, result)
        return result

    async def _astream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        async for chunk in guarded_stream(super()._astream(*args, **kwargs)):
            yield chunk


class DesktopOllama(ChatOllama):
    client_kwargs: dict | None = Field(default_factory=lambda: {"trust_env": False})

    async def _aiterate_over_stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        async for chunk in guarded_stream(super()._aiterate_over_stream(*args, **kwargs)):
            yield chunk


class DesktopChatAnthropic(ChatAnthropic):
    """Keep the SDK's x-api-key and message body on the configured origin."""

    @cached_property
    def _client(self) -> anthropic.Client:
        return anthropic.Client(**self._client_params, http_client=httpx.Client(follow_redirects=False, trust_env=use_proxy(ANTHROPIC_API_ROOT)))

    @cached_property
    def _async_client(self) -> anthropic.AsyncClient:
        return anthropic.AsyncClient(**self._client_params, http_client=httpx.AsyncClient(follow_redirects=False, trust_env=use_proxy(ANTHROPIC_API_ROOT)))

    async def _astream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        async for chunk in guarded_stream(super()._astream(*args, **kwargs)):
            yield chunk

    async def _acreate(self, payload: dict) -> Any:
        reply = await super()._acreate(payload)
        return _ordered_blocks(reply) if payload.get("stream") else reply

    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        with provider_call():
            return await super()._agenerate(*args, **kwargs)


class ProviderModel(BaseModel):
    id: str
    name: str
    raw_name: str | None = Field(default=None, exclude=True)
    context_limit: int | None = None
    max_output_tokens: int | None = Field(default=None, exclude=True)
    provider: str | None = None
    group: str | None = None
    model_provider: str | None = None
    model_provider_label: str | None = None
    model_family: str | None = None
    display_name: str | None = None
    selector_label: str | None = None
    host_provider_label: str | None = None
    model_variant: str | None = None
    freshness_rank: int | None = None
    is_latest: bool = False


def enrich_provider_models(
    provider: str,
    models: list[ProviderModel],
    host_provider_name: str | None = None,
) -> list[ProviderModel]:
    from ragtime.indexer.routes import _mark_latest_models  # inline-import: keep

    enriched: list[ProviderModel] = []
    for row in models:
        presentation = model_limits.resolve_model_presentation(provider, row.id, row.raw_name, host_provider_name=host_provider_name)
        enriched.append(
            row.model_copy(
                update={
                    "name": presentation.friendly_name,
                    "provider": provider,
                    "group": presentation.group,
                    "model_provider": presentation.model_provider,
                    "model_provider_label": presentation.model_provider_label,
                    "model_family": presentation.model_family,
                    "display_name": presentation.display_name,
                    "selector_label": presentation.selector_label,
                    "host_provider_label": presentation.host_provider_label,
                    "model_variant": presentation.model_variant,
                    "freshness_rank": presentation.freshness_rank,
                    "is_latest": False,
                }
            )
        )
    _mark_latest_models(cast(Any, enriched), provider)
    return enriched


class ProviderModels(BaseModel):
    models: list[ProviderModel]
    needs_context_size: bool = False


def openai_address(url: str) -> bool:
    return (urlsplit(url).hostname or "").rstrip(".").lower() == "api.openai.com"


def canonical_openai_root(url: str) -> bool:
    return bool(re.fullmatch(r"(?i:https://api\.openai\.com)\.?(?::443)?/v1/?", url, flags=re.ASCII))


def use_proxy(root: str) -> bool:
    host = (urlsplit(root).hostname or "").rstrip(".")
    try:
        address = ip_address(host)
    except ValueError:
        return host != "localhost"
    mapped = getattr(address, "ipv4_mapped", None)
    return not (address.is_loopback or (mapped and mapped.is_loopback))


def chat_options(root: str, key: str) -> dict[str, Any]:
    if use_proxy(root):
        return compatible_chat_options(key)
    return {
        "api_key": key or "openai-compatible-keyless",
        "organization": "",
        "openai_proxy": None,
        "http_client": httpx.Client(trust_env=False, follow_redirects=False, event_hooks={"request": [_request_hook(keyless=not key)]}),
        "http_async_client": httpx.AsyncClient(
            trust_env=False, follow_redirects=False, event_hooks={"request": [_request_hook(keyless=not key, asynchronous=True)]}
        ),
    }


def _positive(value: Any) -> int | None:
    return value if type(value) is int and value > 0 else None


async def _catalog(*, refresh: bool = False) -> dict[str, Any]:
    global _catalog_retry_at
    async with _catalog_lock:
        if not refresh and time.monotonic() < _catalog_retry_at:
            return {}
        try:
            async with asyncio.timeout(_CATALOG_TIMEOUT):
                snapshot = await model_limits.get_models_dev_provider_snapshot("openai")
        except (TimeoutError, httpx.HTTPError):
            snapshot = None
        models = (snapshot or {}).get("models")
        if isinstance(models, dict) and models:
            _catalog_retry_at = 0
            return models
        _catalog_retry_at = time.monotonic() + _CATALOG_RETRY_SECONDS
        return {}


async def supports_images(model: str) -> bool:
    row = (await _catalog()).get(model, {})
    return "image" in ((row.get("modalities") or {}).get("input") or [])


def _safe_raw_name(value: Any) -> str | None:
    """Keep only non-blank string names; numeric or null upstream names fall back to the model id."""
    if not isinstance(value, str):
        return None
    return value.strip() or None


def _openai_model(model: str, row: dict[str, Any]) -> ProviderModel:
    limits = row.get("limit") or {}
    raw_name = _safe_raw_name(row.get("name"))
    name = model_limits.resolve_model_presentation("openai", model, raw_name).friendly_name
    return ProviderModel(
        id=model, name=name, raw_name=raw_name, context_limit=_positive(limits.get("context")), max_output_tokens=_positive(limits.get("output"))
    )


def _chat_model(model: str, row: dict[str, Any]) -> bool:
    if model.startswith("ft:"):
        return True
    outputs = (row.get("modalities") or {}).get("output")
    if outputs:
        return "text" in outputs and "embeddings" not in outputs and "embedding" not in outputs
    return not _NON_CHAT.search(model)


async def _pages(root: str, headers: dict[str, str], cursor: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    params: dict[str, str] = {}
    async with httpx.AsyncClient(timeout=10, trust_env=use_proxy(root), follow_redirects=False) as client:
        for _ in range(_MAX_PAGES):
            response = await client.get(f"{root}/models", headers=headers, params=params)
            response.raise_for_status()
            page = response.json()
            data = page["data"]
            if not isinstance(data, list):
                raise ValueError("Invalid model list")
            rows.extend(data)
            if not page.get("has_more"):
                return rows
            last = page.get("last_id") or data[-1]["id"]
            if not last or last == params.get(cursor):
                break
            params[cursor] = last
    raise ValueError("Incomplete model list")


_anthropic_cache: tuple[str, float, list[ProviderModel]] | None = None
_compatible_cache: tuple[str, float, list[ProviderModel]] | None = None
_OLLAMA_CACHE_MAX_ENTRIES = 64
_ollama_cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}


async def ollama_details(url: str, model: str, *, refresh: bool = False, client: httpx.AsyncClient | None = None) -> dict[str, Any]:
    key = (url, model)
    cached = _ollama_cache.get(key)
    if not refresh and cached and cached[0] > time.monotonic():
        return cached[1]
    with provider_call():
        if client is None:
            async with httpx.AsyncClient(timeout=5, trust_env=False) as owned_client:
                response = await owned_client.post(f"{url}/api/show", json={"name": model})
        else:
            response = await client.post(f"{url}/api/show", json={"name": model})
        response.raise_for_status()
        details = response.json()
    now = time.monotonic()
    for stale_key in [k for k, (expires, _) in _ollama_cache.items() if expires <= now]:
        del _ollama_cache[stale_key]
    _ollama_cache.pop(key, None)
    if len(_ollama_cache) >= _OLLAMA_CACHE_MAX_ENTRIES:
        del _ollama_cache[next(iter(_ollama_cache))]
    _ollama_cache[key] = (now + 300, details)
    return details


async def ollama_context(url: str, model: str, *, refresh: bool = False, client: httpx.AsyncClient | None = None) -> int | None:
    from ragtime.core.ollama import extract_effective_context_length  # inline-import: keep

    return extract_effective_context_length(await ollama_details(url, model, refresh=refresh, client=client))


async def _compatible_models(url: str, key: str, *, refresh: bool = False) -> list[ProviderModel]:
    global _compatible_cache
    identity = hashlib.sha256(f"{url}\0{key}".encode()).hexdigest()
    if not refresh and _compatible_cache and _compatible_cache[0] == identity and _compatible_cache[1] > time.monotonic():
        return _compatible_cache[2]
    if use_proxy(url):
        live = await openai_compatible.list_models(url, api_key=key, force_refresh=True)
        rows = [
            ProviderModel(
                id=row.id,
                name=model_limits.resolve_model_presentation("openai_compatible", row.id, row.name).friendly_name,
                raw_name=_safe_raw_name(row.name),
                context_limit=row.context_limit,
                max_output_tokens=row.max_output_tokens,
            )
            for row in live
        ]
    else:
        # Shared discovery inherits HTTP(S)_PROXY; local requests must never do so.
        rows = []
        async with httpx.AsyncClient(timeout=10, trust_env=False, follow_redirects=False) as client:
            response = await client.get(f"{url}/models", headers={"Authorization": f"Bearer {key}"} if key else {})
            response.raise_for_status()
            payload = response.json()
        data = payload.get("data") if isinstance(payload, dict) else payload
        if not isinstance(data, list):
            raise ValueError("Invalid model list")
        for item in data:
            if not isinstance(item, dict) or not item.get("id") or openai_compatible._is_explicitly_non_chat(item):
                continue
            context, output = openai_compatible._live_limits(item)
            context = context or openai_compatible._positive_int(openai_compatible._nested(item, "meta").get("n_ctx"))
            raw_name = _safe_raw_name(item.get("display_name")) or _safe_raw_name(item.get("name"))
            rows.append(
                ProviderModel(
                    id=item["id"],
                    name=model_limits.resolve_model_presentation("openai_compatible", item["id"], raw_name).friendly_name,
                    raw_name=raw_name,
                    context_limit=context,
                    max_output_tokens=output,
                )
            )
    _compatible_cache = identity, time.monotonic() + 300, rows
    return rows


async def compatible_model(settings: dict[str, Any], model: str) -> ProviderModel:
    root = settings.get("openai_compatible_base_url") or ""
    if not root or openai_address(root):
        raise ProviderFailure("authentication", "MissingProviderSettings")
    with provider_call():
        rows = await _compatible_models(root, settings.get("openai_compatible_api_key") or "")
    for row in rows:
        if row.id == model:
            saved = (settings.get("openai_compatible_model_limits") or {}).get(model, {})
            if not isinstance(saved, dict):
                saved = saved.model_dump()
            return row.model_copy(
                update={
                    "context_limit": row.context_limit or saved.get("context_limit"),
                    "max_output_tokens": row.max_output_tokens or saved.get("max_output_tokens"),
                }
            )
    raise openai_compatible.CompatibleProviderError("model_not_found", "Select a listed model in Settings > AI Models.")


async def _anthropic_models(key: str, *, refresh: bool = False) -> list[ProviderModel]:
    global _anthropic_cache
    identity = hashlib.sha256(f"{ANTHROPIC_API_ROOT}\0{key}".encode()).hexdigest()
    if not refresh and _anthropic_cache and _anthropic_cache[0] == identity and _anthropic_cache[1] > time.monotonic():
        return _anthropic_cache[2]
    rows = await _pages(f"{ANTHROPIC_API_ROOT}/v1", {"x-api-key": key, "anthropic-version": "2023-06-01"}, "after_id")
    models = [_anthropic_model(row) for row in rows if row.get("lifecycle") != "retired"]
    _anthropic_cache = identity, time.monotonic() + _ANTHROPIC_TTL, models
    return models


def _anthropic_model(row: dict[str, Any]) -> ProviderModel:
    raw_name = _safe_raw_name(row.get("display_name")) or _safe_raw_name(row.get("name"))
    return ProviderModel(
        id=row["id"],
        name=model_limits.resolve_model_presentation("anthropic", row["id"], raw_name).friendly_name,
        raw_name=raw_name,
        context_limit=_positive(row.get("max_input_tokens")),
        max_output_tokens=_positive(row.get("max_tokens")),
    )


class _UnconfiguredSettings:
    """Stand-in when no settings are supplied: every field reads as empty, so the supplied arguments decide."""

    def __getattr__(self, name: str) -> str:
        if name.startswith("__"):
            raise AttributeError(name)
        return ""


def _provider_model(row: Any, provider: str | None = None) -> ProviderModel | None:
    model_id = str(getattr(row, "id", "") or "").strip()
    if not model_id:
        return None
    raw_name = _safe_raw_name(getattr(row, "name", None)) or model_id
    name = model_limits.resolve_model_presentation(provider, model_id, raw_name).friendly_name if provider else raw_name
    return ProviderModel(
        id=model_id,
        name=name,
        raw_name=raw_name,
        context_limit=_positive(getattr(row, "context_limit", None)),
        max_output_tokens=_positive(getattr(row, "max_output_tokens", None)),
    )


async def _family_models(provider: str, url: str, key: str, *, settings: Any) -> ProviderModels:
    from ragtime.indexer.routes import _fetch_llm_models_for_provider  # inline-import: keep

    response = await _fetch_llm_models_for_provider(
        provider,
        settings=cast(Any, settings if settings is not None else _UnconfiguredSettings()),
        api_key=key,
        base_url=url,
        force_refresh=True,
    )
    if response is None or not response.success:
        raise openai_compatible.CompatibleProviderError("unavailable", "Could not load models for this provider. Check the connection and settings.")
    models = [model for model in (_provider_model(row, provider=provider) for row in response.models) if model is not None]
    return ProviderModels(models=models, needs_context_size=any(not model.context_limit for model in models))


def _is_empty_model_list(payload: Any) -> bool:
    if isinstance(payload, list):
        return not payload
    return isinstance(payload, dict) and "error" not in payload and any(payload.get(field) == [] for field in ("data", "models"))


def _unavailable_models_error() -> openai_compatible.CompatibleProviderError:
    return openai_compatible.CompatibleProviderError("unavailable", "Could not load models for this provider. Check the connection and settings.")


async def _local_family_models(provider: str, url: str, key: str) -> ProviderModels:
    from ragtime.core import llama_cpp, lmstudio, omlx  # inline-import: keep

    base = url.rstrip("/").removesuffix("/v1")
    headers = {"Authorization": f"Bearer {key}"} if key and provider != "llama_cpp" else {}
    endpoints = {
        "llama_cpp": ("/v1/models", "/models"),
        "lmstudio": ("/api/v1/models", "/api/v0/models"),
        "omlx": ("/v1/models/status", "/v1/models"),
    }[provider]
    async with httpx.AsyncClient(timeout=10, trust_env=False, follow_redirects=False) as client:
        context = llama_cpp.extract_props_context(await llama_cpp.fetch_props(base, client)) if provider == "llama_cpp" else None
        rows: list[dict[str, Any]] = []
        last_error: Exception | None = None
        for endpoint in endpoints:
            try:
                response = await client.get(f"{base}{endpoint}", headers=headers)
                if response.status_code == 404:
                    continue
                response.raise_for_status()
                payload = response.json()
                if _is_empty_model_list(payload):
                    # oMLX status may be empty while /v1/models still lists models, so only its final endpoint is authoritative.
                    if provider != "omlx" or endpoint == endpoints[-1]:
                        return ProviderModels(models=[])
                    continue
                rows = (llama_cpp._extract_rows if provider == "llama_cpp" else lmstudio._extract_rows if provider == "lmstudio" else omlx._extract_rows)(
                    payload
                )
                if rows:
                    break
            except Exception as exc:
                last_error = exc
                if provider == "omlx":
                    raise
    if not rows:
        if last_error is not None:
            raise last_error
        raise _unavailable_models_error()
    parsed: list[llama_cpp.LlamaCppModelInfo | lmstudio.LmStudioModelInfo | omlx.OmlxModelInfo]
    if provider == "llama_cpp":
        llama_models = [
            llama_cpp.LlamaCppModelInfo(
                id=str(row.get("id") or row.get("name") or row.get("model") or "").strip(),
                name=str(row.get("name") or row.get("id") or row.get("model") or ""),
                context_limit=context or llama_cpp.extract_model_context(row),
            )
            for row in rows
        ]
        llama_models = [model for model in llama_models if model.id]
        identified = bool(llama_models)
        parsed = list(llama_models)
    elif provider == "lmstudio":
        lmstudio_models = [lm_model for row in rows if (lm_model := lmstudio.parse_model_row(row))]
        identified = bool(lmstudio_models)
        parsed = [item for item in lmstudio_models if item.model_type in lmstudio.CHAT_MODEL_TYPES]
    else:
        parser = omlx._parse_status_model_row if endpoint.endswith("/status") else omlx._parse_model_row
        omlx_models = [omlx_model for row in rows if (omlx_model := parser(row))]
        identified = bool(omlx_models)
        typed = [item for item in omlx_models if omlx._is_chat_model(item)]
        parsed = [*typed] if typed else [item for item in omlx_models if not omlx._is_embedding_model(item)]
    if not identified:
        # Rows arrived but none carried a model id (e.g. an error object): never treat that as an empty catalog.
        raise _unavailable_models_error()
    # Identified models that capability filtering removed (e.g. embedding-only) are a valid empty chat catalog.
    models = [result for row in parsed if (result := _provider_model(row, provider=provider)) is not None]
    return ProviderModels(models=models, needs_context_size=any(not model.context_limit for model in models))


async def discover(provider: str, url: str, key: str, *, settings: Any = None) -> ProviderModels:
    if provider == "ollama":
        async with httpx.AsyncClient(trust_env=False, timeout=10) as client:
            response = await client.get(f"{url}/api/tags")
            response.raise_for_status()
            local = response.json()["models"]
        return ProviderModels(
            models=[
                ProviderModel(id=row["name"], name=model_limits.resolve_model_presentation("ollama", row["name"]).friendly_name, raw_name=row["name"])
                for row in local
                if row.get("name")
            ]
        )
    if provider == "openai_compatible":
        return ProviderModels(models=await _compatible_models(url, key, refresh=True), needs_context_size=True)
    if provider == "anthropic":
        return ProviderModels(models=await _anthropic_models(key, refresh=True))
    if provider in {"llama_cpp", "lmstudio", "omlx"} and not use_proxy(url):
        return await _local_family_models(provider, url, key)
    if provider != "openai" and provider in LLM_PROVIDER_NAMES:
        return await _family_models(provider, url, key, settings=settings)
    rows = await _pages(OPENAI_API_ROOT, {"Authorization": f"Bearer {key}"}, "after")
    catalog = await _catalog(refresh=True)
    models = [_openai_model(row["id"], catalog.get(row["id"], {})) for row in rows if _chat_model(row["id"], catalog.get(row["id"], {}))]
    return ProviderModels(models=models, needs_context_size=not catalog or any(not model.context_limit for model in models))


async def hosted_limits(settings: dict[str, Any], provider: str, model: str) -> ProviderModel:
    if provider == "anthropic":
        key = settings.get("anthropic_api_key")
        if key:
            try:
                models = await _anthropic_models(key)
            except (httpx.HTTPError, KeyError, ValueError, TypeError, IndexError) as exc:
                raise openai_compatible.CompatibleProviderError("unavailable", "Could not verify Anthropic limits.") from exc
            for row in models:
                if row.id == model:
                    return row
        return ProviderModel(id=model, name=model)
    return _openai_limits(settings, model, (await _catalog()).get(model, {}))


def _openai_limits(settings: dict[str, Any], model: str, row: dict[str, Any]) -> ProviderModel:
    info = _openai_model(model, row)
    if "_desktop_verified_models" in settings:
        info.context_limit = info.context_limit or _positive((settings["_desktop_verified_models"] or {}).get(f"openai::{model}"))
        return info
    saved = (settings.get("openai_compatible_model_limits") or {}).get(model, {})
    info.context_limit = info.context_limit or _positive(saved.get("context_limit"))
    info.max_output_tokens = info.max_output_tokens or _positive(saved.get("max_output_tokens"))
    return info


async def openai_options(settings: dict[str, Any], model: str, max_tokens: int) -> dict[str, Any]:
    row = (await _catalog()).get(model, {})
    limits = _openai_limits(settings, model, row)
    options: dict[str, Any] = {"base_url": OPENAI_API_ROOT, "temperature": None}
    if limits.max_output_tokens:
        options["max_tokens"] = min(max_tokens, limits.max_output_tokens, HOSTED_OUTPUT_TOKENS)
    if row.get("reasoning") is False:
        return {**options, "temperature": 0, "use_responses_api": False}
    options.update(use_responses_api=True, output_version="responses/v1")
    if "max_tokens" in options:
        options["max_tokens"] = max(16, options["max_tokens"])
    if row.get("reasoning") is True:
        reasoning = {"summary": "auto"}
        efforts = row.get("reasoning_effort") or row.get("reasoning_efforts")
        if efforts is True or isinstance(efforts, list) and "high" in efforts:
            reasoning["effort"] = "high"
        options["reasoning"] = reasoning
    return options


def failure_code(error: BaseException) -> str:
    if isinstance(error, openai_compatible.CompatibleProviderError) and error.__cause__:
        error = error.__cause__
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None) or getattr(error, "status_code", None)
    if status in (401, 403):
        return "authentication"
    try:
        if classify_provider_error(error):
            return "payment_required"
        payload = response.json() if response is not None else getattr(error, "body", None)
    except httpx.StreamError:  # An error inside a stream leaves the response unread; the SDK keeps that event.
        payload = getattr(error, "body", None)
    except ValueError:
        payload = None
    detail = payload.get("error", payload) if isinstance(payload, dict) else None
    if isinstance(detail, dict):
        if detail.get("code") == "invalid_api_key":
            return "authentication"
        if (
            detail.get("code") in ("insufficient_quota", "billing_error")
            or detail.get("type") in ("insufficient_quota", "billing_error")
            or "credit balance is too low" in str(detail.get("message", "")).lower()
        ):
            return "payment_required"
    if status == 429:
        return "rate_limited"
    if (
        status == 408
        or isinstance(error, (httpx.TransportError, TimeoutError, ConnectionError, ssl.SSLError))
        or isinstance(error.__cause__, httpx.TransportError)
    ):
        return "unavailable"
    return "provider_error"


_CHAT_MESSAGES = {
    "authentication": "Check your key in Settings > AI Models.",
    "payment_required": "Check your AI provider's available credit.",
    "rate_limited": "The AI provider is rate limited. Try again shortly.",
    "unavailable": "Check your connection and Settings > AI Models.",
    "provider_error": "The AI provider had a problem. Try again shortly.",
}


def chat_failure(error: BaseException) -> tuple[str, str] | None:
    if isinstance(error, openai_compatible.CompatibleProviderError):
        code = failure_code(error) if error.__cause__ else error.code
        return code, _CHAT_MESSAGES.get(code, "Check the model in Settings > AI Models.")
    return None


def safe_failure(error: BaseException) -> tuple[str, str]:
    return chat_failure(error) or ("provider_error", "The request could not be completed. Please try again.")


def log_failure(error: BaseException, code: str) -> None:
    logger.warning("Desktop chat failed (%s, %s)", error.origin if isinstance(error, ProviderFailure) else type(error).__name__, code)
