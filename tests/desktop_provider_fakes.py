"""Loopback-only hosted provider wire fixtures. No SDK mocks."""

import asyncio
import copy
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import patch

from ragtime.core import model_limits

KEY = "synthetic-wire-secret"
CLASSIC = "gpt-4.1"
REASONING = "gpt-6.3-astra"
CLAUDE = "claude-fixture"
THINKING = {"type": "thinking", "thinking": "private reasoning", "signature": "signed-original"}
MODELS = {
    CLASSIC: {"reasoning": False, "limit": {"context": 64000, "output": 512}},
    REASONING: {"reasoning": True, "reasoning_effort": ["low", "high"], "limit": {"context": 128000, "output": 1024}},
    "not-chat": {"modalities": {"output": ["embedding"]}},
}
NON_CHAT = (
    "text-embedding-3",
    "whisper-1",
    "tts-1",
    "gpt-transcribe",
    "dall-e-3",
    "gpt-image-1",
    "omni-moderation",
    "realtime",
    "audio",
    "sora",
    "babbage",
    "davinci",
    "gpt-instruct",
)
Row = dict[str, Any]


def _argument_events(path: str, arguments: list[str], finish: str, chat_ids: list[str] | None, call_style: str) -> Iterator[Row]:
    """Emit parallel calls one character per event, without repairing the raw JSON."""
    stray = "\ud800" if call_style == "surrogate text" else ""
    if path == "/v1/messages":
        for event in _messages(True, ""):
            if event.get("index") == 1:
                break
            yield event
        yield {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}
        yield {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "kept" + stray}}
        yield {"type": "content_block_stop", "index": 1}
        for index, raw in enumerate(arguments, start=2):
            prefilled = call_style == "prefilled"
            block = {"type": "tool_use", "id": f"call_{index - 1}", "name": "lookup", "input": json.loads(raw) if prefilled else {}}
            if call_style == "surrogate":
                block["id"] += "\ud800"
            for _ in range(2 if call_style == "repeated" else 1):
                yield {"type": "content_block_start", "index": index, "content_block": block}
            for char in "" if prefilled else raw:
                yield {"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": char}}
            yield {"type": "content_block_stop", "index": index}
        for reason in ("max_tokens", "tool_use") if call_style == "cut off" else ("tool_use",):
            yield {"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": None}, "usage": {"output_tokens": 5}}
        yield {"type": "message_stop"}
    elif path == "/v1/responses":
        for event in _responses(REASONING, False, ""):
            if event["type"] == "response.completed":
                break
            yield event
        response = event["response"]
        if stray:
            yield {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "item_id": "msg_1", "delta": stray}
        if "reasoning" in call_style:
            index = len(arguments) + 1
            yield {"type": "response.output_item.added", "output_index": index, "item": {"type": "reasoning", "id": "rs_1", "summary": []}}
            place = {"output_index": index, "item_id": "rs_1", "summary_index": 0}
            yield {"type": "response.reasoning_summary_part.added", **place, "part": {"type": "summary_text", "text": ""}}
            yield {"type": "response.reasoning_summary_text.delta", **place, "delta": "why\ud800" if call_style == "surrogate reasoning" else "why"}
        for index, raw in enumerate(arguments, start=1):
            item = {"type": "function_call", "id": f"fc_{index}", "call_id": f"call_{index}", "name": "lookup", "arguments": "", "status": "in_progress"}
            if call_style == "shared item":
                item["id"] = "fc_1"
            elif call_style == "surrogate":
                item["id"] += "\ud800"
            elif call_style == "unnamed start":
                yield {"type": "response.output_item.added", "output_index": index, "item": {**item, "name": ""}}
            for _ in range(2 if call_style == "repeated" else 1):
                yield {"type": "response.output_item.added", "output_index": index, "item": dict(item)}
            delta_item = f"fc_{len(arguments) + 1 - index}" if call_style == "swapped items" else item["id"]
            for char in raw:
                yield {"type": "response.function_call_arguments.delta", "output_index": index, "item_id": delta_item, "delta": char}
            done = {"type": "response.function_call_arguments.done", "output_index": index, "item_id": item["id"], "arguments": raw}
            yield {**done, "name": "other"} if call_style == "renamed" else done
            item.update(arguments='{"value":"other"}' if call_style == "different final" else raw, status="completed")
            response["output"].append({**item, "status": "incomplete"} if call_style == "incomplete item" else item)
            yield {"type": "response.output_item.done", "output_index": index, "item": dict(item)}
        if call_style == "moved":
            response["output"].insert(1, {"type": "reasoning", "id": "rs_1", "summary": []})
        if call_style == "incomplete response":
            response["status"] = "incomplete"
        yield {"type": "response.completed", "response": response}
        if call_style == "trailing events":
            yield {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "item_id": "msg_1", "delta": "\ud800"}
            yield {"type": "response.completed", "response": response}
    else:
        template = next(_chat(CLASSIC, False, ""))
        yield template
        if stray:
            yield {**template, "choices": [{"index": 0, "delta": {"content": stray}, "finish_reason": None}]}
        identifiers = chat_ids or [f"call_{index + 1}" for index in range(len(arguments))]
        batches: list[list[Row]] = [
            [{"index": index, "id": identifiers[index], "type": "function", "function": {"name": "lookup", "arguments": ""}}] for index in range(len(arguments))
        ]
        for offset in range(max(map(len, arguments))):
            batches.append([{"index": index, "function": {"arguments": raw[offset]}} for index, raw in enumerate(arguments) if offset < len(raw)])
        if call_style:
            for call in (call for batch in batches[len(arguments) :] for call in batch if call["index"] == 0):
                call["id"] = identifiers[0]
                call["function"]["name"] = "lookup"
        if call_style == "bundled":
            batches = [[call for batch in batches for call in batch]]
        for calls in batches:
            yield {**template, "choices": [{"index": 0, "delta": {"tool_calls": calls}, "finish_reason": None}]}
        for reason in ("length", finish) if call_style == "cut off" else (finish,):
            yield {**template, "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}


def _out_of_order(events: Iterator[Row], style: str) -> list[Row]:
    """Move or contradict the event that completes the last call's arguments."""
    rows = copy.deepcopy(list(events))
    last = max(
        position
        for position, row in enumerate(rows)
        if row.get("type") == "response.function_call_arguments.delta"
        or row.get("delta", {})
        and row["type"] == "content_block_delta"
        and row["delta"]["type"] == "input_json_delta"
        or row.get("choices")
        and row["choices"][0]["delta"].get("tool_calls")
    )
    if style == "after success":
        rows.insert(len(rows) - (rows[-1].get("type") == "message_stop"), rows.pop(last))
    elif style == "after block":
        rows.insert(last + 1, rows.pop(last))
    elif style == "second choice":
        rows[last]["choices"][0]["index"] = 1
    elif style == "without index":
        for call in rows[last]["choices"][0]["delta"]["tool_calls"]:
            del call["index"]
    elif style == "changed item":
        rows[last + 2]["item"] = {"type": "message", "id": "msg_2", "role": "assistant", "content": [], "status": "completed"}
    elif style in ("after arguments", "after item"):
        closing = rows[last + 1 : last + 3] if style == "after item" else rows[last + 1 : last + 2]
        for row in closing:
            target = row.get("item", row)
            target["arguments"] = target["arguments"][:-1]
        rows.insert(last + len(closing), rows.pop(last))
    return rows


_OUT_OF_ORDER = ("after success", "after block", "second choice", "without index", "changed item", "after arguments", "after item")


def _chat(model: str, tool: bool, limit: str) -> Iterator[Row]:
    call = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{" if limit == "arguments" else "{}"}}
    deltas: list[Row] = [{"tool_calls": [call]}] if tool else [{"content": "first"}, {"content": " second"}]
    if tool and limit:
        deltas = [{"content": "visible", "tool_calls": [call]}]
    if limit == "empty":
        deltas = [{"role": "assistant", "content": ""}]
    for delta in deltas + [{}]:
        if not delta and limit == "disconnected":
            return
        choice = {
            "index": 0,
            "delta": delta,
            "finish_reason": None if delta else "stop" if limit == "stop" else "length" if limit else "tool_calls" if tool else "stop",
        }
        yield {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": model, "choices": [choice]}


def _responses(model: str, tool: bool, limit: str) -> Iterator[Row]:
    response = {
        "id": "resp_1",
        "object": "response",
        "model": model,
        "created_at": 1,
        "status": "in_progress",
        "output": [],
        "tools": [],
        "parallel_tool_calls": False,
        "tool_choice": "auto",
    }
    yield {"type": "response.created", "response": response}
    if limit == "empty":
        yield {"type": "response.incomplete", "response": {**response, "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}}
        return
    item: Row = (
        {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "lookup", "arguments": ""}
        if tool
        else {"type": "message", "id": "msg_1", "role": "assistant", "content": []}
    )
    yield {"type": "response.output_item.added", "output_index": 0, "item": {**item, "status": "in_progress"}}
    indices = {"item_id": item["id"], "output_index": 0}
    if tool:
        item["arguments"] = "{" if limit == "arguments" else "{}"
        yield {"type": "response.function_call_arguments.delta", **indices, "delta": item["arguments"]}
        if limit != "arguments":
            yield {"type": "response.function_call_arguments.done", **indices, "arguments": "{}"}
    else:
        indices["content_index"] = 0
        part = {"type": "output_text", "annotations": [], "text": ""}
        yield {"type": "response.content_part.added", **indices, "part": part}
        for delta in ("first", " second"):
            yield {"type": "response.output_text.delta", **indices, "delta": delta}
        part["text"] = "first second"
        yield {"type": "response.output_text.done", **indices, "text": part["text"]}
        yield {"type": "response.content_part.done", **indices, "part": part}
        item["content"] = [part]
    item["status"] = "incomplete" if limit else "completed"
    yield {"type": "response.output_item.done", "output_index": 0, "item": item}
    if limit == "disconnected":
        return
    if limit == "failed":
        yield {"type": "response.failed", "response": {**response, "status": "failed", "error": {"code": "insufficient_quota", "message": KEY}}}
        return
    if limit == "error":
        yield {"type": "error", "code": "invalid_api_key", "message": KEY, "param": None}
        return
    if limit:
        yield {
            "type": "response.incomplete",
            "response": {
                **response,
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [item],
                "usage": {
                    "input_tokens": 6,
                    "output_tokens": 20,
                    "total_tokens": 26,
                    "output_tokens_details": {"reasoning_tokens": 15},
                    "input_tokens_details": {"cached_tokens": 0},
                },
            },
        }
        return
    yield {"type": "response.completed", "response": {**response, "status": "completed", "output": [item]}}


def _messages(tool: bool, limit: str) -> Iterator[Row]:
    message: Row = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": CLAUDE,
        "content": [],
        "usage": {"input_tokens": 3, "output_tokens": 1},
        "stop_reason": None,
        "stop_sequence": None,
    }
    yield {"type": "message_start", "message": message}
    yield {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}
    for field in ("thinking", "signature"):
        yield {"type": "content_block_delta", "index": 0, "delta": {"type": field + "_delta", field: THINKING[field]}}
    yield {"type": "content_block_stop", "index": 0}
    if limit == "empty":
        yield {"type": "message_delta", "delta": {"stop_reason": "max_tokens", "stop_sequence": None}, "usage": {"output_tokens": 256}}
        yield {"type": "message_stop"}
        return
    block = {"type": "tool_use", "name": "lookup", "id": "call_1", "input": {}} if tool else {"type": "text", "text": ""}
    yield {"type": "content_block_start", "index": 1, "content_block": block}
    if tool:
        yield {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{" if limit == "arguments" else "{}"}}
    else:
        for text in ("first", " second"):
            yield {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": text}}
    yield {"type": "content_block_stop", "index": 1}
    if limit == "disconnected":
        return
    yield {
        "type": "message_delta",
        "delta": {"stop_reason": "max_tokens" if limit else "tool_use" if tool else "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 256 if limit else 5},
    }
    yield {"type": "message_stop"}


PSEUDO_CALL = '<tool_call>{"name":"lookup","arguments":{"value":"reasoned"}}</tool_call>'


def chat_event(delta: Row, finish: str | None = None, index: int = 0) -> Row:
    choice = {"index": index, "delta": delta, "finish_reason": finish}
    return {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "chat", "choices": [choice]}


def _enveloped(event: Row) -> Row:
    """The shape LangChain also accepts: an empty top-level list and the choices inside "chunk"."""
    return {**event, "choices": [], "chunk": {"choices": event["choices"]}}


def unconfirmed_replies() -> Iterator[tuple[str, str, str, list[Row]]]:
    """Provider, model, name and events of replies whose calls must not run."""

    def call(arguments: str, **identity: Any) -> Row:
        return {"tool_calls": [{"index": 0, **identity, "function": {"name": "lookup" if identity else None, "arguments": arguments}}]}

    named = {"id": "call_1", "type": "function"}
    whole = call('{"value":"one"}', **named)
    reasoning = {"reasoning_content": PSEUDO_CALL}
    half = len(PSEUDO_CALL) // 2
    split = [chat_event({"reasoning_content": PSEUDO_CALL[:half]}), chat_event({}, "stop"), chat_event({"reasoning_content": PSEUDO_CALL[half:]})]
    two_choices = {
        **chat_event(call('{"value":"o', **named)),
        "choices": [*chat_event(call('{"value":"one"}', **named))["choices"], *chat_event({})["choices"]],
    }
    chat = {
        "enveloped continuation": [chat_event(call('{"value":"sa', **named)), _enveloped(chat_event(call('fe"}'), index=1)), chat_event({}, "tool_calls")],
        "enveloped call": [_enveloped(chat_event(whole, "tool_calls", index=1))],
        "two choices in one event": [two_choices, chat_event({}, "tool_calls")],
        "filtered reasoning": [chat_event(reasoning), chat_event({}, "content_filter")],
        "reasoning on another choice": [chat_event(reasoning, index=1), chat_event({}, "stop")],
        "reasoning, then another choice": [chat_event(reasoning), chat_event({}, "stop"), chat_event({}, index=1)],
        "reasoning after the ending": [chat_event({"content": "ok"}), chat_event({}, "stop"), chat_event(reasoning)],
        "reasoning around the ending": split,
    }
    for provider, model in (("openai", CLASSIC), ("openai_compatible", "chat")):
        for name, events in chat.items():
            yield provider, model, name, copy.deepcopy(events)

    *start, ending, stop = _argument_events("/v1/messages", ['{"value":"one"}'], "", None, "")
    late = {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": ',"more":1'}}
    reopened = [row for row in copy.deepcopy(start) if row.get("index") == 2]
    reopened[0]["content_block"]["name"] = "other"
    refusal = {**ending, "delta": {"stop_reason": "refusal", "stop_sequence": None}}
    thinking = {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "x", "text": PSEUDO_CALL}}
    opened = {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}
    message = {
        "late arguments": [*start, ending, late, stop],
        "reopened call": [*start, ending, *reopened, ending, stop],
        "refused reasoning": [start[0], opened, thinking, {"type": "content_block_stop", "index": 0}, refusal, stop],
    }
    for name, events in message.items():
        yield "anthropic", CLAUDE, name, copy.deepcopy(events)


class ProviderServer:
    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict[str, str], Row]] = []
        self.hold = False
        self.closed = asyncio.Event()
        self.catalog_down = False
        self.url = ""
        self.error = ""
        self.redirect = False
        self.limit = ""
        self.anthropic_output = 256
        self.arguments: list[str] | None = None
        self.finish = "tool_calls"
        self.chat_ids: list[str] | None = None
        # Chat Completions: "repeated" sends the first call's ID and name with each of its fragments; "bundled" also uses one event.
        # Hosted: "repeated" sends each start event twice; "prefilled" puts Anthropic arguments in the start event.
        self.call_style = ""
        # Exact replies for the next streamed requests with tools.
        self.scripts: list[list[Row]] = []

    @asynccontextmanager
    async def serve(self) -> AsyncIterator[None]:
        from ragtime import desktop_models  # inline-import: keep

        server = await asyncio.start_server(self.respond, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        model_limits.invalidate_cache()
        try:
            async with server:
                with (
                    patch.object(desktop_models, "OPENAI_API_ROOT", self.url + "/v1"),
                    patch.object(desktop_models, "ANTHROPIC_API_ROOT", self.url),
                    patch.object(desktop_models, "_catalog_retry_at", 0.0),
                    patch.object(model_limits, "MODELS_DEV_API_URL", self.url + "/api.json"),
                ):
                    yield
        finally:
            model_limits.invalidate_cache()

    def route(self, path: str, headers: dict[str, str], body: Row) -> tuple[int, Row | Iterator[Row]]:
        if path == "/api.json":
            return (503, {}) if self.catalog_down else (200, {"openai": {"models": MODELS}})
        if path == "/router/v1/models":
            return 200, {
                "data": [
                    {"id": name, "context_length": 32768, "architecture": {"output_modalities": outputs}}
                    for name, outputs in (("chat", ["text", "image"]), ("draw", ["image"]), ("embed", ["embeddings"]))
                ]
            }
        if path == "/lm/v1/models":
            return 200, {"data": [{"id": "lm", "object": "model", "owned_by": "organization_owner"}]}
        if path in ("/one/v1/models", "/two/v1/models"):
            return 200, {"data": [{"id": "chat", "context_length": 32768}]}
        anthropic = path == "/v1/messages" or "x-api-key" in headers or "anthropic-version" in headers
        if anthropic and headers.get("anthropic-version") != "2023-06-01":
            return 400, {"error": {"message": "missing version"}}
        key = headers.get("x-api-key") or headers.get("authorization", "").removeprefix("Bearer ")
        error = self.error or key
        if error not in (KEY, KEY + "-new"):
            status, code = {
                "quota": (429, "insufficient_quota"),
                "rate": (429, "rate_limit_error"),
                "payment": (402, "payment_required"),
                "billing": (400, "invalid_request_error"),
                "rejected": (400, "invalid_request_error"),
                "failure": (500, "api_error"),
            }.get(error, (401, "authentication_error" if anthropic else "invalid_api_key"))
            message = ("Your credit balance is too low to access the Anthropic API. " if error == "billing" else "") + KEY
            detail = {"type": code, "message": message}
            if not anthropic:
                detail["code"] = code
            return status, {"type": "error", "error": detail}
        if path.startswith("/v1/models") and anthropic:
            if path not in ("/v1/models", "/v1/models?after_id=retired"):
                return 400, {}
            first = "?" not in path
            name = "retired" if first else CLAUDE
            row = {
                "id": name,
                "type": "model",
                "display_name": name.title(),
                "created_at": "2026-01-01T00:00:00Z",
                "max_input_tokens": 32000,
                "max_tokens": self.anthropic_output,
                "lifecycle": "retired" if first else "active",
            }
            return 200, {"data": [row], "has_more": first, "first_id": name, "last_id": name}
        if path == "/v1/models":
            return 200, {
                "object": "list",
                "data": [
                    {"id": name, "object": "model", "created": 1, "owned_by": "openai", "shutdown_date": None}
                    for name in (*MODELS, *NON_CHAT, "ft:gpt-audio:fixture")
                ],
            }
        model = body.get("model")
        if self.scripts and body.get("tools") and body.get("stream"):
            return 200, iter(self.scripts.pop(0))
        if self.arguments is not None and body.get("tools") and body.get("stream"):
            events = _argument_events(path, self.arguments, self.finish, self.chat_ids, self.call_style)
            return 200, iter(_out_of_order(events, self.call_style)) if self.call_style in _OUT_OF_ORDER else events
        if path in ("/one/v1/chat/completions", "/two/v1/chat/completions") and model == "chat":
            return 200, _chat(model, False, self.limit)
        if path == "/v1/messages" and model == CLAUDE and not body.get("stream") and body.get("max_tokens"):
            return 200, {
                "id": "msg_1",
                "role": "assistant",
                "model": CLAUDE,
                "type": "message",
                "content": [{"type": "text", "text": "summary"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 2, "output_tokens": 4},
            }
        if not body.get("stream") or not model:
            return 400, {}
        tool = bool(body.get("tools")) and "call_1" not in json.dumps(body)
        if path == "/v1/messages":
            if model != CLAUDE or not 0 < body.get("max_tokens", 0) <= self.anthropic_output or {"temperature", "top_p", "top_k"} & body.keys():
                return 400, {}
            for msg in body["messages"]:
                blocks = msg["content"]
                if msg["role"] != "assistant" or not isinstance(blocks, list):
                    continue
                if any(block["type"] in ("thinking", "tool_use") for block in blocks) and blocks[0] != THINKING:
                    return 400, {"error": {"message": "modified thinking"}}
            return 200, _messages(tool, self.limit)
        if model != CLASSIC and {"temperature", "top_p", "max_tokens"} & body.keys():
            return 400, {}
        if (
            path == "/v1/responses"
            and "input" in body
            and not ({"max_tokens", "max_completion_tokens"} & body.keys())
            and body.get("max_output_tokens", 16) >= 16
        ):
            return 200, _responses(model, tool, self.limit)
        if path == "/v1/chat/completions" and "messages" in body and (model == CLASSIC or not body.get("tools")):
            return 200, _chat(model, tool, self.limit)
        return 400, {"error": {"message": "invalid request"}}

    async def respond(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request = (await reader.readuntil(b"\r\n\r\n")).decode().splitlines()
            method, path, _ = request[0].split()
            headers = {name.lower(): value for name, value in (line.split(": ", 1) for line in request[1:] if line)}
            body = json.loads(await reader.readexactly(int(headers["content-length"]))) if "content-length" in headers else {}
            self.requests.append((method, path, headers, body))
            if self.redirect and method == "POST" and path != "/wrong-root":
                writer.write(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /wrong-root\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                await writer.drain()
                return
            status, result = self.route(path, headers, body)
            if method != ("POST" if path in ("/v1/messages", "/v1/responses") or path.endswith("/v1/chat/completions") else "GET"):
                status, result = 405, {}
            media = "application/json" if isinstance(result, dict) else "text/event-stream"
            writer.write(f"HTTP/1.1 {status} Fixture\r\nContent-Type: {media}\r\nx-should-retry: false\r\nConnection: close\r\n\r\n".encode())
            if isinstance(result, dict):
                writer.write(json.dumps(result).encode())
            else:
                for sequence, event in enumerate(result):
                    if path == "/v1/responses":
                        event["sequence_number"] = sequence
                    if "type" in event:
                        writer.write(f"event: {event['type']}\n".encode())
                    writer.write(f"data: {json.dumps(event)}\n\n".encode())
                    await writer.drain()
                    if self.hold and '"first"' in json.dumps(event):
                        await reader.read()
                        self.closed.set()
                        return
                if path.endswith("/v1/chat/completions") and self.limit != "disconnected":
                    writer.write(b"data: [DONE]\n\n")
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
