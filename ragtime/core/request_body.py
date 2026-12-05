"""Bound and replay an ASGI request body."""

from starlette.types import Message, Receive


class RequestBodyDisconnected(Exception):
    """The client disconnected before completing its request."""


class RequestBodyTooLarge(ValueError):
    """The request exceeds its configured body limit."""


async def read_bounded_request_body(receive: Receive, content_length: str | None, max_bytes: int) -> tuple[bytes, Receive]:
    try:
        declared_length = int(content_length) if content_length is not None else None
    except ValueError:
        declared_length = None
    if declared_length is not None and declared_length > max_bytes:
        raise RequestBodyTooLarge("Request body is too large")

    chunks: list[bytes] = []
    total_size = 0
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            raise RequestBodyDisconnected
        chunk = message.get("body", b"")
        total_size += len(chunk)
        if total_size > max_bytes:
            raise RequestBodyTooLarge("Request body is too large")
        chunks.append(chunk)
        if not message.get("more_body", False):
            break

    body = b"".join(chunks)
    sent = False

    async def replay_receive() -> Message:
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    return body, replay_receive
