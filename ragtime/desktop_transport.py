"""The private desktop API accepts the verified native caller only."""

import hmac

from starlette.datastructures import Headers, MutableHeaders, QueryParams
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE"})
_MAX_REQUEST_BYTES = 32 * 1024 * 1024
_BLOCKED_HEADERS = frozenset({"origin", "referer", "cookie", "forwarded", "x-real-ip", "x-ragtime-browser-origin", "upgrade"})
_BLOCKED_QUERY_FIELDS = frozenset({"workspace_id", "workspaceId", "owner_workspace_id"})
_STARTUP_READS = frozenset({"/health", "/auth/status", "/auth/me", "/desktop/profile", "/desktop/provider"})


class DesktopTransport:
    def __init__(self, app: ASGIApp, port: int, token: str) -> None:
        self.app = app
        self.host = f"127.0.0.1:{port}"
        self.authorization = f"Bearer {token}".encode("ascii")

    def _denial(self, scope: Scope) -> tuple[int, str] | None:
        headers = Headers(scope=scope)
        client = scope.get("client")
        if (
            client is None
            or client[0] != "127.0.0.1"
            or scope.get("scheme") != "https"
            or headers.getlist("host") != [self.host]
            or any(key in _BLOCKED_HEADERS or key.startswith(("x-forwarded-", "sec-fetch-")) for key in headers.keys())
        ):
            return 403, "Native connection required"

        credentials = [value for key, value in headers.raw if key == b"authorization"]
        if len(credentials) != 1 or not hmac.compare_digest(credentials[0], self.authorization):
            return 401, "Invalid desktop session"
        if scope["method"] not in _METHODS:
            return 405, "Method unavailable on desktop"
        if _BLOCKED_QUERY_FIELDS.intersection(QueryParams(scope.get("query_string", b""))):
            return 400, "Workspace requests are unavailable on desktop"

        lengths = headers.getlist("content-length")
        if "transfer-encoding" in headers or len(lengths) > 1:
            return 400, "Invalid desktop request framing"
        if lengths:
            length = lengths[0]
            if not length.isascii() or not length.isdecimal() or len(length) > 10:
                return 400, "Invalid desktop request length"
            if int(length) > _MAX_REQUEST_BYTES:
                return 413, "Desktop request is too large"
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        denial = self._denial(scope)
        state = getattr(scope.get("app"), "state", None)
        transfer = getattr(state, "transfer_lock", None)
        lifecycle = scope["path"] in {"/desktop/activity", "/desktop/quiesce", "/desktop/stop"}
        if not denial and getattr(state, "pending_activation", False) and not lifecycle:
            bootstrap = scope["method"] == "GET" and scope["path"] in _STARTUP_READS
            acknowledge = scope["method"] == "POST" and scope["path"] == "/desktop/activate"
            if not bootstrap and not acknowledge:
                denial = 409, "Waiting for desktop readiness"
        writing = scope["method"] != "GET" and not lifecycle
        if (
            not denial
            and not lifecycle
            and (getattr(state, "quiescing", False) or getattr(state, "restart_required", False) or (transfer and transfer.locked() and writing))
        ):
            denial = 409, "Desktop storage is busy"
        if denial is not None:
            status, message = denial
            await JSONResponse({"detail": message}, status_code=status, headers={"Cache-Control": "no-store"})(scope, receive, send)
            return

        async def private_response(message: Message) -> None:
            conversation = scope.get("state", {}).get("desktop_conversation")
            if conversation and message["type"] == "http.response.body" and (state is None or not state.desktop_tools.can_open(conversation)):
                # A stream admitted before logout cannot keep delivering events.
                if message.get("more_body"):
                    raise OSError("Desktop access ended")
                message = {**message, "body": b""}
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["Cache-Control"] = "no-store"
                headers["X-Content-Type-Options"] = "nosniff"
                del headers["set-cookie"]
            await send(message)

        if writing and state is not None:
            state.active_writers = getattr(state, "active_writers", 0) + 1
        try:
            await self.app(scope, receive, private_response)
        finally:
            if writing and state is not None:
                state.active_writers -= 1
