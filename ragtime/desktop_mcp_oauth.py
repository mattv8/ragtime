"""Desktop browser OAuth, using the MCP SDK for protocol exchanges."""

import asyncio
import contextvars
import hmac
import logging
import math
from collections.abc import AsyncGenerator, Callable
from copy import deepcopy
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
from mcp.client.auth.oauth2 import OAuthClientProvider
from mcp.client.auth.utils import validate_metadata_issuer
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthMetadata, OAuthToken, ProtectedResourceMetadata
from mcp.shared.auth_utils import calculate_token_expiry
from pydantic import AnyUrl, ValidationError

from ragtime.oauth_callback_page import build_http_callback_response, render_oauth_callback_page

_CALLBACK_TIMEOUT = 300
_REQUEST_LIMIT = 8192
_MAX_CONNECTIONS = 16
_sdk_oauth_active = contextvars.ContextVar("desktop_mcp_oauth_active", default=False)


class _RedactSdkOAuth(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not _sdk_oauth_active.get()


_sdk_logger = logging.getLogger("mcp.client.auth.oauth2")
if not any(isinstance(item, _RedactSdkOAuth) for item in _sdk_logger.filters):
    _sdk_logger.addFilter(_RedactSdkOAuth())


def _https_url(value: str) -> None:
    if len(value) > _REQUEST_LIMIT:
        raise ValueError("OAuth endpoint is too long")
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.fragment:
        raise ValueError("OAuth endpoint must use HTTPS")
    try:
        parsed.port
    except ValueError as exc:
        raise ValueError("Invalid OAuth endpoint") from exc


class _RegistrationRequired(Exception):
    pass


class _GuardedOAuthProvider(OAuthClientProvider):
    async def _initialize(self) -> None:
        storage = self.context.storage
        if isinstance(storage, McpOAuthFlow):
            await storage._restore_context(self)
        else:
            await super()._initialize()
            return
        self._initialized = True

    async def _perform_authorization(self) -> httpx.Request:
        info = self.context.client_info
        redirect_uris = self.context.client_metadata.redirect_uris
        if not redirect_uris:
            raise ValueError("OAuth redirect URI required")
        redirect = str(redirect_uris[0])
        if info and redirect not in [str(uri) for uri in info.redirect_uris or []]:
            self.context.client_info = None
            raise _RegistrationRequired()
        return await super()._perform_authorization()

    async def _handle_refresh_response(self, response: httpx.Response) -> bool:
        if response.status_code != 200:
            self.context.clear_tokens()
            return False
        try:
            tokens = OAuthToken.model_validate_json(await response.aread())
        except ValidationError:
            self.context.clear_tokens()
            return False
        previous = self.context.current_tokens
        if not tokens.refresh_token and previous and previous.refresh_token:
            tokens = tokens.model_copy(update={"refresh_token": previous.refresh_token})
        self.context.current_tokens = tokens
        self.context.update_token_expiry(tokens)
        await self.context.storage.set_tokens(tokens)
        return True

    async def async_auth_flow(self, request: httpx.Request) -> AsyncGenerator[httpx.Request, httpx.Response]:
        flow = None
        initial_response = None
        retried = False
        registration_attempted = False
        token = _sdk_oauth_active.set(True)
        try:
            while True:
                flow = self._auth_flow(request)
                try:
                    outgoing = await flow.__anext__()
                    while True:
                        if outgoing is not request:
                            _https_url(str(outgoing.url))
                            metadata = self.context.oauth_metadata
                            if (
                                outgoing.method == "POST"
                                and outgoing.url.path == "/register"
                                and self.context.client_info is None
                                and (metadata is None or metadata.registration_endpoint is None)
                            ):
                                fallback = outgoing.url
                                issuer = httpx.URL(self._expected_issuer())
                                endpoint = httpx.URL(str(metadata.token_endpoint)) if metadata and metadata.token_endpoint else issuer
                                origin = lambda url: (url.scheme, url.host, url.port)
                                if origin(fallback) != origin(issuer) or origin(fallback) != origin(endpoint):
                                    raise ValueError("OAuth registration endpoint required")
                        if outgoing is request and retried:
                            if initial_response is None:
                                raise ValueError("OAuth registration failed")
                            response = initial_response
                            retried = False
                        else:
                            response = yield outgoing
                            if outgoing is request and initial_response is None:
                                initial_response = response
                        if outgoing is not request and response.is_redirect:
                            raise ValueError("OAuth endpoint redirects are not allowed")
                        outgoing = await flow.asend(response)
                except _RegistrationRequired:
                    if initial_response is None or registration_attempted:
                        raise ValueError("OAuth registration failed") from None
                    registration_attempted = True
                    retried = True
                    await flow.aclose()
                    self._initialized = True
                    continue
                except StopAsyncIteration:
                    return
        except Exception:
            raise ValueError("OAuth authentication failed") from None
        finally:
            if flow is not None:
                await flow.aclose()
            _sdk_oauth_active.reset(token)


class McpOAuthFlow:
    def __init__(self, server_url: str, record: dict, *, on_update: Callable[[dict], None] | None = None):
        self.server_url = server_url
        self.record = deepcopy(record)
        self._on_update = on_update
        self.authorization_url: str | None = None
        self.redirect_uri: str | None = None
        self.auth: OAuthClientProvider | None = None
        self._server: asyncio.AbstractServer | None = None
        self._result: asyncio.Future[tuple[str, str | None]] | None = None
        self._state: str | None = None
        self._expiry: asyncio.TimerHandle | None = None
        self._connections: set[asyncio.StreamWriter] = set()

    async def start(self) -> OAuthClientProvider:
        if self._server is not None:
            raise RuntimeError("OAuth flow already started")
        self._result = asyncio.get_running_loop().create_future()
        self._server = await asyncio.start_server(self._handle_callback, "127.0.0.1", 0, limit=_REQUEST_LIMIT)
        self._expiry = asyncio.get_running_loop().call_later(_CALLBACK_TIMEOUT, lambda: asyncio.create_task(self.close()))
        port = self._server.sockets[0].getsockname()[1]
        self.redirect_uri = f"http://127.0.0.1:{port}/callback"
        metadata = OAuthClientMetadata(
            redirect_uris=[AnyUrl(self.redirect_uri)],
            client_name="Ragtime Desktop",
            grant_types=["authorization_code", "refresh_token"],
            response_types=["code"],
            token_endpoint_auth_method="none",
        )
        self.auth = _GuardedOAuthProvider(self.server_url, metadata, self, self.redirect_handler, self.callback_handler, timeout=_CALLBACK_TIMEOUT)
        return self.auth

    async def get_tokens(self) -> OAuthToken | None:
        value = self.record.get("tokens")
        return OAuthToken.model_validate(value) if value is not None else None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        expiry = self.auth.context.token_expiry_time if self.auth else None
        if expiry is None and tokens.expires_in is not None:
            expiry = calculate_token_expiry(tokens.expires_in)
        self._update({"tokens": tokens.model_dump(mode="json", exclude_none=True), "token_expires_at": expiry})

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        value = self.record.get("client_info")
        return OAuthClientInformationFull.model_validate(value) if value is not None else None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self._update({"client_info": client_info.model_dump(mode="json", exclude_none=True), "tokens": None, "token_expires_at": None})

    def _update(self, values: dict) -> None:
        binding: dict[str, Any] = {
            "server_url": self.server_url,
            "issuer": None,
        }
        if self.auth is not None:
            context = self.auth.context
            binding["issuer"] = self.auth._expected_issuer()
            binding["oauth_metadata"] = context.oauth_metadata.model_dump(mode="json", exclude_none=True) if context.oauth_metadata else None
            binding["resource_metadata"] = (
                context.protected_resource_metadata.model_dump(mode="json", exclude_none=True) if context.protected_resource_metadata else None
            )
        updated = {**self.record, **values, "binding": binding}
        if self._on_update:
            self._on_update(deepcopy(updated))
        self.record = updated

    async def _restore_context(self, auth: _GuardedOAuthProvider) -> None:
        binding = self.record.get("binding")
        if not isinstance(binding, dict) or binding.get("server_url") != self.server_url:
            return
        issuer = binding.get("issuer")
        if not isinstance(issuer, str):
            return
        _https_url(issuer)
        metadata = binding.get("oauth_metadata")
        resource = binding.get("resource_metadata")
        if metadata is not None:
            auth.context.oauth_metadata = OAuthMetadata.model_validate(metadata)
            validate_metadata_issuer(auth.context.oauth_metadata, issuer)
        if resource is not None:
            auth.context.protected_resource_metadata = ProtectedResourceMetadata.model_validate(resource)
            await auth._validate_resource_match(auth.context.protected_resource_metadata)
            servers = auth.context.protected_resource_metadata.authorization_servers
            if not servers or str(servers[0]) != issuer:
                raise ValueError("Invalid OAuth issuer binding")
            auth.context.auth_server_url = issuer
        elif auth._expected_issuer() != issuer:
            raise ValueError("Invalid OAuth issuer binding")
        info = await self.get_client_info()
        if info and info.issuer and str(info.issuer) != issuer:
            raise ValueError("Invalid OAuth issuer binding")
        auth.context.client_info = info
        auth.context.current_tokens = await self.get_tokens()
        if auth.context.current_tokens and auth.context.current_tokens.expires_in is not None:
            expiry = self.record.get("token_expires_at")
            auth.context.token_expiry_time = float(expiry) if isinstance(expiry, (int, float)) and math.isfinite(expiry) else 1.0

    async def redirect_handler(self, url: str) -> None:
        _https_url(url)
        params = parse_qs(urlsplit(url).query, keep_blank_values=True)
        states = params.get("state", [])
        if len(states) != 1 or not states[0] or len(states[0]) > 1024:
            raise ValueError("Invalid OAuth state")
        self._state = states[0]
        self.authorization_url = url

    async def callback_handler(self) -> tuple[str, str | None]:
        if self._result is None:
            raise RuntimeError("OAuth flow not started")
        try:
            return await asyncio.wait_for(self._result, _CALLBACK_TIMEOUT)
        finally:
            await self.close()

    async def close(self) -> None:
        self.authorization_url = None
        self._state = None
        if self._expiry is not None:
            self._expiry.cancel()
            self._expiry = None
        server, self._server = self._server, None
        if server is not None:
            server.close()
        for writer in tuple(self._connections):
            writer.close()
        if self._result is not None and not self._result.done():
            self._result.cancel()
        if server is not None:
            await server.wait_closed()

    async def _handle_callback(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        status = "400 Bad Request"
        result = None
        denied = False
        provider_error = ""
        if self._server is None or len(self._connections) >= _MAX_CONNECTIONS:
            writer.close()
            await writer.wait_closed()
            return
        self._connections.add(writer)
        try:
            data = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5)
            if len(data) > _REQUEST_LIMIT:
                raise ValueError("Invalid callback")
            lines = data.decode("ascii").split("\r\n")
            method, target, version = lines[0].split(" ")
            hosts = [line[5:].strip() for line in lines[1:] if line.lower().startswith("host:")]
            parsed = urlsplit(target)
            params = parse_qs(parsed.query, keep_blank_values=True)
            codes, states = params.get("code", []), params.get("state", [])
            errors = params.get("error", [])
            expected_host = urlsplit(self.redirect_uri or "").netloc
            if (
                method != "GET"
                or version != "HTTP/1.1"
                or parsed.scheme
                or parsed.netloc
                or parsed.path != "/callback"
                or hosts != [expected_host]
                or len(states) != 1
                or not ((len(codes) == 1 and codes[0] and not errors) or (len(errors) == 1 and errors[0] and not codes))
                or not self._state
                or not hmac.compare_digest(states[0].encode(), self._state.encode())
                or self._result is None
                or self._result.done()
            ):
                raise ValueError("Invalid callback")
            denied = bool(errors)
            provider_error = errors[0] if denied else ""
            if not denied:
                result = (codes[0], states[0])
            status = "200 OK"
        except (ValueError, UnicodeError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            pass
        finally:
            if status != "200 OK":
                body = render_oauth_callback_page(
                    tone="error",
                    title="Sign-in not verified - Ragtime",
                    status_label="Not verified",
                    heading="This sign-in link is not valid",
                    message="It may have expired or already been used. Close this window and start sign-in again from Ragtime.",
                )
            elif provider_error == "access_denied":
                body = render_oauth_callback_page(
                    tone="cancelled",
                    title="Sign-in cancelled - Ragtime",
                    status_label="Not signed in",
                    heading="Sign-in was cancelled",
                    message="You can close this window and return to Ragtime.",
                )
            elif denied:
                body = render_oauth_callback_page(
                    tone="error",
                    title="Sign-in failed - Ragtime",
                    status_label="Not signed in",
                    heading="Sign-in could not be completed",
                    message="Close this window and start sign-in again from Ragtime.",
                )
            else:
                body = render_oauth_callback_page(
                    tone="success",
                    title="Signed in - Ragtime",
                    status_label="Signed in",
                    heading="Sign-in completed",
                    message="You can close this window and return to Ragtime.",
                )
            writer.write(build_http_callback_response(status, body))
            try:
                await writer.drain()
            except ConnectionError:
                pass
            writer.close()
            self._connections.discard(writer)
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass
            if result is not None and self._result is not None and not self._result.done():
                self._result.set_result(result)
            elif denied and self._result is not None and not self._result.done():
                self._result.set_exception(ValueError("OAuth authorization denied"))
