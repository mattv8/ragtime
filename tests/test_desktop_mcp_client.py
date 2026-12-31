import asyncio
import logging
import os
import socket
import sys

import httpx
import pytest
import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.types import TextContent

import ragtime.desktop_mcp_client as client
from ragtime.desktop_mcp_client import McpTransport, open_mcp_session


def test_stdio_sdk_session_and_filtered_environment(tmp_path, monkeypatch):
    script = tmp_path / "server.py"
    script.write_text(
        "import os\n"
        "from mcp.server.fastmcp import FastMCP\n"
        "app = FastMCP('fixture')\n"
        "@app.tool()\n"
        "def environment() -> str:\n"
        "    return os.environ.get('DESKTOP_SECRET', 'absent') + ':' + os.environ['FIXTURE']\n"
        "app.run(transport='stdio')\n"
    )
    monkeypatch.setenv("DESKTOP_SECRET", "must-not-inherit")
    config = McpTransport(
        transport="stdio",
        command=sys.executable,
        args=[str(script)],
        env={"PYTHONPATH": os.environ["PYTHONPATH"], "FIXTURE": "present"},
    )

    async def exercise():
        async with open_mcp_session(config) as session:
            assert [tool.name for tool in (await session.list_tools()).tools] == ["environment"]
            result = await session.call_tool("environment", {})
            item = result.content[0]
            assert isinstance(item, TextContent)
            assert item.text == "absent:present"

    asyncio.run(exercise())


def test_initialize_timeout_hides_stderr(tmp_path, monkeypatch, capfd):
    script = tmp_path / "slow.py"
    script.write_text("import sys, time\nprint('fixture-secret', file=sys.stderr, flush=True)\ntime.sleep(10)\n")
    monkeypatch.setattr(client, "REQUEST_TIMEOUT_SECONDS", 0.2)

    async def exercise():
        with pytest.raises(RuntimeError, match="Could not initialize MCP connection") as error:
            async with open_mcp_session(McpTransport(transport="stdio", command=sys.executable, args=[str(script)]), setup_timeout=0.2):
                pytest.fail("unresponsive fixture initialized")
        assert "fixture-secret" not in str(error.value)

    asyncio.run(exercise())
    assert "fixture-secret" not in capfd.readouterr().err


def test_setup_timeout_allows_delayed_auth_and_preserves_operation_timeout(monkeypatch, caplog):
    monkeypatch.setattr(client, "REQUEST_TIMEOUT_SECONDS", 0.15)

    class DelayedAuth(httpx.Auth):
        async def async_auth_flow(self, request):
            logging.getLogger("mcp.client.auth.oauth2").warning("auth-fixture-secret")
            await asyncio.sleep(0.25)
            yield request

    async def exercise():
        app = FastMCP("fixture")

        @app.tool()
        async def slow() -> str:
            await asyncio.sleep(0.4)
            return "too late"

        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app.streamable_http_app(), log_level="critical"))
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            async with open_mcp_session(
                McpTransport(transport="streamable_http", url=f"http://127.0.0.1:{port}/mcp"),
                auth=DelayedAuth(),
                setup_timeout=1.0,
            ) as session:
                with pytest.raises(Exception, match="Timed out"):
                    await session.call_tool("slow", {})
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 5)
            listener.close()

    asyncio.run(exercise())
    assert "auth-fixture-secret" not in caplog.text


def test_sdk_logging_suppressed_only_in_desktop_context(caplog):
    async def exercise():
        trigger = asyncio.Event()

        async def web_log():
            await trigger.wait()
            logging.getLogger("mcp.client.sse").warning("concurrent-web-message")

        web_task = asyncio.create_task(web_log())
        config = McpTransport(
            transport="stdio",
            command=sys.executable,
            args=["-c", "from mcp.server.fastmcp import FastMCP; FastMCP('x').run()"],
            env={"PYTHONPATH": os.environ["PYTHONPATH"]},
        )
        async with open_mcp_session(config):
            for name in ("mcp.client.stdio", "mcp.client.streamable_http", "mcp.client.sse", "mcp.client.auth.oauth2", "httpx", "httpcore.http11", "client"):
                logging.getLogger(name).warning("desktop-fixture-secret")
            trigger.set()
            await web_task
        logging.getLogger("mcp.client.sse").warning("unrelated-web-message")

    with caplog.at_level(logging.DEBUG):
        asyncio.run(exercise())
    assert "desktop-fixture-secret" not in caplog.text
    assert "concurrent-web-message" in caplog.text
    assert "unrelated-web-message" in caplog.text


@pytest.mark.parametrize("transport,path", [("streamable_http", "/mcp"), ("sse", "/sse")])
def test_remote_sdk_session(transport, path, caplog):
    async def exercise():
        app = FastMCP("fixture")

        @app.tool()
        def greet(name: str) -> str:
            return f"hello {name}"

        web_app = app.streamable_http_app() if transport == "streamable_http" else app.sse_app()
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(web_app, log_level="critical", lifespan="on"))
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    await asyncio.sleep(0.01)
            async with open_mcp_session(McpTransport(transport=transport, url=f"http://127.0.0.1:{port}{path}")) as session:
                assert [tool.name for tool in (await session.list_tools()).tools] == ["greet"]
                result = await session.call_tool("greet", {"name": "private-fixture-payload"})
                item = result.content[0]
                assert isinstance(item, TextContent)
                assert item.text == "hello private-fixture-payload"
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 5)
            listener.close()

    with caplog.at_level(logging.DEBUG, logger=f"mcp.client.{transport if transport == 'sse' else 'streamable_http'}"):
        asyncio.run(exercise())
    assert "private-fixture-payload" not in caplog.text


@pytest.mark.parametrize(
    "config",
    [
        McpTransport(transport="streamable_http", url="http://example.com/mcp"),
        McpTransport(transport="sse", url="https://user:password@example.com/mcp"),
        McpTransport(transport="streamable_http", url="https://example.com/mcp#fragment"),
        McpTransport(transport="stdio", command="python"),
    ],
)
def test_invalid_config_is_rejected_before_io(config):
    async def exercise():
        with pytest.raises(ValueError):
            async with open_mcp_session(config):
                pytest.fail("invalid config opened")

    asyncio.run(exercise())


@pytest.mark.parametrize("transport", ["streamable_http", "sse"])
def test_redirect_is_not_followed(transport):
    async def exercise():
        paths = []

        async def handler(reader, writer):
            request = await reader.readuntil(b"\r\n\r\n")
            paths.append(request.split(b" ")[1])
            writer.write(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /other\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            with pytest.raises(Exception):
                async with open_mcp_session(McpTransport(transport=transport, url=f"http://127.0.0.1:{port}/mcp")):
                    pass
            assert paths == [b"/mcp"]
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(exercise())
