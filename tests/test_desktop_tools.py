import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch


class DesktopToolsTests(unittest.IsolatedAsyncioTestCase):
    async def test_hosted_schema_preserves_and_enforces_nested_constraints(self) -> None:
        from ragtime.desktop_tools import DesktopTools

        schema = {
            "type": "object",
            "properties": {
                "nested": {
                    "type": "object",
                    "properties": {"count": {"type": "integer", "minimum": 1, "maximum": 3}},
                    "required": ["count"],
                    "additionalProperties": False,
                },
                "tags": {"type": "array", "items": {"type": "string", "minLength": 2}},
            },
            "required": ["nested", "tags"],
            "additionalProperties": False,
        }
        item = {"kind": "tool_config", "item_id": "one", "name": "Remote", "effective_allow_write": False, "read_input_schema": schema}
        server = {"id": "server", "host": "example.com", "state": "online", "items": [item]}
        tools = DesktopTools("owner", cast(Any, SimpleNamespace(list_folders=AsyncMock(return_value=[]))), cast(Any, SimpleNamespace(list=lambda: [])))
        manager = SimpleNamespace(list_views=lambda: [server], call_item=AsyncMock(return_value="ok"))
        tools.paired_servers = manager
        await tools.select("chat", ["hosted:server:tool:one"])
        (tool,) = await tools.for_chat("owner", "chat")
        self.assertEqual(tool.args_schema, schema)
        invalid_cases: list[dict[str, Any]] = [
            {"nested": {"count": 0}, "tags": ["ok"]},
            {"nested": {"count": 4}, "tags": ["ok"]},
            {"nested": {"count": 2, "extra": True}, "tags": ["ok"]},
            {"nested": {"count": 2}, "tags": [42]},
            {"nested": {"count": 2}, "tags": ["x"]},
            {"nested": {"count": 2}, "tags": [], "extra": True},
        ]
        for invalid in invalid_cases:
            self.assertTrue((await tool.ainvoke(invalid)).startswith("Invalid arguments:"))
        manager.call_item.assert_not_awaited()
        self.assertEqual(await tool.ainvoke({"nested": {"count": 2}, "tags": ["ok"]}), "ok")

    async def test_hosted_selection_survives_offline_and_revokes_server_writes(self) -> None:
        from ragtime.desktop_tools import DesktopTools

        item = {"kind": "tool_config", "item_id": "one", "name": "Remote", "group_id": None, "effective_allow_write": True}
        server = {"id": "server", "host": "example.com", "origin": "https://example.com", "state": "online", "items": [item]}
        tools = DesktopTools("owner", cast(Any, SimpleNamespace(list_folders=AsyncMock(return_value=[]))), cast(Any, SimpleNamespace(list=lambda: [])))
        tools.paired_servers = SimpleNamespace(list_views=lambda: [server])
        choice = "hosted:server:tool:one"
        await tools.select("chat", [choice], write_ids=[choice])
        server["state"] = "offline"
        view = await tools.catalog("chat")
        self.assertEqual(view["selected"], [choice])
        self.assertEqual(next(row for row in view["catalog"] if row["id"] == choice)["unavailable_code"], "server_offline")
        self.assertEqual(await tools.for_chat("owner", "chat"), [])
        tools.revoke_server_writes("server")
        self.assertEqual(tools._write_selected["chat"], frozenset())

    async def test_hosted_write_returns_completed_output_after_revocation(self) -> None:
        from ragtime.desktop_tools import DesktopTools

        item = {
            "kind": "tool_config",
            "item_id": "one",
            "name": "Remote",
            "slug": "remote",
            "group_id": None,
            "effective_allow_write": True,
            "write_input_schema": {"properties": {"query": {"type": "string"}}, "required": ["query"]},
        }
        server = {"id": "server", "host": "example.com", "state": "online", "items": [item]}
        tools = DesktopTools("owner", cast(Any, SimpleNamespace(list_folders=AsyncMock(return_value=[]))), cast(Any, SimpleNamespace(list=lambda: [])))

        async def call_item(*args, **kwargs):
            tools.revoke_server_writes("server")
            return "completed"

        manager = SimpleNamespace(list_views=lambda: [server], call_item=AsyncMock(side_effect=call_item))
        tools.paired_servers = manager
        choice = "hosted:server:tool:one"
        await tools.select("chat", [choice], write_ids=[choice])
        (tool,) = await tools.for_chat("owner", "chat")
        self.assertEqual(await tool.ainvoke({"query": "hello"}), "completed")
        self.assertEqual(manager.call_item.await_args.kwargs["arguments"], {"query": "hello"})
        self.assertTrue(manager.call_item.await_args.kwargs["allow_write"])

    async def test_mutation_fence_invalidates_stamps_on_exception(self) -> None:
        from ragtime.desktop_tools import DesktopTools

        tools = DesktopTools("owner", cast(Any, None), cast(Any, None))
        stamp = tools.queue_stamp("chat")
        with self.assertRaisesRegex(RuntimeError, "failed"):
            with tools.mutation_fence():
                self.assertFalse(tools.can_dispatch("chat", tools.queue_stamp("chat")))
                with tools.mutation_fence():
                    self.assertFalse(tools.can_dispatch("chat", stamp))
                raise RuntimeError("failed")
        self.assertFalse(tools.can_dispatch("chat", stamp))
        self.assertTrue(tools.can_dispatch("chat", tools.queue_stamp("chat")))

    async def test_tool_configs_write_grants_and_invalidation(self) -> None:
        from ragtime.desktop_tools import DesktopTools, ToolChoice

        cfg = SimpleNamespace(
            id="one",
            name="DB",
            tool_type=SimpleNamespace(value="postgres"),
            enabled=True,
            allow_write=True,
            description="Database",
            group_id="g",
            group_name="Group",
        )
        invalid = SimpleNamespace(id="bad", name="Bad", tool_type=SimpleNamespace(value="influxdb"), enabled=True)
        configs = [cfg, invalid]
        tools = DesktopTools(
            "owner",
            cast(Any, SimpleNamespace(list_folders=AsyncMock(return_value=[]))),
            cast(Any, SimpleNamespace(list=lambda: [])),
            tool_configs_loader=AsyncMock(return_value=configs),
        )
        self.assertEqual(await tools.choices(), {"toolconfig:one": "DB"})
        self.assertEqual(ToolChoice(ids=["toolconfig:one"]).write_ids, [])
        for writes in (["toolconfig:bad"], ["folder:x"], ["toolconfig:one", "toolconfig:bad"]):
            with self.assertRaisesRegex(ValueError, "Write access"):
                await tools.select("chat", ["toolconfig:one"], write_ids=writes)
        await tools.select("chat", ["toolconfig:one"], write_ids=["toolconfig:one"])
        self.assertEqual(await tools.for_chat("owner", "chat"), [])
        self.assertEqual(await tools.selected_tool_configs_for_chat("owner", "chat"), (["one"], frozenset({"one"})))
        stamp = tools.queue_stamp("chat")
        await tools.select("chat", ["toolconfig:one"])
        self.assertFalse(tools.can_dispatch("chat", stamp))
        await tools.select("chat", ["toolconfig:one"], write_ids=["toolconfig:one"])
        cfg.allow_write = False
        self.assertEqual(await tools.selected_tool_configs_for_chat("owner", "chat"), (["one"], frozenset()))
        with self.assertRaisesRegex(ValueError, "Write access"):
            await tools.select("chat", ["toolconfig:one"], write_ids=["toolconfig:one"])
        stamp = tools.queue_stamp("chat")
        tools.bump_tool_configs()
        self.assertFalse(tools.can_dispatch("chat", stamp))
        self.assertEqual((await tools.catalog("chat"))["write_ids"], [])
        cfg.enabled = False
        tools.bump_tool_configs()
        await tools.choices()
        cfg.enabled = True
        self.assertEqual(await tools.selected_tool_configs_for_chat("owner", "chat"), ([], frozenset()))

    async def test_legacy_company_scope_is_purged(self) -> None:
        import json

        from ragtime.desktop_tools import DesktopTools

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chat-scopes.json"
            path.write_text(json.dumps({"chat": "company:old", "vault": "pdm:old"}))
            tools = DesktopTools("owner", cast(Any, None), cast(Any, None), Path(directory))
            self.assertTrue(tools.can_open("chat"))
            self.assertFalse(tools.can_open("vault"))
            self.assertEqual(json.loads(path.read_text()), {"vault": "pdm:old"})

    async def test_mcp_revision_conflicts_and_local_queue_stamps(self) -> None:
        from fastapi import HTTPException

        from ragtime.desktop_tools import DesktopTools, ToolChoice, chat_tools, select_chat_tools

        item = "mcp:server:lookup"
        mcp = SimpleNamespace(
            revision=0,
            choices=lambda: {item: "Search"},
            list=lambda: [SimpleNamespace(id="server", name="Search", tools=[SimpleNamespace(name="lookup")])],
        )
        folders = SimpleNamespace(list_folders=AsyncMock(return_value=[]))
        tools = DesktopTools("owner", cast(Any, folders), cast(Any, SimpleNamespace(list=lambda: [{"id": "local", "name": "Local"}])))
        tools.mcp = mcp
        with patch("ragtime.desktop_tools._session", new_callable=AsyncMock, return_value=tools):
            view = await chat_tools(cast(Any, None), "chat")
            self.assertEqual(view["mcp_revision"], 0)
            for choice in (ToolChoice(ids=[item]), ToolChoice(ids=[item], mcp_revision=1)):
                with self.assertRaises(HTTPException) as error:
                    await select_chat_tools(cast(Any, None), "chat", choice)
                self.assertEqual(error.exception.status_code, 409)
                detail = cast(object, error.exception.detail)
                assert isinstance(detail, dict)
                self.assertEqual(detail["mcp_revision"], 0)
            await select_chat_tools(cast(Any, None), "chat", ToolChoice(ids=[item], mcp_revision=0))
            await select_chat_tools(cast(Any, None), "local", ToolChoice(ids=["connection:local"]))
            local_stamp = tools.queue_stamp("local")
            empty_stamp = tools.queue_stamp("empty")
            affected_stamp = tools.queue_stamp("chat")
            mcp.revision += 1
            self.assertTrue(tools.can_dispatch("local", local_stamp))
            self.assertTrue(tools.can_dispatch("empty", empty_stamp))
            self.assertFalse(tools.can_dispatch("chat", affected_stamp))
            with self.assertRaises(HTTPException) as error:
                await select_chat_tools(cast(Any, None), "chat", ToolChoice(ids=[item], mcp_revision=0))
            self.assertEqual(error.exception.status_code, 409)
            detail = cast(object, error.exception.detail)
            assert isinstance(detail, dict)
            self.assertEqual(detail["selected"], [])
            await select_chat_tools(cast(Any, None), "local", ToolChoice(ids=[]))

    async def test_mcp_revision_change_during_selection_is_rejected(self) -> None:
        from fastapi import HTTPException

        from ragtime.desktop_tools import DesktopTools, ToolChoice, select_chat_tools

        entered, resume = asyncio.Event(), asyncio.Event()
        item = "mcp:server:lookup"
        mcp = SimpleNamespace(
            revision=0,
            choices=lambda: {item: "Search"},
            list=lambda: [SimpleNamespace(id="server", name="Search", tools=[SimpleNamespace(name="lookup")])],
        )
        folders = SimpleNamespace(list_folders=AsyncMock(return_value=[]))
        tools = DesktopTools("owner", cast(Any, folders), cast(Any, SimpleNamespace(list=lambda: [])))
        tools.mcp = mcp
        original = tools.choices

        async def paused_choices(configs=None, **kwargs):
            options = await original(configs, **kwargs)
            if not entered.is_set():
                entered.set()
                await resume.wait()
            return options

        with patch("ragtime.desktop_tools._session", new_callable=AsyncMock, return_value=tools), patch.object(tools, "choices", paused_choices):
            pending = asyncio.create_task(select_chat_tools(cast(Any, None), "chat", ToolChoice(ids=[item], mcp_revision=0)))
            await asyncio.wait_for(entered.wait(), 5)
            mcp.revision += 1
            resume.set()
            with self.assertRaises(HTTPException) as error:
                await pending
        self.assertEqual(error.exception.status_code, 409)
        detail = cast(object, error.exception.detail)
        assert isinstance(detail, dict)
        self.assertEqual(detail["mcp_revision"], 1)
        self.assertEqual(detail["selected"], [])

    async def test_mcp_admission_rechecked_after_paused_setup_before_dispatch(self) -> None:
        from ragtime.desktop_tools import DesktopTools

        entered, resume = asyncio.Event(), asyncio.Event()
        item = "mcp:server:lookup"

        class Mcp:
            revision = 0
            dispatched = False

            def choices(self):
                return {item: "Search"}

            def description(self, item):
                return "Search"

            async def call(self, item, arguments, *, admitted):
                entered.set()
                await resume.wait()
                if not admitted():
                    raise ValueError("revoked")
                self.dispatched = True
                return {}

        folders = SimpleNamespace(list_folders=AsyncMock(return_value=[]))
        tools = DesktopTools("owner", cast(Any, folders), cast(Any, SimpleNamespace(list=lambda: [])))
        tools.mcp = Mcp()
        await tools.select("chat", [item], mcp_revision=0)
        tool = (await tools.for_chat("owner", "chat"))[0]
        pending = asyncio.create_task(tool.ainvoke({"arguments": {}}))
        await asyncio.wait_for(entered.wait(), 5)
        tools.mcp.revision += 1
        resume.set()
        await pending
        self.assertFalse(tools.mcp.dispatched)

    async def test_mcp_grants_view_resyncs_after_catalog_await(self) -> None:
        from ragtime.desktop_tools import DesktopTools, chat_tools

        item = "mcp:server:lookup"
        entered, resume = asyncio.Event(), asyncio.Event()
        mcp = SimpleNamespace(
            revision=0,
            choices=lambda: {item: "Search"},
            list=lambda: [SimpleNamespace(id="server", name="Search", tools=[SimpleNamespace(name="lookup")])],
        )
        folders = SimpleNamespace(list_folders=AsyncMock(return_value=[]))
        tools = DesktopTools("owner", cast(Any, folders), cast(Any, SimpleNamespace(list=lambda: [])))
        tools.mcp = mcp
        await tools.select("chat", [item], mcp_revision=0)
        original = tools.choices

        async def paused_choices(configs=None, **kwargs):
            choices = await original(configs, **kwargs)
            if not entered.is_set():
                entered.set()
                await resume.wait()
            return choices

        with patch("ragtime.desktop_tools._session", new_callable=AsyncMock, return_value=tools), patch.object(tools, "choices", paused_choices):
            pending = asyncio.create_task(chat_tools(cast(Any, None), "chat"))
            await asyncio.wait_for(entered.wait(), 5)
            mcp.revision += 1
            resume.set()
            view = await pending
        self.assertEqual(view["mcp_revision"], 1)
        self.assertEqual(view["selected"], [])

    async def test_mcp_grants_are_chat_scoped_and_invalidated_on_revision(self) -> None:
        from ragtime.desktop_tools import DesktopTools

        class Mcp:
            revision = 0
            calls = 0

            def choices(self):
                return {"mcp:server:lookup": "Search: lookup"}

            def list(self):
                return [SimpleNamespace(id="server", name="Search", tools=[SimpleNamespace(name="lookup")])]

            def description(self, item):
                return "Source: Search. Lookup records."

            async def call(self, item, arguments, *, admitted):
                self.calls += 1
                assert admitted()
                return {"item": item, "arguments": arguments}

        folders = SimpleNamespace(list_folders=AsyncMock(return_value=[]))
        tools = DesktopTools("owner", cast(Any, folders), cast(Any, SimpleNamespace(list=lambda: [])))
        tools.mcp = Mcp()
        item = "mcp:server:lookup"
        self.assertIn(item, await tools.choices())
        await tools.select("chat", [item], mcp_revision=0)
        self.assertEqual(await tools.for_chat("other", "chat"), [])
        self.assertEqual(await tools.for_chat("owner", "another"), [])
        tool = (await tools.for_chat("owner", "chat"))[0]
        self.assertIn('"value": 3', await tool.ainvoke({"arguments": {"value": 3}}))
        stamp = tools.queue_stamp("chat")
        tools.mcp.revision += 1
        self.assertFalse(tools.can_dispatch("chat", stamp))
        self.assertEqual(await tool.ainvoke({"arguments": {}}), "Access was revoked.")
        self.assertEqual(await tools.for_chat("owner", "chat"), [])
        await tools.select("chat", [item], mcp_revision=1)
        self.assertEqual((await tools.for_chat("owner", "chat"))[0].name, tool.name)

    async def test_mcp_call_rechecks_grant_and_sources_are_public(self) -> None:
        from ragtime.desktop_tools import DesktopTools, chat_tools

        entered, resume = asyncio.Event(), asyncio.Event()
        item = "mcp:server:tool:variant"

        class Mcp:
            revision = 0

            def choices(self):
                return {item: "Server: tool:variant"}

            def list(self):
                return [SimpleNamespace(id="server", name="Server", tools=[SimpleNamespace(name="tool:variant")])]

            def description(self, item):
                return "Source: Server"

            async def call(self, item, arguments, *, admitted):
                assert admitted()
                entered.set()
                await resume.wait()
                if not admitted():
                    raise ValueError("revoked")
                return {"secret": "must not escape"}

        folders = SimpleNamespace(list_folders=AsyncMock(return_value=[]))
        tools = DesktopTools("owner", cast(Any, folders), cast(Any, SimpleNamespace(list=lambda: [])))
        tools.mcp = Mcp()
        await tools.select("chat", [item], mcp_revision=0)
        with patch("ragtime.desktop_tools._session", new_callable=AsyncMock, return_value=tools):
            response = await chat_tools(cast(Any, None), "chat")
        self.assertEqual(response["sources"], {item: "Server"})
        tool = (await tools.for_chat("owner", "chat"))[0]
        pending = asyncio.create_task(tool.ainvoke({"arguments": {}}))
        await asyncio.wait_for(entered.wait(), 5)
        await tools.select("chat", [])
        resume.set()
        self.assertNotIn("must not escape", await pending)

    async def _folder_result_after_change(self, *, remove: bool) -> str:
        from ragtime.desktop_folders import DesktopFolders
        from ragtime.desktop_tools import DesktopTools

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "notes"
            source.mkdir()
            with patch("ragtime.desktop_folders.FolderStore"):
                folders = DesktopFolders(root / "profile", root, "unused")
            grant_id = folders.grants.grant(source)
            tools = DesktopTools("owner", folders, cast(Any, SimpleNamespace(list=lambda: [])))
            await tools.select("chat", [f"folder:{grant_id}"])
            tool = (await tools.for_chat("owner", "chat"))[0]
            entered, release = asyncio.Event(), asyncio.Event()
            real_choices = tools.choices
            count = 0

            async def choices() -> dict[str, str]:
                nonlocal count
                count += 1
                result = await real_choices()
                if count == 2:
                    entered.set()
                    await release.wait()
                return result

            with patch.object(tools, "choices", choices), patch.object(folders, "search", new_callable=AsyncMock, return_value=[{"content": "old text"}]):
                read = asyncio.create_task(tool.ainvoke({"query": "old"}))
                await asyncio.wait_for(entered.wait(), 5)
                if remove:
                    await folders.remove(grant_id)
                else:
                    folders.grants._selected.clear()
                    await folders.grant(source)
                release.set()
                return await read

    async def test_folder_tool_discards_search_after_renewal(self) -> None:
        self.assertEqual(await self._folder_result_after_change(remove=False), "This folder changed while Ragtime was reading it. Try again.")

    async def test_folder_tool_discards_search_after_removal(self) -> None:
        self.assertEqual(await self._folder_result_after_change(remove=True), "This folder changed while Ragtime was reading it. Try again.")

    async def test_folder_tool_drops_result_after_renewal_or_removal(self) -> None:
        from ragtime.desktop_folders import DesktopFolders
        from ragtime.desktop_tools import DesktopTools

        for action in ("renewal", "removal"):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                folder = root / "notes"
                folder.mkdir()
                folders = DesktopFolders(root / "profile", root, "unused")
                grant_id = folders.grants.grant(folder)
                tools = DesktopTools("owner", folders, cast(Any, SimpleNamespace(list=lambda: [])))
                await tools.select("chat", [f"folder:{grant_id}"])
                selected = await tools.for_chat("owner", "chat")
                choices = tools.choices
                entered, resume = asyncio.Event(), asyncio.Event()
                calls = 0

                async def paused_choices() -> dict[str, str]:
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        entered.set()
                        await resume.wait()
                    return await choices()

                with (
                    patch.object(tools, "choices", paused_choices),
                    patch.object(folders, "search", new_callable=AsyncMock, return_value=[{"content": "old secret"}]),
                    patch.object(folders.store, "remove"),
                ):
                    read = asyncio.create_task(selected[0].ainvoke({"query": "old"}))
                    await asyncio.wait_for(entered.wait(), 5)
                    if action == "renewal":
                        folders.grants._selected.clear()
                        await folders.grant(folder)
                    else:
                        await folders.remove(grant_id)
                    resume.set()
                    self.assertNotIn("old secret", await read)

    async def test_folder_tool_asks_to_reselect_unproven_folder(self) -> None:
        from ragtime.desktop_folder_grants import GrantIdentityError
        from ragtime.desktop_tools import DesktopTools

        def refuse(_id: str) -> None:
            raise GrantIdentityError("changed")

        folders = SimpleNamespace(
            list_folders=AsyncMock(return_value=[{"id": "folder-A", "label": "Parts"}]),
            revision=lambda _id: 0,
            grants=SimpleNamespace(require_current=refuse),
            search=AsyncMock(),
        )
        tools = DesktopTools("owner", cast(Any, folders), cast(Any, SimpleNamespace(list=lambda: [])))
        await tools.select("chat", ["folder:folder-A"])
        selected = await tools.for_chat("owner", "chat")
        self.assertEqual(await selected[0].ainvoke({"query": "part"}), "Select this folder again in Ragtime to keep using its index.")
        folders.search.assert_not_awaited()

    async def test_locked_chats_are_excluded_before_page_limit_and_count(self) -> None:
        from ragtime.desktop_tools import DesktopTools
        from ragtime.indexer import routes

        tools = DesktopTools("owner", cast(Any, SimpleNamespace(list_folders=AsyncMock(return_value=[]))), cast(Any, SimpleNamespace(list=lambda: [])))
        tools.vault = ("Design", "id")
        await tools.select("locked", ["pdm:vault"])
        tools.vault = None
        user = SimpleNamespace(id="owner", role="user")
        rows = [SimpleNamespace(id="locked"), SimpleNamespace(id="visible")]

        async def visible(**options: Any) -> list:
            return [row for row in rows if row.id not in options.get("excluded_ids", [])][: options.get("limit")]

        async def count(**options: Any) -> int:
            return len(await visible(**options))

        with (
            patch.object(routes, "desktop_launch", return_value=object()),
            patch.object(routes.rag, "desktop_tools", tools, create=True),
            patch.object(routes, "_authorize_conversation_release", new=AsyncMock()),
            patch.object(routes.repository, "list_conversation_summaries", side_effect=visible),
            patch.object(routes.repository, "count_conversations", side_effect=count),
        ):
            page = await routes.list_conversation_summaries(user=cast(Any, user), limit=1)
            self.assertEqual([row.id for row in page], ["visible"])
            self.assertEqual((await routes.count_conversations(user=cast(Any, user))).count, 1)

    async def test_another_chat_cannot_invalidate_an_unrelated_running_read(self) -> None:
        from ragtime.desktop_tools import DesktopTools

        folders = SimpleNamespace(list_folders=AsyncMock(return_value=[{"id": "a", "label": "one"}]))
        tools = DesktopTools("owner", cast(Any, folders), cast(Any, SimpleNamespace(list=lambda: [])))
        await tools.select("A", ["folder:a"])
        stamp = tools.queue_stamp("A")
        await tools.select("B", ["folder:a"])
        self.assertTrue(tools.can_dispatch("A", stamp))

    async def test_scoped_history_requires_the_same_confirmed_vault_identity_after_restart(self) -> None:
        import tempfile
        from pathlib import Path

        from ragtime.desktop_tools import DesktopTools

        with tempfile.TemporaryDirectory() as directory:
            folders = cast(Any, SimpleNamespace(list_folders=AsyncMock(return_value=[])))
            connections = cast(Any, SimpleNamespace(list=lambda: []))
            tools = DesktopTools("owner", folders, connections, Path(directory))
            tools.vault = ("Design", "identity-one")
            await tools.select("chat", ["pdm:vault"])
            restarted = DesktopTools("owner", folders, connections, Path(directory))
            self.assertFalse(restarted.can_open("chat"))
            restarted.vault = ("Design", "identity-two")
            self.assertFalse(restarted.can_open("chat"))
            restarted.vault = ("Design", "identity-one")
            self.assertTrue(restarted.can_open("chat"))
            self.assertTrue(restarted.can_open("ordinary"))

    async def test_revocation_during_final_catalog_check_withholds_completed_export(self) -> None:
        from ragtime.desktop_tools import DesktopTools

        folders = SimpleNamespace(list_folders=AsyncMock(return_value=[]))
        tools = DesktopTools("owner", cast(Any, folders), cast(Any, SimpleNamespace(list=lambda: [])))
        tools.document = "A.sldprt"
        tools.engineering = SimpleNamespace(execute=AsyncMock(return_value={"ok": True, "result": {"name": "private result"}}))
        await tools.select("chat", ["cad:part"])
        (selected,) = await tools.for_chat("owner", "chat")
        remaining = 2

        async def revoke_while_listing() -> list:
            nonlocal remaining
            remaining -= 1
            if not remaining:
                tools.clear()
            return []

        folders.list_folders.side_effect = revoke_while_listing
        output = await selected.ainvoke({"operation": "model.summary"})
        self.assertNotIn("private result", output)
        self.assertEqual(remaining, 0)

    async def test_identity_change_during_catalog_read_cannot_publish_old_tools(self) -> None:
        from ragtime.desktop_tools import DesktopTools

        folders = SimpleNamespace(list_folders=AsyncMock(return_value=[]))
        tools = DesktopTools("owner", cast(Any, folders), cast(Any, SimpleNamespace(list=lambda: [])))
        tools.vault = ("one", "first")
        await tools.select("chat", ["pdm:vault"])
        snapshot = tools.queue_stamp("chat")

        async def change_identity() -> list:
            tools.clear()
            tools.vault = ("two", "second")
            return []

        folders.list_folders.side_effect = change_identity
        self.assertEqual(await tools.for_chat("owner", "chat", snapshot), [])

    async def test_signed_out_vault_invalidates_chat_and_pending_but_busy_does_not(self) -> None:
        from ragtime.desktop_tools import DesktopTools

        tools = DesktopTools("owner", cast(Any, SimpleNamespace(list_folders=AsyncMock(return_value=[]))), cast(Any, SimpleNamespace(list=lambda: [])))
        tools.vault = ("one", "first")
        tools.engineering = SimpleNamespace(
            execute=AsyncMock(
                side_effect=[
                    {"ok": False, "error": {"code": "host_busy"}},
                    {"ok": False, "error": {"code": "pdm_signed_out"}},
                ]
            ),
            revoke_vault=lambda: None,
        )
        await tools.select("chat", ["pdm:vault"])
        stamp = tools.queue_stamp("chat")
        (tool,) = await tools.for_chat("owner", "chat")
        await tool.ainvoke({"operation": "pdm.search", "arguments": {"query": "fixture"}})
        self.assertTrue(tools.can_dispatch("chat", stamp))
        await tool.ainvoke({"operation": "pdm.search", "arguments": {"query": "fixture"}})
        self.assertFalse(tools.can_dispatch("chat", stamp))
        self.assertIsNone(tools.vault)

    async def test_recheck_after_claim_rejects_a_switched_grant_even_when_model_matches(self) -> None:
        from fastapi import HTTPException

        from ragtime.indexer import routes

        conversation = SimpleNamespace(model="same")
        admission = SimpleNamespace(conversation=conversation, desktop_grant="expired", resolved_model="same")
        tools = SimpleNamespace(can_dispatch=lambda _id, stamp: stamp == "new")
        with (
            patch.object(routes, "desktop_launch", return_value=object()),
            patch.object(routes.rag, "desktop_tools", tools),
            patch.object(routes, "_create_background_chat_task_after_user_message", AsyncMock()) as start,
            self.assertRaises(HTTPException) as denied,
        ):
            await routes._start_claimed_queue_task("chat", SimpleNamespace(message="test"), "task", cast(Any, admission), cast(Any, conversation))
        self.assertEqual(denied.exception.status_code, 409)
        start.assert_not_awaited()

    async def test_queued_turn_cannot_use_a_new_selection_or_a_new_session(self) -> None:
        from ragtime.desktop_tools import DesktopTools

        def session() -> DesktopTools:
            return DesktopTools("owner", cast(Any, SimpleNamespace(list_folders=AsyncMock(return_value=[]))), cast(Any, SimpleNamespace(list=lambda: [])))

        tools = session()
        tools.vault = ("one", "first")
        await tools.select("chat", ["pdm:vault"])
        snapshot = tools.queue_stamp("chat")
        self.assertTrue(tools.can_dispatch("chat", snapshot))
        tools.vault = ("two", "second")
        with self.assertRaises(ValueError):
            await tools.select("chat", ["pdm:vault"])
        self.assertFalse(tools.can_dispatch("chat", snapshot))
        self.assertFalse(session().can_dispatch("chat", snapshot))

    async def test_switching_vault_invalidates_already_constructed_chat_tool(self) -> None:
        from ragtime.desktop_tools import DesktopTools

        tools = DesktopTools("owner", cast(Any, SimpleNamespace(list_folders=AsyncMock(return_value=[]))), cast(Any, SimpleNamespace(list=lambda: [])))
        tools.engineering = SimpleNamespace(execute=AsyncMock(return_value={"ok": True, "result": {"name": "other account"}}))
        tools.vault = ("vault", "first")
        await tools.select("chat", ["pdm:vault"])
        (stale,) = await tools.for_chat("owner", "chat")
        tools.vault = ("vault", "second")
        tools.clear()
        await tools.select("other-chat", ["pdm:vault"])
        self.assertNotIn("other account", await stale.ainvoke({"operation": "pdm.search", "arguments": {"query": "fixture"}}))
        tools.engineering.execute.assert_not_awaited()

    async def test_available_only_after_explicit_chat_grant_and_checked_again_at_dispatch(self) -> None:
        from ragtime.desktop_tools import DesktopTools

        folders = SimpleNamespace(
            list_folders=AsyncMock(return_value=[{"id": "folder-A", "label": "Parts"}]),
            revision=lambda _id: 0,
            search=AsyncMock(return_value=[{"path": "part.txt", "content": "fixture part"}]),
            grants=SimpleNamespace(require_current=lambda _id: None),
        )
        tools = DesktopTools("owner", cast(Any, folders), cast(Any, SimpleNamespace(list=lambda: [])))
        self.assertEqual(await tools.for_chat("owner", "chat-1"), [])
        await tools.select("chat-1", ["folder:folder-A"])
        self.assertEqual(await tools.for_chat("other", "chat-1"), [])
        self.assertEqual(await tools.for_chat("owner", "chat-2"), [])
        selected = await tools.for_chat("owner", "chat-1")
        self.assertEqual(len(selected), 1)
        self.assertIn("fixture part", await selected[0].ainvoke({"query": "fixture"}))
        await tools.select("chat-1", [])
        self.assertNotIn("fixture part", await selected[0].ainvoke({"query": "fixture"}))
        with self.assertRaises(ValueError):
            await tools.select("chat-1", ["unknown:stale"])

    async def test_read_wrapper_rejects_selection_actions_and_stale_connection_ids(self) -> None:
        from ragtime.desktop_tools import DesktopTools

        configs = [{"id": "id1", "name": "Fixture", "kind": "http"}]
        network = SimpleNamespace(list=lambda: configs, read=AsyncMock(return_value={"content": "fixture"}))
        tools = DesktopTools("owner", cast(Any, SimpleNamespace(list_folders=AsyncMock(return_value=[]))), cast(Any, network))
        await tools.select("chat-1", ["connection:id1"])
        (selected,) = await tools.for_chat("owner", "chat-1")
        configs.clear()
        self.assertNotIn("fixture", await selected.ainvoke({"arguments": {}}))
        network.read.assert_not_awaited()

    async def test_hosted_schema_ref_is_rejected_without_network_io(self) -> None:
        from ragtime.desktop_tools import DesktopTools

        schema = {"$ref": "http://127.0.0.1:9/schema.json"}
        item = {"kind": "tool_config", "item_id": "one", "name": "Remote", "effective_allow_write": False, "read_input_schema": schema}
        server = {"id": "server", "host": "example.com", "state": "online", "items": [item]}
        tools = DesktopTools("owner", cast(Any, SimpleNamespace(list_folders=AsyncMock(return_value=[]))), cast(Any, SimpleNamespace(list=lambda: [])))
        manager = SimpleNamespace(list_views=lambda: [server], call_item=AsyncMock(return_value="ok"))
        tools.paired_servers = manager
        await tools.select("chat", ["hosted:server:tool:one"])
        (tool,) = await tools.for_chat("owner", "chat")
        with patch("urllib.request.urlopen", side_effect=AssertionError("network I/O")) as urlopen:
            output = await tool.ainvoke({"anything": 1})
        self.assertEqual(output, "Invalid arguments: schema reference could not be resolved.")
        urlopen.assert_not_called()
        manager.call_item.assert_not_awaited()

    async def test_catalog_ignores_servers_paired_while_groups_load(self) -> None:
        from ragtime.desktop_tools import DesktopTools

        item_a = {"kind": "tool_config", "item_id": "a", "name": "Alpha", "group_id": None, "effective_allow_write": False}
        item_b = {"kind": "tool_config", "item_id": "b", "name": "Beta", "group_id": None, "effective_allow_write": False}
        server_a = {"id": "server-a", "host": "a.example", "origin": "https://a.example", "state": "online", "items": [item_a]}
        server_b = {"id": "server-b", "host": "b.example", "origin": "https://b.example", "state": "online", "items": [item_b]}
        servers = [server_a]
        entered, resume = asyncio.Event(), asyncio.Event()

        async def groups() -> list:
            entered.set()
            await resume.wait()
            return []

        tools = DesktopTools(
            "owner",
            cast(Any, SimpleNamespace(list_folders=AsyncMock(return_value=[]))),
            cast(Any, SimpleNamespace(list=lambda: [])),
            tool_groups_loader=groups,
        )
        tools.paired_servers = SimpleNamespace(list_views=lambda: list(servers))
        await tools.select("chat", ["hosted:server-a:tool:a"])
        pending = asyncio.create_task(tools.catalog("chat"))
        await asyncio.wait_for(entered.wait(), 5)
        servers.append(server_b)
        resume.set()
        view = await pending
        rows = {row["id"]: row for row in view["catalog"]}
        self.assertEqual(set(rows), {"hosted:server-a:tool:a"})
        row = rows["hosted:server-a:tool:a"]
        self.assertEqual((row["name"], row["source_label"], row["server_id"], row["available"]), ("Alpha", "a.example", "server-a", True))


class DesktopGitToolsTests(unittest.IsolatedAsyncioTestCase):
    def _git(self) -> SimpleNamespace:
        rows = [{"id": "repo-1", "label": "docs", "branch": "main"}]
        revisions = {"repo-1": 0}

        async def list_for_tools() -> list[dict[str, Any]]:
            return list(rows)

        return SimpleNamespace(
            rows=rows,
            revisions=revisions,
            list_for_tools=list_for_tools,
            revision=lambda source_id: revisions.get(source_id, 0),
            search=AsyncMock(
                return_value=[
                    {"path": "README.md", "content": "hello docs"},
                    {"path": "src/app.py", "content": "def run(): return 'docs'", "kind": "code"},
                ]
            ),
        )

    def _tools(self, git: SimpleNamespace) -> Any:
        from ragtime.desktop_tools import DesktopTools

        folders = cast(Any, SimpleNamespace(list_folders=AsyncMock(return_value=[])))
        return DesktopTools(
            "owner",
            folders,
            cast(Any, SimpleNamespace(list=lambda: [])),
            git_sources=git,
        )

    async def test_git_source_is_unselected_until_chosen_and_listed(self) -> None:
        git = self._git()
        tools = self._tools(git)
        self.assertEqual((await tools.choices())["git:repo-1"], "Git: docs (main)")
        self.assertEqual(await tools.for_chat("owner", "chat"), [])
        await tools.select("chat", ["git:repo-1"])
        self.assertEqual(len(await tools.for_chat("owner", "chat")), 1)
        if hasattr(tools, "catalog"):
            entries = {item["id"]: item for item in (await tools.catalog("chat"))["catalog"]}
            entry = entries["git:repo-1"]
            self.assertEqual(entry["name"], "Git: docs (main)")
            self.assertEqual(entry["group_id"], "desktop:git")
            self.assertEqual(entry["group_name"], "Git Repositories")
            self.assertEqual(entry["tool_type"], "git_index")
            self.assertFalse(entry["allow_write"])

    async def test_git_tool_searches_and_returns_text_and_code_hits(self) -> None:
        git = self._git()
        tools = self._tools(git)
        await tools.select("chat", ["git:repo-1"])
        (tool,) = await tools.for_chat("owner", "chat")
        output = await tool.ainvoke({"query": "query"})
        git.search.assert_awaited_once_with("query", "repo-1", 5, local=False)
        self.assertIn("README.md", output)
        self.assertIn("hello docs", output)
        self.assertIn("src/app.py", output)
        self.assertIn("def run()", output)

    async def test_git_removal_revokes_access_immediately(self) -> None:
        git = self._git()
        tools = self._tools(git)
        await tools.select("chat", ["git:repo-1"])
        (tool,) = await tools.for_chat("owner", "chat")
        tools.remove_choice("git:repo-1")
        self.assertEqual(await tool.ainvoke({"query": "query"}), "Access was revoked.")
        await tools.select("chat", ["git:repo-1"])
        (tool,) = await tools.for_chat("owner", "chat")
        git.rows.clear()
        self.assertEqual(await tool.ainvoke({"query": "query"}), "Access was revoked.")
        git.search.assert_not_awaited()

    async def test_git_revision_change_mid_read_withholds_result(self) -> None:
        git = self._git()

        async def search(query: str, source_id: str, limit: int, *, local: bool) -> list[dict[str, Any]]:
            git.revisions["repo-1"] += 1
            return [{"path": "README.md", "content": "stale docs"}]

        git.search = AsyncMock(side_effect=search)
        tools = self._tools(git)
        await tools.select("chat", ["git:repo-1"])
        (tool,) = await tools.for_chat("owner", "chat")
        output = await tool.ainvoke({"query": "query"})
        self.assertEqual(output, "This repository changed while Ragtime was reading it. Try again.")
        self.assertNotIn("stale docs", output)
