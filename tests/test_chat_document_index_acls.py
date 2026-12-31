"""Chat and workspace requests must expose only the document indexes the caller may use."""

import json
from types import SimpleNamespace
from typing import Any
from unittest import IsolatedAsyncioTestCase, mock

from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from ragtime.rag import components
from ragtime.rag.components import RAGComponents

PUBLIC = "alpha-public-docs"
PRIVATE = "beta-secret-docs"
PUBLIC_SEARCH_TOOL = "search_alpha_public_docs"
PRIVATE_SEARCH_TOOL = "search_beta_secret_docs"
DOCUMENT_TOOL_NAMES = {"search_knowledge", "read_file_from_index", "list_files_in_index", "search_git_history"}


class _NoArgs(BaseModel):
    pass


def _noop(**_kwargs) -> str:
    return ""


def _tool(name: str) -> StructuredTool:
    return StructuredTool.from_function(func=_noop, name=name, description=f"{name} test tool", args_schema=_NoArgs)


def _runtime_tools() -> list[StructuredTool]:
    names = [
        "search_knowledge",
        "read_file_from_index",
        "list_files_in_index",
        "search_git_history",
        PUBLIC_SEARCH_TOOL,
        PRIVATE_SEARCH_TOOL,
        "query_docs_db",
    ]
    return [_tool(name) for name in names]


def _fake_filter(grants: dict[str, set[str]]):
    async def filter_names(*, subject=None, user_id=None, is_admin=False, surface, index_names, **_kwargs):
        principal = subject.user_id if subject is not None else user_id
        allowed = grants.get(principal or "", set())
        return [name for name in index_names if name in allowed]

    return filter_names


def _build_rag() -> RAGComponents:
    rag = RAGComponents()
    rag._app_settings = {"aggregate_search": True, "search_results_k": 5, "search_use_mmr": False, "search_mmr_lambda": 0.5}
    rag._index_metadata = [
        {"name": PUBLIC, "description": f"Public manuals in {PUBLIC}", "enabled": True, "source_type": "upload"},
        {"name": PRIVATE, "description": f"Private payroll in {PRIVATE}", "enabled": True, "source_type": "upload"},
    ]
    rag.faiss_dbs = {}
    rag.retrievers = {PUBLIC: SimpleNamespace(), PRIVATE: SimpleNamespace()}
    rag._tool_configs = []
    return rag


class RequestDocumentIndexAclTests(IsolatedAsyncioTestCase):
    async def _apply(self, rag: RAGComponents, grants: dict[str, set[str]], **kwargs):
        options: dict[str, Any] = {
            "request_user_id": "alice",
            "request_is_admin": False,
            "current_user_context": {"user_id": "alice"},
            "workspace_id": "",
        }
        options.update(kwargs)
        with (
            mock.patch.object(components, "filter_index_names_by_access", side_effect=_fake_filter(grants)),
            mock.patch.object(components, "desktop_launch", return_value=None),
            mock.patch.object(rag, "_create_git_history_tools", mock.AsyncMock(return_value=[])),
        ):
            return await rag._apply_request_document_index_acls(_runtime_tools(), **options)

    async def test_denied_user_loses_every_document_index_tool(self):
        rag = _build_rag()

        tools, allowed = await self._apply(rag, {"alice": set()})

        names = {tool.name for tool in tools}
        self.assertEqual(allowed, [])
        self.assertFalse(names & DOCUMENT_TOOL_NAMES)
        self.assertFalse({PUBLIC_SEARCH_TOOL, PRIVATE_SEARCH_TOOL} & names)
        self.assertIn("query_docs_db", names)

    async def test_partial_grant_hides_denied_index_from_aggregate_and_file_tools(self):
        rag = _build_rag()

        tools, allowed = await self._apply(rag, {"alice": {PUBLIC}})

        by_name = {tool.name: tool for tool in tools}
        self.assertEqual(allowed, [PUBLIC])
        self.assertNotIn(PRIVATE_SEARCH_TOOL, by_name)
        knowledge_index_desc = by_name["search_knowledge"].args_schema.model_fields["index_name"].description
        self.assertIn(PUBLIC, knowledge_index_desc)
        self.assertNotIn(PRIVATE, knowledge_index_desc)
        file_index_desc = by_name["read_file_from_index"].args_schema.model_fields["index_name"].description
        self.assertIn(PUBLIC, file_index_desc)
        self.assertNotIn(PRIVATE, file_index_desc)

    async def test_per_index_mode_drops_tools_for_denied_indexes(self):
        rag = _build_rag()
        assert rag._app_settings is not None
        rag._app_settings["aggregate_search"] = False

        tools, allowed = await self._apply(rag, {"alice": {PUBLIC}})

        names = {tool.name for tool in tools}
        self.assertEqual(allowed, [PUBLIC])
        self.assertIn(PUBLIC_SEARCH_TOOL, names)
        self.assertNotIn(PRIVATE_SEARCH_TOOL, names)
        self.assertNotIn("search_knowledge", names)

    async def test_service_baseline_keeps_full_document_access(self):
        rag = _build_rag()
        original = [tool.name for tool in _runtime_tools()]

        tools, allowed = await self._apply(rag, {}, request_user_id="", current_user_context=None, workspace_id="")

        self.assertIsNone(allowed)
        self.assertEqual([tool.name for tool in tools], original)

    async def test_workspace_owner_denial_intersects_caller_grants(self):
        rag = _build_rag()
        grants = {"alice": {PUBLIC, PRIVATE}, "owner": {PUBLIC}}
        workspace = SimpleNamespace(owner_user_id="owner")

        with (
            mock.patch.object(components.userspace_service, "get_workspace", mock.AsyncMock(return_value=workspace)),
            mock.patch.object(
                components.userspace_service,
                "_resolve_workspace_owner_principal",
                mock.AsyncMock(return_value=("owner", False)),
            ),
        ):
            tools, allowed = await self._apply(rag, grants, workspace_id="ws-1")

        names = {tool.name for tool in tools}
        self.assertEqual(allowed, [PUBLIC])
        self.assertNotIn(PRIVATE_SEARCH_TOOL, names)

    async def test_request_prompt_lists_only_allowed_index_names_per_user(self):
        rag = _build_rag()

        public_prompt = rag._build_request_system_prompt(
            is_ui=False,
            mode="chat",
            allowed_tool_config_ids=None,
            runtime_tools=[],
            allowed_document_index_names=[PUBLIC],
        )
        private_prompt = rag._build_request_system_prompt(
            is_ui=False,
            mode="chat",
            allowed_tool_config_ids=None,
            runtime_tools=[],
            allowed_document_index_names=[PRIVATE],
        )

        self.assertIn(PUBLIC, public_prompt)
        self.assertNotIn(PRIVATE, public_prompt)
        self.assertIn(PRIVATE, private_prompt)
        self.assertNotIn(PUBLIC, private_prompt)

    async def _apply_to(self, rag: RAGComponents, runtime_tools: list[StructuredTool], grants: dict[str, set[str]]):
        with (
            mock.patch.object(components, "filter_index_names_by_access", side_effect=_fake_filter(grants)),
            mock.patch.object(components, "desktop_launch", return_value=None),
            mock.patch.object(rag, "_create_git_history_tools", mock.AsyncMock(return_value=[])),
        ):
            return await rag._apply_request_document_index_acls(
                runtime_tools,
                request_user_id="alice",
                request_is_admin=False,
                current_user_context={"user_id": "alice"},
                workspace_id="",
            )

    async def test_denied_document_tool_is_removed_when_configured_tool_shares_its_name(self):
        rag = _build_rag()
        assert rag._app_settings is not None
        rag._app_settings["aggregate_search"] = False
        rag._index_metadata = [{"name": "eng", "description": "Engineering docs", "enabled": True, "source_type": "upload"}]
        rag.retrievers = {"eng": SimpleNamespace()}
        document_tool = next(tool for tool in rag._create_per_index_search_tools(["eng"]) if tool.name == "search_eng")
        configured_tool = _tool("search_eng")
        rag._tool_configs = [{"id": "cfg-eng", "name": "Eng Tool", "tool_type": "postgres"}]

        with mock.patch.object(rag, "_derive_config_tool_names", return_value={"search_eng"}):
            tools, allowed = await self._apply_to(rag, [document_tool, configured_tool], {"alice": set()})

        self.assertEqual(allowed, [])
        self.assertEqual(len(tools), 1)
        self.assertIs(tools[0], configured_tool)


SOLIDWORKS_TOOL = "solidworks_drawing"
SALES_QUERY_TOOL = "query_sales"
PDM_A = "pdm-a"
PDM_B = "pdm-b"
TOOL_NAME_BY_TYPE = {"solidworks": SOLIDWORKS_TOOL, "postgres": SALES_QUERY_TOOL}


def _solidworks_config() -> dict:
    return {
        "id": "sw-1",
        "name": "Drawing",
        "tool_type": "solidworks",
        "enabled": True,
        "allow_write": True,
        "connection_config": {
            "allow_scripts": True,
            "pdm_links": [
                {"pdm_tool_id": PDM_A, "allow_write": True, "approved_folders": ["\\Vault"]},
                {"pdm_tool_id": PDM_B, "allow_write": True, "approved_folders": ["\\Other"]},
            ],
        },
    }


def _pdm_config(tool_id: str, name: str) -> dict:
    return {"id": tool_id, "name": name, "tool_type": "solidworks_pdm", "enabled": True, "allow_write": True, "connection_config": {}}


def _sales_config() -> dict:
    return {"id": "pg-1", "name": "Sales", "tool_type": "postgres", "enabled": True, "allow_write": True, "connection_config": {}}


async def _rebuild_from_config(config: dict) -> list[StructuredTool]:
    return [_tool(TOOL_NAME_BY_TYPE[config["tool_type"]])]


def _rebuilt_configs(rebuild: mock.AsyncMock) -> dict[str, dict]:
    return {call.args[0]["tool_type"]: call.args[0] for call in rebuild.await_args_list}


def _chat_rag() -> RAGComponents:
    rag = RAGComponents()
    rag._app_settings = {"max_tool_output_chars": 0}
    rag._tool_configs = [_solidworks_config(), _pdm_config(PDM_A, "Vault A"), _pdm_config(PDM_B, "Vault B"), _sales_config()]
    return rag


async def _run_chat_overrides(
    rag: RAGComponents,
    runtime_tools: list[StructuredTool],
    *,
    access: dict[str, str] | None = None,
    resolve: mock.AsyncMock | None = None,
    rebuild: mock.AsyncMock | None = None,
    conversation_id: str | None = "conv-1",
    user_id: str = "alice",
    is_admin: bool = False,
    workspace_id: str | None = None,
    owner_id: str = "alice",
) -> tuple[list[Any], mock.AsyncMock, mock.AsyncMock]:
    resolve = resolve or mock.AsyncMock(return_value=access or {})
    rebuild = rebuild or mock.AsyncMock(side_effect=_rebuild_from_config)
    fake_db = SimpleNamespace(conversationtooloption=SimpleNamespace(find_many=mock.AsyncMock(return_value=[])))
    with (
        mock.patch.object(components, "resolve_tool_access", resolve),
        mock.patch.object(components, "desktop_launch", return_value=None),
        mock.patch.object(components, "get_db", mock.AsyncMock(return_value=fake_db)),
        mock.patch.object(components.userspace_service, "get_workspace", mock.AsyncMock(return_value=SimpleNamespace(owner_user_id=owner_id))),
        mock.patch.object(
            components.userspace_service,
            "_resolve_workspace_owner_principal",
            mock.AsyncMock(return_value=(owner_id, False)),
        ),
        mock.patch.object(rag, "build_tools_from_runtime_config", rebuild),
    ):
        tools = await rag._apply_conversation_tool_overrides(
            conversation_id,
            runtime_tools,
            user_id=user_id,
            is_admin=is_admin,
            workspace_id=workspace_id,
        )
    return tools, rebuild, resolve


class ChatWriteCeilingTests(IsolatedAsyncioTestCase):
    def _build_rag(self) -> RAGComponents:
        return _chat_rag()

    async def _apply(
        self,
        rag: RAGComponents,
        *,
        access: dict[str, str],
        conversation_id: str | None = "conv-1",
        user_id: str = "alice",
        is_admin: bool = False,
    ) -> tuple[mock.AsyncMock, mock.AsyncMock]:
        resolve = mock.AsyncMock(return_value=access)
        rebuild = mock.AsyncMock(side_effect=_rebuild_from_config)
        fake_db = SimpleNamespace(conversationtooloption=SimpleNamespace(find_many=mock.AsyncMock(return_value=[])))
        with (
            mock.patch.object(components, "resolve_tool_access", resolve),
            mock.patch.object(components, "desktop_launch", return_value=None),
            mock.patch.object(components, "get_db", mock.AsyncMock(return_value=fake_db)),
            mock.patch.object(rag, "build_tools_from_runtime_config", rebuild),
        ):
            await rag._apply_conversation_tool_overrides(
                conversation_id,
                [_tool(SOLIDWORKS_TOOL), _tool(SALES_QUERY_TOOL)],
                user_id=user_id,
                is_admin=is_admin,
            )
        return rebuild, resolve

    async def test_read_only_chat_caller_is_capped_without_conversation_option_rows(self):
        rag = self._build_rag()

        rebuild, resolve = await self._apply(rag, access={"sw-1": "read", PDM_A: "read", PDM_B: "deny", "pg-1": "read"})

        assert resolve.await_args is not None
        self.assertIn(PDM_B, resolve.await_args.kwargs["tool_config_ids"])
        configs = _rebuilt_configs(rebuild)
        solidworks = configs["solidworks"]
        self.assertIs(solidworks["allow_write"], False)
        self.assertIs(solidworks["_caller_read_only"], True)
        self.assertIs(solidworks["connection_config"]["allow_scripts"], False)
        self.assertEqual(solidworks["_authorized_pdm_tool_ids"], frozenset({PDM_A}))
        self.assertEqual(solidworks["_writable_pdm_tool_ids"], frozenset())
        self.assertIs(configs["postgres"]["allow_write"], False)

    async def test_shared_chat_visitor_without_conversation_is_capped(self):
        rag = self._build_rag()

        rebuild, _ = await self._apply(
            rag,
            access={"sw-1": "read", PDM_A: "read", PDM_B: "deny", "pg-1": "read"},
            conversation_id=None,
            user_id="owner",
        )

        configs = _rebuilt_configs(rebuild)
        self.assertIs(configs["postgres"]["allow_write"], False)
        self.assertIs(configs["solidworks"]["connection_config"]["allow_scripts"], False)
        self.assertEqual(configs["solidworks"]["_authorized_pdm_tool_ids"], frozenset({PDM_A}))

    async def test_read_write_chat_caller_keeps_write_and_only_authorized_vault_a(self):
        rag = self._build_rag()

        rebuild, _ = await self._apply(rag, access={"sw-1": "read_write", PDM_A: "read_write", PDM_B: "deny", "pg-1": "read_write"})

        configs = _rebuilt_configs(rebuild)
        self.assertIs(configs["solidworks"]["allow_write"], True)
        self.assertIs(configs["solidworks"]["connection_config"]["allow_scripts"], True)
        self.assertEqual(configs["solidworks"]["_authorized_pdm_tool_ids"], frozenset({PDM_A}))
        self.assertEqual(configs["solidworks"]["_writable_pdm_tool_ids"], frozenset({PDM_A}))
        self.assertNotIn("postgres", configs)

    async def test_admin_without_conversation_option_rows_keeps_runtime_tools_unchanged(self):
        rag = self._build_rag()

        rebuild, _ = await self._apply(rag, access={}, is_admin=True)

        rebuild.assert_not_awaited()


READ_ONLY_CHAT_ACCESS = {"sw-1": "read", PDM_A: "read", PDM_B: "deny", "pg-1": "read"}
STORED_PDM_SETTINGS = {
    "enabled": True,
    "allow_write": True,
    "pdm_links": [
        {"pdm_tool_id": PDM_A, "allow_write": True, "approved_folders": ["\\Vault"]},
        {"pdm_tool_id": PDM_B, "allow_write": True, "approved_folders": ["\\Other"]},
    ],
}


class _ToolTypeValue(str):
    """Stands in for the ToolType enum: compares as a string and exposes ``.value``."""

    @property
    def value(self) -> str:
        return str(self)


def _pdm_record(vault: str) -> SimpleNamespace:
    return SimpleNamespace(tool_type=_ToolTypeValue("solidworks_pdm"), enabled=True, name=vault, connection_config={"database": vault})


PDM_RECORDS = {PDM_A: _pdm_record("Vault A"), PDM_B: _pdm_record("Vault B")}


def _linked_pdm_record(tool_id: str) -> SimpleNamespace | None:
    return PDM_RECORDS.get(tool_id)


class ChatSolidworksExecutionTests(IsolatedAsyncioTestCase):
    """Invoke the rebuilt Chat SolidWorks tool through the real SolidworksService.execute."""

    async def _invoke(
        self,
        *,
        operation: str,
        arguments: dict[str, Any],
        access: dict[str, str] = READ_ONLY_CHAT_ACCESS,
        **run_kwargs: Any,
    ) -> dict[str, Any]:
        rag = _chat_rag()
        real_build = rag.build_tools_from_runtime_config
        with (
            mock.patch.object(components.repository, "get_tool_config", mock.AsyncMock(side_effect=_linked_pdm_record)),
            mock.patch("ragtime.solidworks.pdm_link.load_stored_pdm_settings", mock.AsyncMock(return_value=STORED_PDM_SETTINGS)),
        ):
            tools, _, _ = await _run_chat_overrides(
                rag,
                [_tool(SOLIDWORKS_TOOL)],
                access=access,
                rebuild=mock.AsyncMock(side_effect=real_build),
                **run_kwargs,
            )
            tool = next(tool for tool in tools if tool.name == SOLIDWORKS_TOOL)
            return json.loads(await tool.ainvoke({"operation": operation, "arguments": arguments}))

    async def test_read_only_chat_caller_cannot_run_scripts_on_rebuilt_tool(self):
        result = await self._invoke(operation="script.run", arguments={"source": "x", "purpose": "test"})

        self.assertEqual(result["error"]["code"], "scripts_not_allowed")

    async def test_read_only_chat_caller_cannot_reach_denied_vault_on_rebuilt_tool(self):
        result = await self._invoke(operation="pdm.file.get_latest", arguments={"vault": "Vault B"})

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "invalid_arguments")
        self.assertEqual(result["error"]["details"]["vaults"], ["Vault A"])

    async def test_admin_in_another_users_workspace_is_limited_by_owner_vaults(self):
        admin_access = {"sw-1": "read_write", PDM_A: "read_write", PDM_B: "read_write", "pg-1": "read_write"}
        owner_access = {PDM_A: "read", PDM_B: "deny"}
        resolve = mock.AsyncMock(side_effect=lambda *, user_id, **_kwargs: owner_access if user_id == "owner-1" else admin_access)
        workspace = {"user_id": "admin-1", "is_admin": True, "workspace_id": "ws-1", "owner_id": "owner-1", "resolve": resolve}

        denied_vault = await self._invoke(operation="pdm.file.get_latest", arguments={"vault": "Vault B"}, **workspace)
        read_only_vault = await self._invoke(operation="pdm.folder.create", arguments={"vault": "Vault A", "path": "\\Vault\\New"}, **workspace)

        self.assertFalse(denied_vault["ok"])
        self.assertEqual(denied_vault["error"]["details"]["vaults"], ["Vault A"])
        self.assertEqual(read_only_vault["error"]["code"], "write_not_allowed")


class ChatFailClosedTests(IsolatedAsyncioTestCase):
    async def test_failed_restricted_rebuild_leaves_no_original_write_tool(self):
        async def rebuild_or_fail(config: dict) -> list[StructuredTool]:
            if config["tool_type"] == "solidworks":
                raise RuntimeError("rebuild failed")
            return [_tool(SALES_QUERY_TOOL)]

        for label, rebuild in (
            ("raises", mock.AsyncMock(side_effect=rebuild_or_fail)),
            ("empty", mock.AsyncMock(side_effect=_empty_or_sales)),
        ):
            with self.subTest(rebuild=label):
                tools, _, _ = await _run_chat_overrides(
                    _chat_rag(),
                    [_tool(SOLIDWORKS_TOOL), _tool(SALES_QUERY_TOOL)],
                    access=READ_ONLY_CHAT_ACCESS,
                    rebuild=rebuild,
                )

                names = [tool.name for tool in tools]
                self.assertNotIn(SOLIDWORKS_TOOL, names)
                self.assertEqual(names.count(SALES_QUERY_TOOL), 1)

    async def test_workspace_denied_config_tool_is_removed_entirely(self):
        access = {"sw-1": "read_write", PDM_A: "read_write", PDM_B: "read_write", "pg-1": "deny"}

        tools, rebuild, _ = await _run_chat_overrides(
            _chat_rag(),
            [_tool(SALES_QUERY_TOOL), _tool(SOLIDWORKS_TOOL)],
            access=access,
            workspace_id="ws-1",
        )

        self.assertNotIn(SALES_QUERY_TOOL, [tool.name for tool in tools])
        self.assertNotIn("postgres", _rebuilt_configs(rebuild))

    async def test_workspace_owner_vault_grants_intersect_caller_grants(self):
        caller = {"sw-1": "read_write", PDM_A: "read_write", PDM_B: "read_write", "pg-1": "read_write"}
        owner = {PDM_A: "read_write"}
        resolve = mock.AsyncMock(side_effect=lambda *, user_id, **_kwargs: owner if user_id == "owner" else caller)

        _, rebuild, _ = await _run_chat_overrides(
            _chat_rag(),
            [_tool(SOLIDWORKS_TOOL)],
            resolve=resolve,
            workspace_id="ws-1",
            owner_id="owner",
        )

        solidworks = _rebuilt_configs(rebuild)["solidworks"]
        self.assertEqual(solidworks["_authorized_pdm_tool_ids"], frozenset({PDM_A}))
        self.assertEqual(solidworks["_writable_pdm_tool_ids"], frozenset({PDM_A}))


async def _empty_or_sales(config: dict) -> list[StructuredTool]:
    if config["tool_type"] == "solidworks":
        return []
    return [_tool(SALES_QUERY_TOOL)]
