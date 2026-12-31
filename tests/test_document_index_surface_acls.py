"""Document index access must be shared by the caller and workspace owner."""

import contextlib
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, mock

from fastapi import HTTPException

from ragtime.core import tool_access
from ragtime.search.contracts import SearchScope
from ragtime.userspace import development_service as development_module
from ragtime.userspace.development_access import DevelopmentPrincipal

CALLER = DevelopmentPrincipal(user_id="caller", is_admin=False)
WORKSPACE = SimpleNamespace(owner_user_id="owner", members=[])
UPLOAD_DESCRIPTOR = {"name": "private", "source_type": "upload", "enabled": True}


def _index_access_by_principal(caller_level, owner_level):
    async def index_access(*, user_id, index_names, **_kwargs):
        level = caller_level() if user_id == "caller" else owner_level()
        return {name: level for name in index_names}

    return index_access


def _resource_patches(service, *, db, descriptor=UPLOAD_DESCRIPTOR):
    return [
        mock.patch.object(service, "_workspace", mock.AsyncMock(return_value=WORKSPACE)),
        mock.patch.object(development_module.planning_service, "_selected_tool_ids", mock.AsyncMock(return_value=[])),
        mock.patch.object(development_module, "get_db", mock.AsyncMock(return_value=db)),
        mock.patch.object(development_module, "get_http_proxy_safe_timeout_seconds", mock.AsyncMock(return_value=60)),
        mock.patch.object(service, "_resolve_general_index_descriptor", mock.AsyncMock(return_value=descriptor)),
        mock.patch.object(
            development_module.userspace_service,
            "_resolve_workspace_owner_principal",
            mock.AsyncMock(return_value=("owner", False)),
        ),
    ]


def _patched(*patchers):
    stack = contextlib.ExitStack()
    for patcher in patchers:
        stack.enter_context(patcher)
    return stack


def _grant_db(index_name="private"):
    grant = SimpleNamespace(id="grant-1", indexName=index_name)
    return SimpleNamespace(
        workspaceindexgrant=SimpleNamespace(
            find_many=mock.AsyncMock(return_value=[grant]),
            find_unique=mock.AsyncMock(return_value=grant),
        )
    )


class _IndexAccessDb:
    """Stand-in for the single joined access-resolution statement: one default policy row per index, then each matching user and group rule row."""

    def __init__(self, *, default_access, user_rows=None, group_rows=None):
        self._default_access = default_access
        self._user_rows = user_rows or {}
        self._group_rows = group_rows or {}

    def _joined_row(self, name, rule_kind=None, access_level=None):
        return {
            "resource_key": name,
            "default_access": self._default_access,
            "allow_write": False,
            "tool_type": None,
            "rule_kind": rule_kind,
            "access_level": access_level,
        }

    async def query_raw(self, sql, names, user_id=None):
        policy_rows = [self._joined_row(name) for name in names]
        rule_rows = [
            self._joined_row(row["resource_key"], rule_kind, row["access_level"])
            for rule_kind, rows_by_user in (("user", self._user_rows), ("group", self._group_rows))
            for row in rows_by_user.get(user_id, [])
            if row["resource_key"] in names
        ]
        return [*policy_rows, *rule_rows]


class WorkspaceResourcesDocumentIndexAccessTests(IsolatedAsyncioTestCase):
    async def test_hides_upload_index_when_either_principal_is_denied(self):
        for caller_level, owner_level in (("deny", "read"), ("read", "deny")):
            with self.subTest(caller=caller_level, owner=owner_level):
                service = development_module.development_service
                index_access = _index_access_by_principal(lambda c=caller_level: c, lambda o=owner_level: o)
                with _patched(*_resource_patches(service, db=_grant_db())), mock.patch.object(development_module, "resolve_index_access", index_access):
                    resources = await service._resources(CALLER, "workspace")

                self.assertEqual(resources["indexes"], [{"name": "workspace_code", "source_type": "workspace_code"}])

    async def test_lists_upload_index_when_caller_and_owner_both_read(self):
        service = development_module.development_service
        index_access = _index_access_by_principal(lambda: "read", lambda: "read")
        with _patched(*_resource_patches(service, db=_grant_db())), mock.patch.object(development_module, "resolve_index_access", index_access):
            resources = await service._resources(CALLER, "workspace")

        self.assertEqual(resources["indexes"][-1], UPLOAD_DESCRIPTOR)

    async def test_group_deny_overrides_user_grant_in_workspace_resources(self):
        service = development_module.development_service
        user_rows = {"caller": [{"resource_key": "private", "access_level": "read"}]}
        cases = (
            ("user grant alone lists the upload index", {}, True),
            ("group deny hides the upload index despite the user grant", {"caller": [{"resource_key": "private", "access_level": "deny"}]}, False),
        )
        for label, group_rows, listed in cases:
            with self.subTest(label):
                db = _IndexAccessDb(default_access="read", user_rows=user_rows, group_rows=group_rows)
                with (
                    _patched(*_resource_patches(service, db=_grant_db())),
                    mock.patch.object(tool_access, "get_db", mock.AsyncMock(return_value=db)),
                    mock.patch.object(tool_access, "refresh_ldap_user_groups_if_expired", mock.AsyncMock()),
                    mock.patch.object(tool_access, "desktop_launch", return_value=None),
                ):
                    resources = await service._resources(CALLER, "workspace")

                self.assertEqual(UPLOAD_DESCRIPTOR in resources["indexes"], listed)


class IssueIndexGrantDocumentAccessTests(IsolatedAsyncioTestCase):
    def _bound_upload(self):
        return SimpleNamespace(
            owner=SimpleNamespace(source="upload", owner_id="idx-1"),
            aliases=("private",),
            descriptor=dict(UPLOAD_DESCRIPTOR),
        )

    def _db_with_tx(self):
        tx_db = SimpleNamespace(workspaceindexgrant=SimpleNamespace(upsert=mock.AsyncMock()))

        @contextlib.asynccontextmanager
        async def tx():
            yield tx_db

        return SimpleNamespace(tx=tx), tx_db

    async def _issue(self, caller_level, owner_level):
        service = development_module.development_service
        db, tx_db = self._db_with_tx()
        index_access = _index_access_by_principal(lambda: caller_level, lambda: owner_level)
        with _patched(
            mock.patch.object(service, "_bound_index", mock.AsyncMock(return_value=self._bound_upload())),
            mock.patch.object(service, "_check_search_reader", mock.AsyncMock()),
            mock.patch.object(service, "_workspace", mock.AsyncMock(return_value=WORKSPACE)),
            mock.patch.object(development_module.userspace_service, "enforce_workspace_role", mock.AsyncMock()),
            mock.patch.object(development_module.userspace_service, "_resolve_workspace_owner_principal", mock.AsyncMock(return_value=("owner", False))),
            mock.patch.object(development_module.ownership, "lock_index_names", mock.AsyncMock()),
            mock.patch.object(development_module, "get_db", mock.AsyncMock(return_value=db)),
            mock.patch.object(development_module, "resolve_index_access", index_access),
        ):
            await service._issue_index_grant(CALLER, "workspace", "private")
        return tx_db

    async def test_caller_denied_index_grant_is_forbidden(self):
        with self.assertRaises(HTTPException) as raised:
            await self._issue("deny", "read")

        self.assertEqual(raised.exception.status_code, 403)
        self.assertEqual(raised.exception.detail, "Index access is unavailable")

    async def test_owner_denied_index_grant_blocks_member_exfiltration(self):
        with self.assertRaises(HTTPException) as raised:
            await self._issue("read", "deny")

        self.assertEqual(raised.exception.status_code, 403)
        self.assertEqual(raised.exception.detail, "Index access is unavailable")

    async def test_index_grant_is_upserted_when_caller_and_owner_both_read(self):
        tx_db = await self._issue("read", "read")

        tx_db.workspaceindexgrant.upsert.assert_awaited_once()


class SearchGrantedIndexRevocationTests(IsolatedAsyncioTestCase):
    def _target(self):
        return SimpleNamespace(
            owner=SimpleNamespace(source="upload", owner_id="idx-1"),
            aliases=("private",),
            descriptor=dict(UPLOAD_DESCRIPTOR),
        )

    async def test_search_is_forbidden_when_caller_already_denied(self):
        service = development_module.development_service
        index_access = _index_access_by_principal(lambda: "deny", lambda: "read")
        search = mock.AsyncMock(return_value=([], []))
        with (
            _patched(*_resource_patches(service, db=_grant_db())),
            mock.patch.object(service, "_bound_index", mock.AsyncMock(return_value=self._target())),
            mock.patch.object(development_module, "resolve_index_access", index_access),
            mock.patch.object(development_module, "search_documents", search),
        ):
            with self.assertRaises(HTTPException) as raised:
                await service._search_granted_index(CALLER, "workspace", {"index_name": "private", "query": "q"})

        self.assertEqual(raised.exception.status_code, 403)
        search.assert_not_awaited()

    async def test_live_revocation_during_search_stops_document_reads(self):
        service = development_module.development_service
        state = {"caller": "read"}
        index_access = _index_access_by_principal(lambda: state["caller"], lambda: "read")
        observed: list[bool] = []

        async def fake_search(query, *, metadata, dbs, reauthorize, limit, max_chars_per_result):
            observed.append(await reauthorize(SearchScope("upload", "private")))
            state["caller"] = "deny"
            observed.append(await reauthorize(SearchScope("upload", "private")))
            return [], []

        with (
            _patched(*_resource_patches(service, db=_grant_db())),
            mock.patch.object(service, "_bound_index", mock.AsyncMock(return_value=self._target())),
            mock.patch.object(development_module, "resolve_index_access", index_access),
            mock.patch.object(development_module, "search_documents", fake_search),
        ):
            with self.assertRaises(HTTPException) as raised:
                await service._search_granted_index(CALLER, "workspace", {"index_name": "private", "query": "q"})

        self.assertEqual(observed, [True, False])
        self.assertEqual(raised.exception.status_code, 403)
