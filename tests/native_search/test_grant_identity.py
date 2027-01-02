"""Name reuse must never transfer a workspace search grant."""

import unittest
from types import SimpleNamespace
from unittest import mock

from fastapi import HTTPException

from ragtime.search import ownership
from ragtime.userspace import development_service as development
from ragtime.userspace.development_access import DevelopmentPrincipal


class GrantIdentityTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.service = development.development_service
        self.principal = DevelopmentPrincipal(user_id="reader", is_admin=False)
        self.db, self.tx = mock.MagicMock(), mock.MagicMock()
        self.db.tx.return_value.__aenter__.return_value = self.tx
        self.db.workspaceindexgrant = mock.AsyncMock()
        self.tx.workspaceindexgrant = mock.AsyncMock()
        self.grant = SimpleNamespace(id="grant-id", indexName="manuals")
        self.db.workspaceindexgrant.find_unique.return_value = self.grant
        self.document = SimpleNamespace(id="original", name="manuals", displayName="Product handbooks", sourceType="upload", enabled=True)
        self.descriptor = {"name": "manuals", "source_type": "upload", "enabled": True}
        self.events: list[str] = []
        for client in (self.db, self.tx):
            client.indexmetadata.find_unique = mock.AsyncMock(side_effect=lambda **_: self.document)
        self.enterContext(mock.patch.object(development, "get_db", return_value=self.db))
        self.enterContext(mock.patch.object(self.service, "_workspace", mock.AsyncMock(return_value=SimpleNamespace(owner_user_id=None))))
        self.enterContext(mock.patch.object(development, "resolve_index_access", mock.AsyncMock(return_value={"manuals": "read"})))
        self.enterContext(mock.patch.object(self.service, "_audit_operation", mock.AsyncMock()))
        self.enterContext(mock.patch.object(development.userspace_service, "enforce_workspace_role", mock.AsyncMock()))
        self.enterContext(mock.patch.object(self.service, "_resources", return_value={"indexes": [self.descriptor]}))
        self.enterContext(mock.patch.object(development.repository, "get_index_metadata", side_effect=lambda name: self.document))
        self.enterContext(mock.patch.object(ownership, "index_owner", side_effect=self.owner))
        self.enterContext(mock.patch.object(ownership, "lock_index_names", side_effect=self.lock))

    async def owner(self, reader, name):
        self.assertEqual(name, "manuals")
        if reader is self.tx:
            self.events.append("owner")
        return ownership.IndexOwner(self.document.sourceType, self.document.id)

    async def lock(self, tx, *names):
        self.assertIs(tx, self.tx)
        self.assertEqual(set(names), {"manuals", "Product handbooks"})
        self.events.append("locked")

    async def issue(self):
        return await self.service._execute_unprotected(self.principal, "workspace", "index_grant_create", {"index_name": "manuals"})

    async def search(self):
        return await self.service._execute_unprotected(self.principal, "workspace", "index_search", {"index_name": "manuals", "query": "gear"})

    async def test_issue_fences_every_alias_then_reads_and_writes_inside_the_transaction(self) -> None:
        self.tx.workspaceindexgrant.upsert.side_effect = lambda **_: self.events.append("issued")
        result = await self.issue()
        self.assertTrue(result["granted"])
        self.assertEqual(self.events, ["locked", "owner", "issued"])
        self.db.workspaceindexgrant.upsert.assert_not_awaited()

    async def test_replacement_while_waiting_on_name_lock_does_not_inherit_new_grant(self) -> None:
        async def replaced(tx, *names):
            await self.lock(tx, *names)
            self.document.id = "recreated"

        with mock.patch.object(ownership, "lock_index_names", side_effect=replaced), self.assertRaises(HTTPException) as denied:
            await self.issue()
        self.assertIn(denied.exception.status_code, (403, 409))
        self.tx.workspaceindexgrant.upsert.assert_not_awaited()
        self.db.workspaceindexgrant.upsert.assert_not_awaited()

    async def test_owner_role_revoked_while_waiting_on_fence_is_enforced(self) -> None:
        async def enforce(*args, **kwargs):
            if "locked" in self.events:
                raise HTTPException(status_code=403)

        with mock.patch.object(development.userspace_service, "enforce_workspace_role", side_effect=enforce), self.assertRaises(HTTPException):
            await self.issue()
        self.tx.workspaceindexgrant.upsert.assert_not_awaited()

    async def test_replaced_document_with_same_name_and_source_is_not_delivered_even_if_grant_uuid_matches(self) -> None:
        async def replace(query, *, metadata, **kwargs):
            self.document.id = "recreated"
            return [{"source": "guide", "content": "old manual"}], []

        with mock.patch.object(development, "search_documents", side_effect=replace), self.assertRaises(HTTPException) as denied:
            await self.search()
        self.assertEqual(denied.exception.status_code, 403)

    async def test_changed_source_and_removed_or_reissued_grant_do_not_deliver_old_results(self) -> None:
        for action in ("source", "removed", "reissued"):
            self.document.sourceType = "upload"
            self.db.workspaceindexgrant.find_unique.return_value = self.grant

            async def revoke(query, **kwargs):
                if action == "source":
                    self.document.sourceType = "git"
                else:
                    self.db.workspaceindexgrant.find_unique.return_value = None if action == "removed" else SimpleNamespace(id="new", indexName="manuals")
                return [{"source": "guide", "content": "retired"}], []

            with mock.patch.object(development, "search_documents", side_effect=revoke), self.assertRaises(HTTPException) as denied:
                await self.search()
            self.assertEqual(denied.exception.status_code, 403)

    async def test_ordinary_refresh_keeps_the_owner_and_grant(self) -> None:
        async def refresh(query, *, metadata, **kwargs):
            self.assertEqual(metadata[0]["id"], "original")
            self.document.chunkCount = 4
            return [{"source": "guide", "content": "current manual"}], []

        with mock.patch.object(development, "search_documents", side_effect=refresh):
            self.assertIn("current manual", (await self.search())["result"])
