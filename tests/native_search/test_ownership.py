"""Name arbitration is shared by document metadata, tools, workers and grants."""

import asyncio
import os
import unittest
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

from prisma import Prisma

from ragtime.indexer.faiss_refresh import folder_key
from ragtime.indexer.utils import safe_tool_name
from ragtime.search.ownership import (
    _CLAIMS,
    _CONFLICT,
    _SOURCES,
    IndexOwner,
    IndexOwnershipError,
    check_index_owner,
    check_unknown_document_delete,
    index_owner,
    lock_index_names,
    reserve_index_name,
)


def _claim(kind: str, source: str, owner_id: str | None, name: str = "parts", job_id: str | None = None) -> dict[str, Any]:
    return {"kind": kind, "source": source, "owner_id": owner_id, "name": name, "job_id": job_id}


class IndexOwnershipTests(unittest.IsolatedAsyncioTestCase):
    async def test_rename_locks_normalized_aliases_once_in_the_same_order_in_both_directions(self) -> None:
        names = ("Parts-Manifests", "parts__manifests", "Goods Catalog", "GOODS_catalog")
        left, right = AsyncMock(), AsyncMock()
        await lock_index_names(left, *names)
        await lock_index_names(right, *reversed(names))
        self.assertEqual(left.execute_raw.await_args_list, right.execute_raw.await_args_list)
        self.assertEqual(left.execute_raw.await_count, 2)

    async def test_ambiguous_metadata_does_not_authorize_any_owner(self) -> None:
        db = AsyncMock()
        db.query_raw.return_value = [_claim("owner", "upload", "document"), _claim("owner", "filesystem", "tool")]
        with self.assertRaises(IndexOwnershipError):
            await index_owner(db, "parts")
        with self.assertRaises(IndexOwnershipError):
            await check_index_owner(db, "parts", "upload", owner_id="document")

    async def test_an_alias_is_not_a_grantable_name_or_available_for_reservation(self) -> None:
        tx = AsyncMock()
        tx.query_raw.return_value = [_claim("owner", "filesystem", "a", "actual_folder")]
        with self.assertRaises(IndexOwnershipError):
            await index_owner(tx, "parts")
        with self.assertRaises(IndexOwnershipError):
            await reserve_index_name(tx, "parts")

    async def test_unclaimed_inventory_and_native_rows_cannot_be_adopted(self) -> None:
        for kind in ("vector", "inventory", "native"):
            with self.subTest(kind=kind):
                tx = AsyncMock()
                tx.query_raw.return_value = [_claim(kind, "upload" if kind == "native" else "filesystem", None)]
                with self.assertRaises(IndexOwnershipError):
                    await check_index_owner(tx, "parts", "upload", allow_new=True)
                with self.assertRaises(IndexOwnershipError):
                    await reserve_index_name(tx, "parts")

    async def test_active_workers_fence_deletion_and_rival_jobs_but_not_own_publication(self) -> None:
        tx = AsyncMock()
        tx.query_raw.return_value = [_claim("owner", "git", "doc"), _claim("native", "git", None), _claim("job", "git", None, job_id="running")]
        self.assertEqual(await index_owner(tx, "parts"), IndexOwner("git", "doc"))
        owner = await check_index_owner(tx, "parts", "git", owner_id="doc", job_id="running", require_idle=True)
        self.assertEqual(owner, IndexOwner("git", "doc"))
        for job_id in (None, "another"):
            with self.assertRaises(IndexOwnershipError):
                await check_index_owner(tx, "parts", "git", owner_id="doc", job_id=job_id, require_idle=True)
        with self.assertRaises(IndexOwnershipError):
            await check_index_owner(tx, "parts", "git", owner_id="replaced")
        with self.assertRaises(IndexOwnershipError):
            await check_index_owner(tx, "parts", "upload", allow_new=True)

    async def test_pre_metadata_document_job_is_a_reservation_not_a_grant(self) -> None:
        tx = AsyncMock()
        tx.query_raw.return_value = [_claim("job", "upload", None, job_id="active")]
        self.assertIsNone(await index_owner(tx, "parts"))
        self.assertIsNone(await check_index_owner(tx, "parts", "upload", allow_new=True, require_idle=True, job_id="active"))
        with self.assertRaises(IndexOwnershipError):
            await check_index_owner(tx, "parts", "git", allow_new=True)
        with self.assertRaises(IndexOwnershipError):
            await reserve_index_name(tx, "parts")

    async def test_documents_cannot_claim_a_filesystem_inventory_even_with_optimistic_metadata(self) -> None:
        tx = AsyncMock()
        tx.query_raw.return_value = [_claim("owner", "upload", "optimistic"), _claim("inventory", "filesystem", None)]
        with self.assertRaises(IndexOwnershipError):
            await check_index_owner(tx, "parts", "upload", owner_id="optimistic", allow_new=True)

    async def test_foreign_active_tool_job_and_reserved_workspace_names_are_rejected(self) -> None:
        tx = AsyncMock()
        tx.query_raw.return_value = [_claim("owner", "filesystem", "first"), _claim("job", "filesystem", "other", job_id="running")]
        with self.assertRaises(IndexOwnershipError):
            await check_index_owner(tx, "parts", "filesystem", owner_id="first", job_id="running")
        for name in ("", "USERSPACE-123", "__filesystem_staging__part", "workspace_code"):
            with self.assertRaises(IndexOwnershipError):
                await reserve_index_name(tx, name)

    async def _assert_unknown_delete_error(
        self,
        rows: list[dict[str, Any]],
        expected_message: str,
        *,
        owner_id: str | None = None,
    ) -> AsyncMock:
        tx = AsyncMock()
        tx.query_raw.return_value = rows
        with self.assertRaises(IndexOwnershipError) as ctx:
            await check_unknown_document_delete(tx, "parts", owner_id=owner_id)
        self.assertEqual(str(ctx.exception), expected_message)
        return tx

    async def test_unknown_document_delete_authorizes_idle_owner_with_optional_vector_row(self) -> None:
        scenarios = (
            ("without_vector", [_claim("owner", "unknown", "doc")]),
            ("with_vector", [_claim("owner", "unknown", "doc"), _claim("vector", "filesystem", None)]),
        )
        for label, rows in scenarios:
            for requested_owner_id in (None, "doc"):
                with self.subTest(label=label, requested_owner_id=requested_owner_id):
                    tx = AsyncMock()
                    tx.query_raw.return_value = rows
                    owner = await check_unknown_document_delete(tx, "parts", owner_id=requested_owner_id)
                    self.assertEqual(owner, IndexOwner("unknown", "doc"))

    async def test_unknown_document_delete_locks_before_querying_exact_claim_keys(self) -> None:
        name = "Parts-A"
        self.assertEqual((safe_tool_name(name), name, folder_key(name)), ("parts_a", "Parts-A", "parts-a"))
        tx = AsyncMock()
        tx.query_raw.return_value = [_claim("owner", "unknown", "doc", name=name)]
        owner = await check_unknown_document_delete(tx, name, owner_id="doc")
        self.assertEqual(owner, IndexOwner("unknown", "doc"))
        tx.execute_raw.assert_awaited_once_with("SELECT pg_advisory_xact_lock(hashtextextended($1::text, 0))", f"ragtime:index-name:{safe_tool_name(name)}")
        tx.query_raw.assert_awaited_once_with(_CLAIMS, safe_tool_name(name), name, folder_key(name))
        self.assertEqual([call[0] for call in tx.mock_calls], ["execute_raw", "query_raw"])

    async def test_unknown_document_delete_rejects_missing_owner(self) -> None:
        for label, rows in (
            ("empty", []),
            ("stray_vector", [_claim("vector", "filesystem", None)]),
        ):
            for requested_owner_id in (None, "doc"):
                with self.subTest(label=label, requested_owner_id=requested_owner_id):
                    await self._assert_unknown_delete_error(rows, "Index owner no longer exists.", owner_id=requested_owner_id)

    async def test_unknown_document_delete_rejects_rival_or_duplicate_owners(self) -> None:
        cases = (
            ("filesystem_rival", [_claim("owner", "unknown", "doc"), _claim("owner", "filesystem", "tool")]),
            ("upload_rival", [_claim("owner", "unknown", "doc"), _claim("owner", "upload", "other")]),
            ("unknown_rival", [_claim("owner", "unknown", "doc"), _claim("owner", "unknown", "other")]),
            ("duplicate_unknown", [_claim("owner", "unknown", "doc"), _claim("owner", "unknown", "doc")]),
        )
        for label, rows in cases:
            for requested_owner_id in (None, "doc"):
                with self.subTest(label=label, requested_owner_id=requested_owner_id):
                    await self._assert_unknown_delete_error(rows, _CONFLICT, owner_id=requested_owner_id)

    async def test_unknown_document_delete_rejects_active_jobs_inventory_private_and_native_claims(self) -> None:
        claims = (
            _claim("job", "unknown", None, job_id="running"),
            _claim("job", "upload", None, job_id="running"),
            _claim("job", "filesystem", "tool", job_id="running"),
            _claim("job", "schema", "tool", job_id="running"),
            _claim("job", "pdm", "tool", job_id="running"),
            _claim("inventory", "filesystem", None),
            _claim("inventory", "schema", None),
            _claim("inventory", "pdm", None),
            _claim("private", "userspace", "ws-1"),
            _claim("native", "upload", None),
            _claim("native", "git", None),
        )
        for claim in claims:
            for with_owner in (True, False):
                rows = [_claim("owner", "unknown", "doc"), claim] if with_owner else [claim]
                with self.subTest(kind=claim["kind"], source=claim["source"], with_owner=with_owner):
                    await self._assert_unknown_delete_error(rows, _CONFLICT)

    async def test_unknown_document_delete_rejects_alias_owner_id_and_non_unknown_source_mismatches(self) -> None:
        alias_cases = (
            ("owner_alias_mismatch", [_claim("owner", "unknown", "doc", name="actual_folder")], None),
            ("vector_alias_mismatch", [_claim("owner", "unknown", "doc"), _claim("vector", "filesystem", None, name="Parts")], None),
            ("stray_vector_alias_mismatch", [_claim("vector", "filesystem", None, name="Parts")], None),
            ("owner_id_none", [_claim("owner", "unknown", None)], None),
            ("owner_id_empty", [_claim("owner", "unknown", "")], None),
            ("owner_id_whitespace", [_claim("owner", "unknown", "   ")], None),
            ("owner_id_arg_mismatch", [_claim("owner", "unknown", "doc")], "other"),
            ("owner_id_arg_empty", [_claim("owner", "unknown", "doc")], ""),
            ("vector_foreign_owner_arg_none", [_claim("owner", "unknown", "doc"), _claim("vector", "filesystem", "other")], None),
            ("vector_foreign_owner_arg_doc", [_claim("owner", "unknown", "doc"), _claim("vector", "filesystem", "other")], "doc"),
        )
        for label, rows, requested_owner_id in alias_cases:
            with self.subTest(label=label):
                await self._assert_unknown_delete_error(rows, _CONFLICT, owner_id=requested_owner_id)
        for source in ("upload", "git", "filesystem", "schema", "pdm"):
            for requested_owner_id in (None, "doc"):
                with self.subTest(source=source, requested_owner_id=requested_owner_id):
                    await self._assert_unknown_delete_error([_claim("owner", source, "doc")], _CONFLICT, owner_id=requested_owner_id)

    async def test_unknown_document_delete_rejects_reserved_or_empty_names_before_query(self) -> None:
        for name in ("", "workspace_code", "USERSPACE-123", "__filesystem_staging__part"):
            with self.subTest(name=name):
                tx = AsyncMock()
                with self.assertRaises(IndexOwnershipError) as ctx:
                    await check_unknown_document_delete(tx, name)
                self.assertEqual(str(ctx.exception), "Reserved or empty index name.")
                tx.execute_raw.assert_not_awaited()
                tx.query_raw.assert_not_awaited()

    async def test_unknown_source_remains_rejected_by_strict_ownership_helpers(self) -> None:
        self.assertNotIn("unknown", _SOURCES)
        tx = AsyncMock()
        tx.query_raw.return_value = [_claim("owner", "unknown", "doc")]
        for label, operation in (
            ("index_owner", index_owner(tx, "parts")),
            ("check_index_owner_unknown", check_index_owner(tx, "parts", "unknown", owner_id="doc")),
            ("check_index_owner_upload", check_index_owner(tx, "parts", "upload", owner_id="doc")),
            ("reserve_index_name", reserve_index_name(tx, "parts")),
        ):
            with self.subTest(label=label):
                with self.assertRaises(IndexOwnershipError) as ctx:
                    await operation
                self.assertEqual(str(ctx.exception), _CONFLICT)
        empty_tx = AsyncMock()
        empty_tx.query_raw.return_value = []
        with self.assertRaises(IndexOwnershipError) as ctx:
            await check_index_owner(empty_tx, "parts", "unknown", allow_new=True)
        self.assertEqual(str(ctx.exception), _CONFLICT)


_DATABASE = os.getenv("NATIVE_SEARCH_TEST_DATABASE_URL", "")


@unittest.skipUnless(_DATABASE, "Requires NATIVE_SEARCH_TEST_DATABASE_URL on a migrated disposable database")
class NamespaceTransactionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.name = "fixture_" + uuid4().hex
        self.db = Prisma(datasource={"url": _DATABASE})
        await self.db.connect()
        self.addAsyncCleanup(self.db.disconnect)

    async def test_conflicting_claim_rechecks_the_committed_owner_after_the_name_lock(self) -> None:
        other = Prisma(datasource={"url": _DATABASE})
        await other.connect()
        self.addAsyncCleanup(other.disconnect)
        display = self.name.replace("_", " ").upper()
        self.addAsyncCleanup(self.db.execute_raw, "DELETE FROM tool_configs WHERE id = $1", self.name)
        started = asyncio.Event()

        async def competing_upload() -> None:
            async with other.tx() as tx:
                started.set()
                await check_index_owner(tx, self.name, "upload", allow_new=True, require_idle=True)

        async with self.db.tx() as tx:
            await reserve_index_name(tx, display)
            await tx.execute_raw(
                """INSERT INTO tool_configs (id, name, tool_type, connection_config)
                   VALUES ($1, $2, 'filesystem_indexer', jsonb_build_object('index_name', $1::text))""",
                self.name,
                display,
            )
            contender = asyncio.create_task(competing_upload())
            await asyncio.wait_for(started.wait(), timeout=2)
        with self.assertRaises(IndexOwnershipError):
            await asyncio.wait_for(contender, timeout=5)
        self.assertEqual(await index_owner(self.db, self.name), IndexOwner("filesystem", self.name))
