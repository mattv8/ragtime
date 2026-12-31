import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from pydantic import ValidationError


class DesktopConnectionsTests(unittest.IsolatedAsyncioTestCase):
    def test_admission_refuses_unknown_types_and_unbounded_or_writable_options(self) -> None:
        from ragtime.desktop_connections import Connection, TableRead

        fields = {"name": "test", "kind": "postgres", "host": "db.example", "port": 5432, "username": "test", "database": "catalog", "table": "parts"}
        for override in ({"kind": "docker"}, {"allow_write": True}, {"host": "a/b"}, {"table": "parts; DROP TABLE t"}, {"port": 0}):
            with self.subTest(override=override), self.assertRaises(ValidationError):
                Connection.model_validate(fields | override)
        for args in ({"sql": "DELETE FROM x"}, {"limit": 10000}, {"fields": ["*", "field"]}, {"fields": ["price()"]}):
            with self.subTest(args=args), self.assertRaises(ValidationError):
                TableRead.model_validate(args)

    def test_table_selection_uses_only_fixed_identifiers_and_parameters(self) -> None:
        from ragtime.desktop_connections import TableRead, select_query

        query = TableRead(fields=["sku", "name"], limit=5, match="sku", value="T-5'")
        for kind in ("postgres", "mysql", "mssql"):
            statement, values = select_query(kind, "catalog.parts", query)
            self.assertNotIn("T-5", statement)
            self.assertEqual(values, ("T-5'",))
            self.assertIn("TOP 5" if kind == "mssql" else "LIMIT 5", statement)

    async def test_saved_connection_is_encrypted_and_revocation_survives_restart(self) -> None:
        from ragtime.desktop_connections import Connection, Connections

        fields = {"name": "parts", "kind": "http", "host": "api.example", "port": 443, "path": "/parts", "password": "private-fixture"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            connections = Connections(root)
            with patch("ragtime.desktop_connections.execute_read", new=AsyncMock(return_value={"content": "ok"})):
                saved = await connections.save(Connection.model_validate(fields))
                self.assertNotIn("private-fixture", str(saved))
                self.assertNotIn("private-fixture", (root / "connections.json").read_text())
                restarted = Connections(root)
                self.assertEqual(await restarted.read(saved["id"], {}), {"content": "ok"})
                restarted.remove(saved["id"])
                with self.assertRaises(ValueError):
                    await restarted.read(saved["id"], {})
                self.assertEqual(Connections(root).list(), [])
