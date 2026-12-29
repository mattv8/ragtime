import asyncio
import os
import secrets
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(os.getenv("RAGTIME_DESKTOP_PILOT_PAYLOAD"), "Comparison only: requires a disposable pilot payload")
class DesktopQueryEngineTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_transaction_raw_vectors_errors_and_no_query_listener(self) -> None:
        import psutil
        from prisma import Prisma
        from prisma.errors import UniqueViolationError

        from ragtime.desktop_query_engine import DesktopQueryEngine
        from ragtime.desktop_storage import open_desktop_storage

        payload = Path(os.environ["RAGTIME_DESKTOP_PILOT_PAYLOAD"]).resolve()
        with tempfile.TemporaryDirectory(prefix="query-engine-測試 ") as directory:
            async with open_desktop_storage(Path(directory).resolve(), payload, secrets.token_urlsafe(32)) as url:
                engine = DesktopQueryEngine(payload, url)

                class Pilot(Prisma):
                    def _create_engine(self, dml_path: Path | None = None) -> DesktopQueryEngine:
                        return engine

                db = Pilot()
                await db.connect()
                try:
                    child = psutil.Process(engine.pid)
                    self.assertFalse([connection for connection in child.connections(kind="inet") if connection.status == psutil.CONN_LISTEN])
                    await db.appsettings.create(data={"id": "test"})
                    with self.assertRaises(UniqueViolationError):
                        await db.appsettings.create(data={"id": "test"})
                    with self.assertRaisesRegex(ValueError, "rollback"):
                        async with db.tx() as transaction:
                            await transaction.appsettings.create(data={"id": "rolled-back"})
                            raise ValueError("rollback")
                    self.assertIsNone(await db.appsettings.find_unique(where={"id": "rolled-back"}))
                    results = await asyncio.gather(*(db.query_raw("SELECT $1::int AS value", number) for number in range(5)))
                    self.assertEqual([result[0]["value"] for result in results], list(range(5)))
                    self.assertEqual(await db.query_raw("SELECT '[1,2,3]'::vector <-> '[4,6,3]'::vector AS distance"), [{"distance": 5.0}])
                finally:
                    await db.disconnect()
                self.assertFalse(child.is_running())
