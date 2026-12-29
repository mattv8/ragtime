import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from ragtime import desktop_migrations
from ragtime.desktop_migrations import DesktopMigrationError, apply_desktop_migrations

DATABASE_URL = "postgresql://ragtime_app:synthetic-password@127.0.0.1:5432/ragtime"
SECRET_ENVIRONMENT_NAME = "RAGTIME_TEST_UNRELATED_SECRET"

LAUNCHER_PREAMBLE = textwrap.dedent(
    """\
    #!{python}
    import json
    import os
    import sys

    OBSERVED = {observed!r}

    def observe(**fields):
        try:
            with open(OBSERVED, encoding="utf-8") as handle:
                current = json.load(handle)
        except FileNotFoundError:
            current = {{}}
        current.update(fields)
        with open(OBSERVED, "w", encoding="utf-8") as handle:
            json.dump(current, handle)

    def reply(message):
        sys.stdout.write(json.dumps(message) + "\\n")
        sys.stdout.flush()

    observe(
        argv=sys.argv[1:],
        database_url=os.environ.get("DATABASE_URL"),
        secret=os.environ.get({secret_name!r}),
        pid=os.getpid(),
    )
    request = json.loads(sys.stdin.readline())
    observe(request=request)
    """
)

SUCCESS_BODY = """\
reply({"jsonrpc": "2.0", "id": 7, "method": "print", "params": {"message": "synthetic"}})
observe(first_callback=json.loads(sys.stdin.readline()))
reply({"jsonrpc": "2.0", "id": "p-2", "method": "print", "params": {"message": "synthetic"}})
observe(second_callback=json.loads(sys.stdin.readline()))
reply({"jsonrpc": "2.0", "id": request["id"], "result": {"appliedMigrationNames": ["20240101_init", "20240102_next"]}})
"""


class DesktopMigrationsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.observed = self.root / "observed.json"
        self.schema = self.root / "schema" / "schema.prisma"
        environment = mock.patch.dict(os.environ, {SECRET_ENVIRONMENT_NAME: "synthetic-unrelated"})
        environment.start()
        self.addCleanup(environment.stop)

    def launcher(self, body: str) -> Path:
        preamble = LAUNCHER_PREAMBLE.format(
            python=sys.executable,
            observed=str(self.observed),
            secret_name=SECRET_ENVIRONMENT_NAME,
        )
        path = self.root / "schema-engine"
        path.write_text(preamble + textwrap.dedent(body), encoding="utf-8")
        path.chmod(0o700)
        return path

    def observed_fields(self) -> dict:
        return json.loads(self.observed.read_text(encoding="utf-8"))

    async def assert_fails(self, body: str, message: str) -> None:
        engine = self.launcher(body)
        with self.assertRaises(DesktopMigrationError) as raised:
            await apply_desktop_migrations(engine, self.schema, DATABASE_URL)
        self.assertEqual(str(raised.exception), message)
        self.assertNotIn(DATABASE_URL, str(raised.exception))
        self.assertNotIn("synthetic", str(raised.exception))

    async def test_returns_applied_names_after_answering_print_callbacks(self) -> None:
        applied = await apply_desktop_migrations(self.launcher(SUCCESS_BODY), self.schema, DATABASE_URL)

        self.assertEqual(applied, ("20240101_init", "20240102_next"))
        fields = self.observed_fields()
        self.assertEqual(
            fields["request"],
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "applyMigrations",
                "params": {"migrationsDirectoryPath": str(self.schema.parent / "migrations")},
            },
        )
        self.assertEqual(fields["first_callback"], {"jsonrpc": "2.0", "id": 7, "result": {}})
        self.assertEqual(fields["second_callback"], {"jsonrpc": "2.0", "id": "p-2", "result": {}})

    async def test_passes_only_os_essentials_and_database_url_to_engine(self) -> None:
        await apply_desktop_migrations(self.launcher(SUCCESS_BODY), self.schema, DATABASE_URL)

        fields = self.observed_fields()
        self.assertEqual(fields["argv"], ["-d", str(self.schema)])
        self.assertEqual(fields["database_url"], DATABASE_URL)
        self.assertIsNone(fields["secret"])

    async def test_engine_error_is_reported_without_echoing_its_message(self) -> None:
        await self.assert_fails(
            """\
            reply({"jsonrpc": "2.0", "id": request["id"], "error": {"code": 1, "message": "synthetic database_url detail"}})
            """,
            "Schema engine rejected the migration run.",
        )

    async def test_result_with_wrong_id_is_a_protocol_error(self) -> None:
        await self.assert_fails(
            """\
            reply({"jsonrpc": "2.0", "id": 2, "result": {"appliedMigrationNames": []}})
            """,
            "Schema engine returned an invalid protocol response.",
        )

    async def test_unknown_callback_method_is_a_protocol_error(self) -> None:
        await self.assert_fails(
            """\
            reply({"jsonrpc": "2.0", "id": 3, "method": "progress", "params": {}})
            """,
            "Schema engine returned an invalid protocol response.",
        )

    async def test_non_json_line_is_a_protocol_error(self) -> None:
        await self.assert_fails(
            """\
            sys.stdout.write("synthetic not json\\n")
            sys.stdout.flush()
            """,
            "Schema engine returned an invalid protocol response.",
        )

    async def test_result_without_applied_names_is_a_protocol_error(self) -> None:
        await self.assert_fails(
            """\
            reply({"jsonrpc": "2.0", "id": request["id"], "result": {}})
            """,
            "Schema engine returned an invalid protocol response.",
        )

    async def test_exit_before_result_reports_stopped_engine(self) -> None:
        await self.assert_fails("", "Schema engine stopped before finishing migrations.")

    async def test_missing_engine_reports_start_failure(self) -> None:
        with self.assertRaises(DesktopMigrationError) as raised:
            await apply_desktop_migrations(self.root / "absent-engine", self.schema, DATABASE_URL)
        self.assertEqual(str(raised.exception), "Schema engine could not start.")

    async def test_relative_paths_are_rejected_before_spawning(self) -> None:
        with self.assertRaises(DesktopMigrationError) as raised:
            await apply_desktop_migrations(Path("schema-engine"), self.schema, DATABASE_URL)
        self.assertEqual(str(raised.exception), "Migration paths must be absolute.")
        self.assertFalse(self.observed.exists())

    async def test_timeout_stops_and_reaps_the_engine(self) -> None:
        body = """\
            import time
            time.sleep(30)
            """
        engine = self.launcher(body)
        with (
            mock.patch.object(desktop_migrations, "APPLY_TIMEOUT_SECONDS", 2),
            mock.patch.object(desktop_migrations, "STOP_GRACE_SECONDS", 0.2),
        ):
            with self.assertRaises(DesktopMigrationError) as raised:
                await apply_desktop_migrations(engine, self.schema, DATABASE_URL)

        self.assertEqual(str(raised.exception), "Migration timed out.")
        pid = self.observed_fields()["pid"]
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)


if __name__ == "__main__":
    unittest.main()
