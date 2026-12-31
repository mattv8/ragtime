import asyncio

from ragtime.desktop_data import BackupService


def test_dump_excludes_settings_rows_but_keeps_table_schemas_and_users(tmp_path, monkeypatch):
    destination = tmp_path / "database.dump"
    arguments = []

    class Process:
        returncode = 0

        async def wait(self):
            return 0

    async def create_subprocess(*args, **kwargs):
        arguments.extend(args)
        destination.write_bytes(b"synthetic dump")
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_subprocess)
    service = BackupService(tmp_path, tmp_path / "payload", "k" * 32)
    asyncio.run(service._dump("postgresql://ragtime:password@localhost:5432/ragtime?sslrootcert=ca", destination))

    assert "--exclude-table-data=public.app_settings" in arguments
    assert "--table=public.app_settings" in arguments
    assert "--table=public.users" in arguments
    assert not any(arg in arguments for arg in ("--schema-only", "--data-only", "--exclude-table-data=public.users"))
    assert arguments[arguments.index("--file") + 1] == str(destination)
