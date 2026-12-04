import asyncio
import hashlib
from pathlib import Path
from unittest import mock

import pytest
from fastapi import HTTPException

from tests.test_runtime_file_io_coordination import RuntimeFileCoordinationTests, worker_service


@pytest.mark.parametrize("operation", ["write", "move"])
@pytest.mark.parametrize("existing", [b"existing", b"\xffbinary"])
def test_cas_does_not_replace_arriving_destination(tmp_path: Path, operation: str, existing: bytes):
    async def check():
        service = worker_service.WorkerService()
        session = RuntimeFileCoordinationTests()._install(service, tmp_path, "one", "workspace")
        root = tmp_path / "files"
        (root / "source").write_text("source")
        destination = root / "target"
        helper_name = "secure_create_text" if operation == "write" else "secure_publish_text_no_replace"
        original = getattr(worker_service, helper_name)

        def arrive(root_path, relative, content):
            destination.write_bytes(existing)
            return original(root_path, relative, content)

        with mock.patch.object(worker_service, helper_name, side_effect=arrive):
            with pytest.raises(HTTPException) as error:
                if operation == "write":
                    await service.write_file(session.id, "target", "new", require_content_hash=True)
                else:
                    await service.move_file(
                        session.id,
                        "source",
                        "target",
                        expected_content_hash=hashlib.sha256(b"source").hexdigest(),
                        require_content_hash=True,
                    )
        assert error.value.status_code == 409
        assert destination.read_bytes() == existing
        assert (root / "source").read_text() == "source"

    asyncio.run(check())


def test_binary_existing_target_and_source_conflict(tmp_path: Path):
    async def check():
        service = worker_service.WorkerService()
        session = RuntimeFileCoordinationTests()._install(service, tmp_path, "one", "workspace")
        root = tmp_path / "files"
        (root / "binary").write_bytes(b"\xff")
        with pytest.raises(HTTPException) as write_error:
            await service.write_file(session.id, "binary", "new", require_content_hash=True)
        assert write_error.value.status_code == 409
        with pytest.raises(HTTPException) as move_error:
            await service.move_file(session.id, "binary", "target", expected_content_hash="x", require_content_hash=True)
        assert move_error.value.status_code == 409
        assert (root / "binary").read_bytes() == b"\xff"
        assert not (root / "target").exists()

    asyncio.run(check())


def test_cas_create_and_move_succeed_with_absent_targets(tmp_path: Path):
    async def check():
        service = worker_service.WorkerService()
        session = RuntimeFileCoordinationTests()._install(service, tmp_path, "one", "workspace")
        await service.write_file(session.id, "source", "hello", require_content_hash=True)
        await service.move_file(
            session.id,
            "source",
            "target",
            expected_content_hash=hashlib.sha256(b"hello").hexdigest(),
            require_content_hash=True,
        )
        assert (tmp_path / "files" / "target").read_text() == "hello"
        assert not (tmp_path / "files" / "source").exists()

    asyncio.run(check())
