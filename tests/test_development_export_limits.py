import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi import HTTPException

from ragtime.userspace.development_access import DevelopmentPrincipal
from ragtime.userspace.development_service import EXPORT_FILE_MAX_BYTES, development_service, userspace_service

PRINCIPAL = DevelopmentPrincipal(user_id="user", is_admin=False, scopes=frozenset({"read"}))


def _export(entry_size: int, content: str):
    entry = SimpleNamespace(path="big.txt", size_bytes=entry_size, entry_type="file")

    async def run():
        with (
            mock.patch.object(development_service, "_scope_entries", new=mock.AsyncMock(return_value=([entry], set(), []))),
            mock.patch.object(userspace_service, "get_workspace_file", new=mock.AsyncMock(return_value=SimpleNamespace(path="big.txt", content=content))),
        ):
            return await development_service._export_snapshot(PRINCIPAL, "workspace", "")

    return asyncio.run(run())


def test_listed_over_cap_file_is_rejected_per_file():
    with pytest.raises(HTTPException) as caught:
        _export(EXPORT_FILE_MAX_BYTES + 1, "a")
    assert caught.value.status_code == 413
    assert caught.value.detail == "Export file exceeds effective per-file limit"


def test_file_listed_under_cap_but_read_over_cap_is_rejected_like_listed_over_cap():
    # Multi-byte characters: the cap applies to UTF-8 bytes, not characters.
    content = "é" * (EXPORT_FILE_MAX_BYTES // 2 + 1)
    assert len(content) < EXPORT_FILE_MAX_BYTES < len(content.encode("utf-8"))

    with pytest.raises(HTTPException) as read_over_cap:
        _export(10, content)
    with pytest.raises(HTTPException) as listed_over_cap:
        _export(EXPORT_FILE_MAX_BYTES + 1, "a")

    assert read_over_cap.value.status_code == listed_over_cap.value.status_code == 413
    assert read_over_cap.value.detail == listed_over_cap.value.detail


def test_file_under_cap_when_listed_and_read_is_exported_whole():
    content = "x" * 1024
    export = _export(len(content), content)
    assert [item["path"] for item in export["files"]] == ["big.txt"]
    assert export["files"][0]["content"] == content
