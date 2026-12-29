"""Project live workspace service singletons only into the server process."""

from typing import TYPE_CHECKING, Any, Never

from ragtime.core.profiles import desktop_launch


class _Unavailable:
    def __getattr__(self, _method: str) -> Never:
        raise RuntimeError("Workspace services are unavailable on desktop")


if TYPE_CHECKING or desktop_launch() is None:
    from ragtime.userspace.runtime_service import userspace_runtime_service
    from ragtime.userspace.service import userspace_service
    from ragtime.userspace.workspace_code_index_service import workspace_code_index_service
else:
    userspace_service: Any = _Unavailable()
    userspace_runtime_service: Any = _Unavailable()
    workspace_code_index_service: Any = _Unavailable()
