"""Remote-client enrollment control plane."""

from typing import TYPE_CHECKING

from ragtime.core.profiles import desktop_launch

if TYPE_CHECKING or desktop_launch() is None:
    from ragtime.remote_client.routes import router

__all__ = ["router"]
