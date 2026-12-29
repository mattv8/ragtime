"""Shared repository imports. The fixed profile is selected before app imports."""

from typing import TYPE_CHECKING

from ragtime.core.profiles import desktop_launch

if TYPE_CHECKING or desktop_launch() is None:
    from prisma import Json, Prisma
    from prisma.enums import (
        AuthProvider,
        ChatTaskStatus,
        FilesystemIndexStatus,
        IndexJobPhase,
        IndexStatus,
        McpAuthMethod,
        ToolAccessLevel,
        ToolType,
        TotpPolicy,
        UsageAttemptStatus,
        UserRole,
        VectorStoreType,
        WorkspaceRole,
    )
    from prisma.errors import TableNotFoundError, UniqueViolationError
    from prisma.models import IndexJob, IndexMetadata, InstructionSkill, User
    from prisma.types import AppSettingsUpdateInput
else:
    from ragtime.desktop_db import DesktopDatabase as Prisma
    from ragtime.desktop_db_driver import TableNotFoundError, UniqueViolationError
    from ragtime.desktop_db_models import (
        AuthProvider,
        ChatTaskStatus,
        FilesystemIndexStatus,
        IndexJob,
        IndexJobPhase,
        IndexMetadata,
        IndexStatus,
        InstructionSkill,
        Json,
        McpAuthMethod,
        ToolAccessLevel,
        ToolType,
        TotpPolicy,
        UsageAttemptStatus,
        User,
        UserRole,
        VectorStoreType,
        WorkspaceRole,
    )

    AppSettingsUpdateInput = dict

__all__ = [
    "AppSettingsUpdateInput",
    "AuthProvider",
    "ChatTaskStatus",
    "FilesystemIndexStatus",
    "IndexJob",
    "IndexJobPhase",
    "IndexMetadata",
    "IndexStatus",
    "InstructionSkill",
    "Json",
    "McpAuthMethod",
    "Prisma",
    "TableNotFoundError",
    "ToolAccessLevel",
    "ToolType",
    "TotpPolicy",
    "UniqueViolationError",
    "UsageAttemptStatus",
    "User",
    "UserRole",
    "VectorStoreType",
    "WorkspaceRole",
]
