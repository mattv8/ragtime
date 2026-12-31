"""Maintained, private PostgreSQL client for the desktop application."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any

from ragtime import desktop_db_models as models
from ragtime.core.performance import track_operation
from ragtime.desktop_db_driver import DesktopDatabaseError, Pool, Session, raw_value
from ragtime.desktop_db_repository import Repository, session

__all__ = ["DesktopDatabase", "DesktopDatabaseError"]


def _seconds(duration: timedelta | int) -> float:
    value = duration.total_seconds() if isinstance(duration, timedelta) else duration / 1000
    if value <= 0:
        raise ValueError("Database timeout must be positive")
    return value


class DesktopQueries:
    def __init__(self, db: Pool | Session) -> None:
        self._db = db
        self.user = Repository(db, models.User, "users")
        self.appsettings = Repository(db, models.AppSettings, "app_settings")
        self.conversation = Repository(db, models.Conversation, "conversations")
        self.conversationbranch = Repository(db, models.ConversationBranch, "conversation_branches")
        self.conversationvisualizationbranch = Repository(db, models.ConversationVisualizationBranch, "conversation_visualization_branches")
        self.conversationmember = Repository(db, models.ConversationMember, "conversation_members")
        self.conversationmessagesnapshotlink = Repository(db, models.ConversationMessageSnapshotLink, "conversation_message_snapshot_links")
        self.chatqueuedmessage = Repository(db, models.ChatQueuedMessage, "chat_queued_messages")
        self.chattask = Repository(db, models.ChatTask, "chat_tasks")
        self.userusageattempt = Repository(db, models.UserUsageAttempt, "user_usage_attempts")
        self.providerpromptdebugrecord = Repository(db, models.ProviderPromptDebugRecord, "provider_prompt_debug_records")
        self.contentprotectionconfig = Repository(db, models.ContentProtectionConfig, "content_protection_config")
        self.contentprotectiondecision = Repository(db, models.ContentProtectionDecision, "content_protection_decisions")
        self.authgroupmembership = Repository(db, models.AuthGroupMembership, "auth_group_memberships")
        self.toolconfig = Repository(db, models.ToolConfig, "tool_configs")
        self.toolgroup = Repository(db, models.ToolGroup, "tool_groups")
        self.toolaccesspolicy = Repository(db, models.ToolAccessPolicy, "tool_access_policies")
        self.instructionskill = Repository(db, models.InstructionSkill, "instruction_skills")
        self.conversationtoolselection = Repository(db, models.ConversationToolSelection, "conversation_tool_selections")
        self.conversationtoolgroupselection = Repository(db, models.ConversationToolGroupSelection, "conversation_tool_group_selections")
        self.conversationtooloption = Repository(db, models.ConversationToolOption, "conversation_tool_options")
        self.indexmetadata = Repository(db, models.IndexMetadata, "index_metadata")
        self.indexaccesspolicy = Repository(db, models.IndexAccessPolicy, "index_access_policies")

    async def _execute(self, sql: str, parameters: tuple[Any, ...]) -> tuple[list[dict[str, Any]], int]:
        async with session(self._db) as connection:
            return await connection.execute(sql, parameters)

    async def query_raw(self, query: str, *args: Any) -> list[dict[str, Any]]:
        with track_operation("db.raw.query_raw"):
            rows, _ = await self._execute(query, args)
            return [{name: raw_value(value) for name, value in row.items()} for row in rows]

    async def execute_raw(self, query: str, *args: Any) -> int:
        with track_operation("db.raw.execute_raw"):
            _, count = await self._execute(query, args)
            return count


class DesktopDatabase(DesktopQueries):
    def __init__(self, database_url: str) -> None:
        self._pool = Pool(database_url)
        super().__init__(self._pool)

    async def connect(self) -> None:
        await self._pool.connect()

    async def disconnect(self) -> None:
        await self._pool.disconnect()

    def is_connected(self) -> bool:
        return self._pool.is_connected()

    @asynccontextmanager
    async def tx(self, *, max_wait: timedelta | int = 2000, timeout: timedelta | int = 5000) -> AsyncIterator[DesktopQueries]:
        async with self._pool.transaction(_seconds(max_wait), _seconds(timeout)) as connection:
            yield DesktopQueries(connection)
