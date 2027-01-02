"""The scalar writes, lookups and relation projections used by desktop handlers."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Generic, TypeVar
from uuid import uuid4

from pydantic import ValidationError

from ragtime import desktop_db_models as models
from ragtime.core.performance import track_operation
from ragtime.desktop_db_driver import DesktopDatabaseError, Pool, Session

_Row = TypeVar("_Row", bound=models.Record)
_Fields = Mapping[str, Any]
_Order = Mapping[str, str] | list[Mapping[str, str]] | None

# Correlated projections also work with INSERT/UPDATE RETURNING. Never accept
# application-supplied table names, joins or nested expression trees.
_CREATOR = "(SELECT to_jsonb(u) FROM users u WHERE u.id = r.created_by_user_id)"
_RELATIONS = {
    models.Conversation: {
        "user": "(SELECT to_jsonb(u) FROM users u WHERE u.id = r.user_id)",
        "members": "(SELECT coalesce(jsonb_agg(m), '[]') FROM conversation_members m WHERE m.conversation_id = r.id)",
    },
    models.ConversationBranch: {"createdByUser": _CREATOR},
    models.ConversationVisualizationBranch: {"createdByUser": _CREATOR},
    models.ToolConfig: {
        "group": "(SELECT to_jsonb(g) FROM tool_groups g WHERE g.id = r.group_id)",
        "instructionSkills": "(SELECT coalesce(jsonb_agg(s ORDER BY s.sort_order, s.id), '[]') FROM instruction_skills s WHERE s.tool_config_id = r.id)",
    },
}
_UNIQUE = {
    models.User: "username",
    models.ToolAccessPolicy: "toolConfigId",
    models.IndexAccessPolicy: "indexMetadataId",
    models.IndexMetadata: "name",
    models.ToolGroup: "name",
}
_CONNECT = {
    models.ChatTask: "conversation",
    models.ToolAccessPolicy: "toolConfig",
    models.IndexAccessPolicy: "indexMetadata",
}

# An unacknowledged commit may still be finishing on the old backend. Wait
# for its conversation lock before taking a fresh snapshot of the new task.
_WAIT_FOR_CLAIM = "SELECT id FROM conversations WHERE id = %s FOR UPDATE"
_SETTLE_UNDISPATCHED = """
    WITH cancelled AS (
        UPDATE chat_tasks SET status = 'cancelled', completed_at = NOW(), last_update_at = NOW()
        WHERE id = %s AND conversation_id = %s AND status = 'pending'
        RETURNING id, conversation_id
    )
    UPDATE conversations c SET active_task_id = NULL
    FROM cancelled WHERE c.id = cancelled.conversation_id AND c.active_task_id = cancelled.id
"""

# Bound the shared client's capabilities to specific repository calls. In
# particular, history can read existing snapshot links but cannot create them.
_OPERATIONS: dict[type[models.Record], set[str]] = {
    models.User: {"upsert", "create", "find_unique", "find_many", "update", "update_many"},
    models.AppSettings: {"create", "find_unique", "find_many", "update"},
    models.Conversation: {"create", "find_unique", "find_many", "update", "delete"},
    models.ConversationBranch: {"create", "find_unique", "find_first", "find_many", "update", "delete"},
    models.ConversationVisualizationBranch: {"create", "find_unique", "find_many", "update", "update_many"},
    models.ConversationMember: {"find_first"},
    models.ConversationMessageSnapshotLink: {"find_many"},
    models.ChatQueuedMessage: {"count", "create", "find_unique", "find_first", "find_many", "update_many", "delete", "delete_many"},
    models.ChatTask: {"create", "find_unique", "find_first", "find_many", "update", "update_many"},
    models.UserUsageAttempt: {"create", "find_unique", "find_many", "update"},
    models.ProviderPromptDebugRecord: {"create", "find_many"},
    models.ContentProtectionConfig: {"create", "find_unique", "update_many"},
    models.ContentProtectionDecision: {"create", "delete_many"},
    models.AuthGroupMembership: {"find_many"},
    models.ToolConfig: {"create", "find_unique", "find_many", "update", "delete"},
    models.ToolGroup: {"create", "find_unique", "find_many", "update", "delete"},
    models.ToolAccessPolicy: {"find_unique", "upsert"},
    models.IndexAccessPolicy: {"find_unique", "upsert"},
    models.InstructionSkill: {"find_many", "create", "create_many", "update", "delete"},
    models.ConversationToolSelection: {"find_many", "create", "delete_many"},
    models.ConversationToolGroupSelection: {"find_many", "create", "delete_many"},
    models.ConversationToolOption: {"find_many", "create", "delete_many"},
    models.IndexMetadata: {"find_many", "find_unique", "update"},
}


def _unsupported() -> DesktopDatabaseError:
    return DesktopDatabaseError("Unsupported desktop database operation")


def _scalar(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime) and value.tzinfo is not None:
        return value.astimezone(UTC).replace(tzinfo=None)
    if isinstance(value, dict):
        raise _unsupported()
    return value


def _bind(values: list[Any], value: Any) -> str:
    values.append(value)
    return f"${len(values)}"


@asynccontextmanager
async def session(db: Pool | Session) -> AsyncIterator[Session]:
    if isinstance(db, Session):
        yield db
    else:
        async with db.transaction() as connection:
            yield connection


class Repository(Generic[_Row]):
    def __init__(self, db: Pool | Session, model: type[_Row], table: str) -> None:
        self._db = db
        self._model = model
        self._table = table
        self._relations = _RELATIONS.get(model, {})

    def _column(self, field: str) -> str:
        if field in self._relations or field not in self._model.model_fields:
            raise _unsupported()
        return f'"{self._model.model_fields[field].alias}"'

    def _projection(self, include: _Fields | None) -> str:
        columns = ["r.*"]
        for name, enabled in (include or {}).items():
            if name not in self._relations or enabled is not True:
                raise _unsupported()
            columns.append(f'{self._relations[name]} AS "{name}"')
        return ", ".join(columns)

    def _unique(self, where: _Fields) -> str:
        if len(where) != 1:
            raise _unsupported()
        name, value = next(iter(where.items()))
        if name not in ("id", _UNIQUE.get(self._model)) or not isinstance(value, str):
            raise _unsupported()
        return self._column(name)

    def _where(self, where: _Fields, values: list[Any]) -> str:
        if not where:
            raise _unsupported()
        predicates = []
        for field, condition in where.items():
            if field == "OR" and self._model is models.ChatTask:
                if not isinstance(condition, list) or not condition or not all(isinstance(item, dict) and item.keys() == {"status"} for item in condition):
                    raise _unsupported()
                field, condition = "status", {"in": [item["status"] for item in condition]}
            column = self._column(field)
            if condition is None:
                predicates.append(f"{column} IS NULL")
            elif not isinstance(condition, dict):
                predicates.append(f"{column} = {_bind(values, _scalar(condition))}")
            elif condition.keys() == {"in"} and isinstance(condition["in"], list):
                items = ", ".join(_bind(values, _scalar(item)) for item in condition["in"])
                predicates.append(f"{column} IN ({items})" if items else "FALSE")
            elif condition.keys() == {"lt"} and isinstance(condition["lt"], datetime):
                predicates.append(f"{column} < {_bind(values, _scalar(condition['lt']))}")
            elif condition == {"not": None}:
                predicates.append(f"{column} IS NOT NULL")
            else:
                raise _unsupported()
        return " WHERE " + " AND ".join(predicates)

    def _order(self, order: _Order) -> str:
        if not order:
            return ""
        columns = []
        for item in order if isinstance(order, list) else [order]:
            if len(item) != 1:
                raise _unsupported()
            field, direction = next(iter(item.items()))
            if direction not in ("asc", "desc"):
                raise _unsupported()
            columns.append(f"{self._column(field)} {direction}")
        return " ORDER BY " + ", ".join(columns)

    def _value(self, field: str, value: Any) -> Any:
        self._column(field)
        if self._model.model_fields[field].annotation is Any and value is not None:
            from psycopg.types.json import Jsonb

            return Jsonb(getattr(value, "data", value))
        if field == "faissSearchConcurrencyMode" and value == "global_mode":
            return "global"
        return _scalar(value)

    def _insert_fields(self, data: _Fields) -> dict[str, Any]:
        fields = dict(data)
        relation = _CONNECT.get(self._model)
        if relation and relation in fields:
            reference = fields.pop(relation)
            key = relation + "Id"
            if not isinstance(reference, dict) or reference.keys() != {"connect"} or key in fields:
                raise _unsupported()
            target = reference["connect"]
            if not isinstance(target, dict) or target.keys() != {"id"} or not isinstance(target["id"], str):
                raise _unsupported()
            fields[key] = target["id"]
        if self._model not in (models.AppSettings, models.ContentProtectionConfig):
            fields.setdefault("id", str(uuid4()))
        return fields

    def _assignments(self, data: _Fields, values: list[Any]) -> str:
        if not data or "id" in data:
            raise _unsupported()
        assignments = [f"{self._column(name)} = {_bind(values, self._value(name, value))}" for name, value in data.items()]
        if "updatedAt" in self._model.model_fields and "updatedAt" not in data:
            assignments.append("updated_at = clock_timestamp()")
        return ", ".join(assignments)

    @asynccontextmanager
    async def _operation(self, method: str) -> AsyncIterator[Session]:
        if method not in _OPERATIONS[self._model]:
            raise _unsupported()
        with track_operation(f"db.{self._model.__name__}.{method}"):
            async with session(self._db) as db:
                yield db

    async def _rows(self, method: str, sql: str, values: list[Any]) -> list[_Row]:
        async with self._operation(method) as db:
            rows, _ = await db.execute(sql, tuple(values))
            try:
                for row in rows:
                    if row.get("faiss_search_concurrency_mode") == "global":
                        row["faiss_search_concurrency_mode"] = "global_mode"
                records = [self._model.model_validate(row) for row in rows]
                if method == "create" and self._model is models.ChatTask:
                    for task in records:
                        if isinstance(task, models.ChatTask) and task.status == models.ChatTaskStatus.pending:
                            db.on_undelivered_commit(_WAIT_FOR_CLAIM, task.conversationId)
                            db.on_undelivered_commit(_SETTLE_UNDISPATCHED, task.id, task.conversationId)
                return records
            except ValidationError:
                raise DesktopDatabaseError("Invalid desktop database record") from None

    async def _affected(self, method: str, sql: str, values: list[Any]) -> int:
        async with self._operation(method) as db:
            _, count = await db.execute(sql, tuple(values))
            return count

    async def find_many(self, *, where: _Fields | None = None, include: _Fields | None = None, order: _Order = None, take: int | None = None) -> list[_Row]:
        values: list[Any] = []
        sql = f"SELECT {self._projection(include)} FROM {self._table} r"
        if where:
            sql += self._where(where, values)
        sql += self._order(order)
        if take is not None:
            if type(take) is not int or take < 0:
                raise _unsupported()
            sql += f" LIMIT {_bind(values, take)}"
        return await self._rows("find_many", sql, values)

    async def find_unique(self, *, where: _Fields, include: _Fields | None = None) -> _Row | None:
        column = self._unique(where)
        rows = await self._rows("find_unique", f"SELECT {self._projection(include)} FROM {self._table} r WHERE {column} = $1", list(where.values()))
        return rows[0] if rows else None

    async def find_first(self, *, where: _Fields, order: _Order = None) -> _Row | None:
        values: list[Any] = []
        sql = f"SELECT r.* FROM {self._table} r{self._where(where, values)}{self._order(order)} LIMIT 1"
        rows = await self._rows("find_first", sql, values)
        return rows[0] if rows else None

    async def count(self, *, where: _Fields) -> int:
        values: list[Any] = []
        sql = f"SELECT count(*) AS n FROM {self._table}{self._where(where, values)}"
        async with self._operation("count") as db:
            rows, _ = await db.execute(sql, tuple(values))
            return int(rows[0]["n"])

    def _insert(self, fields: _Fields, values: list[Any]) -> str:
        columns = ", ".join(self._column(name) for name in fields)
        binds = ", ".join(_bind(values, self._value(name, value)) for name, value in fields.items())
        return f"INSERT INTO {self._table} AS r ({columns}) VALUES ({binds})"

    async def create(self, *, data: _Fields, include: _Fields | None = None) -> _Row:
        values: list[Any] = []
        sql = self._insert(self._insert_fields(data), values)
        rows = await self._rows("create", f"{sql} RETURNING {self._projection(include)}", values)
        return rows[0]

    async def create_many(self, *, data: Sequence[Mapping[str, Any]]) -> int:
        async with self._operation("create_many") as db:
            count = 0
            for item in data:
                values: list[Any] = []
                sql = self._insert(self._insert_fields(item), values)
                _, affected = await db.execute(sql, tuple(values))
                count += affected
            return count

    async def upsert(self, *, where: _Fields, data: _Fields) -> _Row:
        key = self._unique(where)
        if self._model not in (models.User, models.ToolAccessPolicy, models.IndexAccessPolicy) or data.keys() != {"create", "update"}:
            raise _unsupported()
        create = self._insert_fields(data["create"])
        if any(create.get(k) != v for k, v in where.items()):
            raise _unsupported()
        values: list[Any] = []
        sql = self._insert(create, values)
        update = self._assignments(data["update"], values) if data["update"] else f"{key} = EXCLUDED.{key}"
        rows = await self._rows("upsert", f"{sql} ON CONFLICT ({key}) DO UPDATE SET {update} RETURNING r.*", values)
        return rows[0]

    async def update(self, *, where: _Fields, data: _Fields, include: _Fields | None = None) -> _Row | None:
        self._unique(where)
        values: list[Any] = []
        sql = f"UPDATE {self._table} AS r SET {self._assignments(data, values)}{self._where(where, values)} RETURNING {self._projection(include)}"
        rows = await self._rows("update", sql, values)
        return rows[0] if rows else None

    async def update_many(self, *, where: _Fields, data: _Fields) -> int:
        values: list[Any] = []
        sql = f"UPDATE {self._table} SET {self._assignments(data, values)}{self._where(where, values)}"
        return await self._affected("update_many", sql, values)

    async def delete(self, *, where: _Fields) -> _Row | None:
        key = self._unique(where)
        rows = await self._rows("delete", f"DELETE FROM {self._table} WHERE {key} = $1 RETURNING *", list(where.values()))
        return rows[0] if rows else None

    async def delete_many(self, *, where: _Fields) -> int:
        values: list[Any] = []
        return await self._affected("delete_many", f"DELETE FROM {self._table}{self._where(where, values)}", values)
