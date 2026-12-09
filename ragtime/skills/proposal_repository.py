"""Persistence for instruction skill proposals."""

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from typing import Any, cast

from ragtime.core.database import get_db
from ragtime.skills.contract import MAX_PENDING_PROPOSALS_PER_TOOL, MAX_PROPOSALS_PER_USER_PER_DAY
from ragtime.skills.models import CreateInstructionSkill, InstructionSkill
from ragtime.skills.repository import instruction_skill_response


class ProposalRepositoryError(Exception):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


USER_LOCK_NAMESPACE = 1936741
TOOL_LOCK_NAMESPACE = 1936742


def content_hash(*parts: str) -> str:
    return sha256("\0".join(parts).encode("utf-8")).hexdigest()


def _skill_data(skill: CreateInstructionSkill) -> dict[str, Any]:
    data = skill.model_dump()
    data["sortOrder"] = data.pop("sort_order")
    return data


async def list_proposals(tool_id: str, status: str = "pending", limit: int = 100, offset: int = 0) -> list[Any]:
    db = await get_db()
    where: dict[str, Any] = {"toolConfigId": tool_id}
    if status != "all":
        where["status"] = status
    return await db.instructionskillproposal.find_many(where=cast(Any, where), order={"createdAt": "asc"}, take=limit, skip=offset)


async def get_proposal(tool_id: str, proposal_id: str) -> Any:
    db = await get_db()
    return await db.instructionskillproposal.find_first(where={"id": proposal_id, "toolConfigId": tool_id})


async def name_exists(tool_id: str, name: str) -> bool:
    db = await get_db()
    return await db.instructionskill.find_first(where={"toolConfigId": tool_id, "name": name}) is not None


async def get_user(user_id: str) -> Any:
    db = await get_db()
    return await db.user.find_unique(where={"id": user_id})


async def insert_with_limits(data: dict[str, Any]) -> Any:
    db = await get_db()
    async with db.tx(max_wait=timedelta(seconds=15), timeout=timedelta(seconds=30)) as tx:
        await tx.execute_raw("SELECT pg_advisory_xact_lock($1::int, hashtext($2))", USER_LOCK_NAMESPACE, data["proposedById"])
        await tx.execute_raw("SELECT pg_advisory_xact_lock($1::int, hashtext($2))", TOOL_LOCK_NAMESPACE, data["toolConfigId"])
        duplicate = await tx.instructionskillproposal.find_first(
            where={"toolConfigId": data["toolConfigId"], "contentHash": data["contentHash"], "status": {"in": ["pending", "rejected"]}}
        )
        if duplicate:
            raise ProposalRepositoryError("duplicate_proposal")
        if await tx.instructionskillproposal.count(where={"toolConfigId": data["toolConfigId"], "status": "pending"}) >= MAX_PENDING_PROPOSALS_PER_TOOL:
            raise ProposalRepositoryError("too_many_pending")
        since = datetime.now(timezone.utc) - timedelta(days=1)
        if await tx.instructionskillproposal.count(where={"proposedById": data["proposedById"], "createdAt": {"gte": since}}) >= MAX_PROPOSALS_PER_USER_PER_DAY:
            raise ProposalRepositoryError("daily_limit_reached")
        if data.get("targetSkillId"):
            target = await tx.instructionskill.find_first(where={"id": data["targetSkillId"], "toolConfigId": data["toolConfigId"], "enabled": True})
            if target is None:
                raise ProposalRepositoryError("skill_not_available")
            data = {**data, "targetContentHash": content_hash(target.name, target.description, target.content)}
        return await tx.instructionskillproposal.create(data=cast(Any, data))


async def publish_proposal(
    tool_id: str, proposal_id: str, reviewer: Any, build: Callable[[Any, list[InstructionSkill]], tuple[str | None, CreateInstructionSkill]]
) -> tuple[Any, Any]:
    db = await get_db()
    async with db.tx(max_wait=timedelta(seconds=15), timeout=timedelta(seconds=30)) as tx:
        await tx.execute_raw("SELECT pg_advisory_xact_lock($1::int, hashtext($2))", TOOL_LOCK_NAMESPACE, tool_id)
        proposal = await tx.instructionskillproposal.find_first(where={"id": proposal_id, "toolConfigId": tool_id})
        if proposal is None:
            raise ProposalRepositoryError("not_found")
        if proposal.status != "pending":
            raise ProposalRepositoryError("already_reviewed")
        rows = await tx.instructionskill.find_many(where={"toolConfigId": tool_id})
        skills = [instruction_skill_response(row, "tool", tool_id) for row in rows]
        skill_id, skill = build(proposal, skills)
        data = _skill_data(skill)
        if skill_id:
            target = next((row for row in rows if row.id == skill_id), None)
            if target is None:
                raise ProposalRepositoryError("target_missing")
            count = await tx.instructionskill.update_many(
                where={
                    "id": skill_id,
                    "toolConfigId": tool_id,
                    "updatedAt": target.updatedAt,
                    "name": target.name,
                    "description": target.description,
                    "content": target.content,
                    "mode": target.mode,
                    "enabled": target.enabled,
                    "sortOrder": target.sortOrder,
                },
                data=cast(Any, data),
            )
            if count != 1:
                raise ProposalRepositoryError("target_changed")
            record = await tx.instructionskill.find_first(where={"id": skill_id, "toolConfigId": tool_id})
            if record is None:
                raise ProposalRepositoryError("target_missing")
        else:
            record = await tx.instructionskill.create(data=cast(Any, {**data, "toolConfigId": tool_id}))
        count = await tx.instructionskillproposal.update_many(
            where={"id": proposal_id, "toolConfigId": tool_id, "status": "pending"},
            data=cast(
                Any,
                {
                    "status": "published",
                    "reviewedById": reviewer.id,
                    "reviewedByName": reviewer.displayName or reviewer.username,
                    "reviewedAt": datetime.now(timezone.utc),
                    "publishedSkillId": record.id,
                },
            ),
        )
        if count != 1:
            raise ProposalRepositoryError("already_reviewed")
        proposal = await tx.instructionskillproposal.find_first(where={"id": proposal_id, "toolConfigId": tool_id})
        return instruction_skill_response(record, "tool", tool_id), proposal


async def reject_proposal(tool_id: str, proposal_id: str, reviewer: Any) -> Any:
    db = await get_db()
    async with db.tx() as tx:
        count = await tx.instructionskillproposal.update_many(
            where={"id": proposal_id, "toolConfigId": tool_id, "status": "pending"},
            data=cast(
                Any,
                {
                    "status": "rejected",
                    "reviewedById": reviewer.id,
                    "reviewedByName": reviewer.displayName or reviewer.username,
                    "reviewedAt": datetime.now(timezone.utc),
                },
            ),
        )
        if count != 1:
            raise ProposalRepositoryError("already_reviewed")
        return await tx.instructionskillproposal.find_first(where={"id": proposal_id, "toolConfigId": tool_id})


async def delete_proposal(tool_id: str, proposal_id: str) -> int:
    db = await get_db()
    return await db.instructionskillproposal.delete_many(where={"id": proposal_id, "toolConfigId": tool_id})


async def pending_counts() -> dict[str, int]:
    db = await get_db()
    rows = await db.query_raw("SELECT tool_config_id, COUNT(*) AS count FROM instruction_skill_proposals WHERE status = 'pending' GROUP BY tool_config_id")
    return {row["tool_config_id"]: int(row["count"]) for row in rows}
