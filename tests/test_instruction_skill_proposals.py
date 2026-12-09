"""Validation tests for instruction skill proposal arguments."""

import asyncio
import os
import unittest
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import httpx
from fastapi import FastAPI
from prisma import Json, Prisma
from prisma.enums import ToolType
from prisma.errors import UniqueViolationError
from pydantic import ValidationError

from ragtime.core.security import require_admin
from ragtime.skills import proposal_repository, proposals
from ragtime.skills.contract import (
    MAX_PENDING_PROPOSALS_PER_TOOL,
    MAX_PROPOSALS_PER_USER_PER_DAY,
    SKILL_CONTENT_MAX_LENGTH,
    SKILL_DESCRIPTION_MAX_LENGTH,
    SKILL_PROPOSAL_REASON_MAX_LENGTH,
    SkillRecord,
)
from ragtime.skills.models import CreateInstructionSkill, InstructionSkill, ProposeSkillInput, PublishSkillProposal
from ragtime.skills.routes import router


class ProposeSkillInputTests(unittest.TestCase):
    def test_accepts_valid_arguments(self):
        value = ProposeSkillInput(tool="tool", name="new-skill", description="Description", content="Instructions", reason="Useful")
        self.assertEqual(value.name, "new-skill")

    def test_rejects_blank_and_oversized_text(self):
        valid = {"description": "Description", "content": "Instructions", "reason": "Useful"}
        for name, limit in (
            ("description", SKILL_DESCRIPTION_MAX_LENGTH),
            ("content", SKILL_CONTENT_MAX_LENGTH),
            ("reason", SKILL_PROPOSAL_REASON_MAX_LENGTH),
        ):
            for value in (" ", "x" * (limit + 1)):
                with self.subTest(name=name, value_length=len(value)), self.assertRaises(ValidationError):
                    ProposeSkillInput.model_validate({**valid, name: value})

    def test_rejects_extra_fields(self):
        with self.assertRaises(ValidationError):
            ProposeSkillInput.model_validate({"description": "d", "content": "c", "reason": "r", "unexpected": True})

    def test_schema_has_no_titles_or_definitions(self):
        schema = proposals.PROPOSE_SKILL_INPUT_SCHEMA
        self.assertEqual(schema["type"], "object")
        self.assertNotIn("additionalProperties", schema)
        self.assertEqual(schema["required"], ["description", "content", "reason"])
        for key in ("anyOf", "default", "title", "$defs", "minLength", "maxLength", "pattern"):
            self.assertNotIn(f"'{key}'", str(schema))
        for field, maximum in (("tool", 200), ("name", 64), ("skill_uri", 300)):
            self.assertEqual(schema["properties"][field]["type"], "string")
            self.assertIn(f"{maximum:,}", schema["properties"][field]["description"])
        for field, maximum in (("tool", 200), ("skill_uri", 300)):
            with self.assertRaises(ValidationError):
                ProposeSkillInput.model_validate({"description": "d", "content": "c", "reason": "r", field: "x" * (maximum + 1)})

    def test_rejects_nul(self):
        for field in ("tool", "name", "skill_uri", "description", "content", "reason"):
            with self.subTest(field=field), self.assertRaises(ValidationError):
                ProposeSkillInput.model_validate({"description": "d", "content": "c", "reason": "r", field: "x\x00y"})
        for field in ("name", "description", "content"):
            with self.subTest(field=field), self.assertRaises(ValidationError):
                PublishSkillProposal.model_validate({field: "x\x00y"})


class ProposalServiceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tool = {"id": "tool-id", "name": "Tool", "skills": []}
        self.catalog = proposals.ProposalCatalog({"tool": self.tool}, {})
        self.proposer = proposals.SkillProposer("user", "mcp", "default")
        self.args = {"tool": "Tool", "name": "guide", "description": "desc", "content": "body", "reason": "why"}
        self.user = SimpleNamespace(displayName="Display", username="username")

    async def invoke(self, args=None):
        return await proposals.propose_skill(self.catalog, self.proposer, self.args if args is None else args)

    async def test_invalid_and_unavailable(self):
        cases = [
            ({**self.args, "content": "secret", "extra": "secret"}, "invalid_arguments"),
            ({"description": "d", "content": "c", "reason": "r"}, "invalid_arguments"),
            ({**self.args, "skill_uri": "uri"}, "invalid_arguments"),
            ({**self.args, "name": None}, "invalid_arguments"),
            ({**self.args, "tool": None}, "invalid_arguments"),
            ({**self.args, "skill_uri": ""}, "invalid_arguments"),
            ({**self.args, "tool": "missing"}, "tool_not_available"),
            ({**self.args, "name": "Bad name"}, "invalid_arguments"),
            ({"skill_uri": "missing", "description": "d", "content": "c", "reason": "r"}, "skill_not_available"),
        ]
        for arguments, code in cases:
            with self.subTest(code=code), self.assertRaises(proposals.SkillProposalError) as context:
                await self.invoke(arguments)
            self.assertEqual(context.exception.code, code)
            self.assertNotIn("secret", context.exception.message)
        with self.assertRaises(proposals.SkillProposalError) as context:
            await self.invoke({**self.args, "sensitive-key": "secret"})
        self.assertEqual(context.exception.message, "arguments: unexpected field")

    async def test_builtin_and_existing_names(self):
        skill: SkillRecord = {"id": "builtin:guide", "name": "guide", "description": "d", "content": "c", "mode": "on_demand", "sort_order": 0}
        self.tool["skills"] = [skill]
        self.catalog.skills["uri"] = (self.tool, skill)
        for arguments in (self.args, {"skill_uri": "uri", "description": "d", "content": "c", "reason": "r"}):
            with self.assertRaises(proposals.SkillProposalError) as context:
                await self.invoke(arguments)
            self.assertEqual(context.exception.code, "builtin_skill")
        skill["id"] = "admin"
        with self.assertRaises(proposals.SkillProposalError) as context:
            await self.invoke()
        self.assertEqual(context.exception.code, "name_taken")
        self.tool["skills"] = []
        with mock.patch.object(proposal_repository, "name_exists", mock.AsyncMock(return_value=True)):
            with self.assertRaises(proposals.SkillProposalError) as context:
                await self.invoke()
        self.assertEqual(context.exception.code, "name_taken")

    async def test_user_limits_and_success(self):
        with (
            mock.patch.object(proposal_repository, "name_exists", mock.AsyncMock(return_value=False)),
            mock.patch.object(proposal_repository, "get_user", mock.AsyncMock(return_value=None)) as get_user,
            mock.patch.object(proposal_repository, "insert_with_limits", mock.AsyncMock(return_value=SimpleNamespace(id="proposal"))) as insert,
            mock.patch("ragtime.skills.routes._refresh", mock.AsyncMock()) as refresh,
            mock.patch("ragtime.skills.routes.invalidate_settings_cache") as invalidate,
            mock.patch("ragtime.skills.routes.notify_tools_changed") as notify,
            mock.patch("ragtime.skills.routes.rag.initialize", mock.AsyncMock()) as initialize,
        ):
            with self.assertRaises(proposals.SkillProposalError) as context:
                await self.invoke()
            self.assertEqual(context.exception.code, "not_allowed")
            get_user.return_value = self.user
            for code in ("duplicate_proposal", "too_many_pending", "daily_limit_reached", "skill_not_available"):
                insert.side_effect = proposal_repository.ProposalRepositoryError(code)
                with self.assertRaises(proposals.SkillProposalError) as context:
                    await self.invoke()
                self.assertEqual(context.exception.code, code)
                if code == "too_many_pending":
                    self.assertEqual(context.exception.message, f"This tool already has {MAX_PENDING_PROPOSALS_PER_TOOL} proposals waiting for review.")
                if code == "daily_limit_reached":
                    self.assertEqual(context.exception.message, f"You have reached the limit of {MAX_PROPOSALS_PER_USER_PER_DAY} proposals in 24 hours.")
            insert.side_effect = None
            result = await self.invoke()
            self.assertEqual(result["kind"], "new")
            self.assertEqual(result["proposal_id"], "proposal")
            call = insert.await_args
            assert call is not None
            data = call.args[0]
            self.assertEqual((data["proposedByName"], data["sourceRoute"], data["targetSkillId"]), ("Display", "default", None))
            skill: SkillRecord = {"id": "s", "name": "guide", "description": "old", "content": "old", "mode": "on_demand", "sort_order": 0}
            self.catalog.skills["uri"] = (self.tool, skill)
            result = await self.invoke({"skill_uri": "uri", "description": "d", "content": "c", "reason": "r"})
            self.assertEqual(result["kind"], "revision")
            call = insert.await_args
            assert call is not None
            self.assertEqual(call.args[0]["targetSkillId"], "s")
            self.proposer = proposals.SkillProposer("user", "chat", "unexpected-route")
            await self.invoke({"skill_uri": "uri", "description": "d", "content": "c", "reason": "r"})
            call = insert.await_args
            assert call is not None
            self.assertIsNone(call.args[0]["sourceRoute"])
            refresh.assert_not_awaited()
            invalidate.assert_not_called()
            notify.assert_not_called()
            initialize.assert_not_awaited()


class ProposalRepositoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_list_and_pending_counts(self):
        model = SimpleNamespace(find_many=mock.AsyncMock(return_value=[]))
        db = SimpleNamespace(instructionskillproposal=model, query_raw=mock.AsyncMock(return_value=[{"tool_config_id": "t", "count": 2}]))
        with mock.patch.object(proposal_repository, "get_db", mock.AsyncMock(return_value=db)):
            await proposal_repository.list_proposals("t")
            self.assertEqual(
                model.find_many.await_args.kwargs, {"where": {"toolConfigId": "t", "status": "pending"}, "order": {"createdAt": "asc"}, "take": 100, "skip": 0}
            )
            await proposal_repository.list_proposals("t", "all", 20, 5)
            self.assertEqual(model.find_many.await_args.kwargs["where"], {"toolConfigId": "t"})
            self.assertEqual((model.find_many.await_args.kwargs["take"], model.find_many.await_args.kwargs["skip"]), (20, 5))
            self.assertEqual(await proposal_repository.pending_counts(), {"t": 2})

    async def test_limits_and_lock_order(self):
        model = SimpleNamespace(
            find_first=mock.AsyncMock(return_value=None), count=mock.AsyncMock(side_effect=[0, 0]), create=mock.AsyncMock(return_value="created")
        )
        skills = SimpleNamespace(find_first=mock.AsyncMock(), create=mock.AsyncMock(), update=mock.AsyncMock())
        tx = SimpleNamespace(execute_raw=mock.AsyncMock(), instructionskillproposal=model, instructionskill=skills)
        manager = mock.MagicMock()
        manager.__aenter__ = mock.AsyncMock(return_value=tx)
        manager.__aexit__ = mock.AsyncMock(return_value=False)
        db = SimpleNamespace(tx=mock.MagicMock(return_value=manager))
        data = {"proposedById": "u", "toolConfigId": "t", "contentHash": "h"}
        with mock.patch.object(proposal_repository, "get_db", mock.AsyncMock(return_value=db)):
            self.assertEqual(await proposal_repository.insert_with_limits(data), "created")
            self.assertEqual(
                [call.args for call in tx.execute_raw.await_args_list],
                [
                    ("SELECT pg_advisory_xact_lock($1::int, hashtext($2))", proposal_repository.USER_LOCK_NAMESPACE, "u"),
                    ("SELECT pg_advisory_xact_lock($1::int, hashtext($2))", proposal_repository.TOOL_LOCK_NAMESPACE, "t"),
                ],
            )
            skills.create.assert_not_awaited()
            skills.update.assert_not_awaited()
            for duplicate, counts, code in [(True, [], "duplicate_proposal"), (False, [20], "too_many_pending"), (False, [0, 10], "daily_limit_reached")]:
                model.find_first.return_value = duplicate
                model.count.side_effect = counts
                with self.assertRaises(proposal_repository.ProposalRepositoryError) as context:
                    await proposal_repository.insert_with_limits(data)
                self.assertEqual(context.exception.code, code)

    async def test_revision_target_and_conditional_publish(self):
        model = SimpleNamespace(
            find_first=mock.AsyncMock(return_value=None),
            count=mock.AsyncMock(side_effect=[0, 0]),
            create=mock.AsyncMock(return_value="ok"),
            update_many=mock.AsyncMock(return_value=0),
        )
        target = SimpleNamespace(name="guide", description="old", content="body")
        tx = SimpleNamespace(
            execute_raw=mock.AsyncMock(), instructionskillproposal=model, instructionskill=SimpleNamespace(find_first=mock.AsyncMock(return_value=target))
        )
        manager = mock.MagicMock()
        manager.__aenter__ = mock.AsyncMock(return_value=tx)
        manager.__aexit__ = mock.AsyncMock(return_value=False)
        db = SimpleNamespace(tx=mock.MagicMock(return_value=manager))
        data = {"proposedById": "u", "toolConfigId": "t", "contentHash": "h", "targetSkillId": "s"}
        with mock.patch.object(proposal_repository, "get_db", mock.AsyncMock(return_value=db)):
            await proposal_repository.insert_with_limits(data)
            self.assertEqual(model.create.await_args.kwargs["data"]["targetContentHash"], proposal_repository.content_hash("guide", "old", "body"))
            model.count.side_effect = [0, 0]
            tx.instructionskill.find_first.return_value = None
            with self.assertRaises(proposal_repository.ProposalRepositoryError) as context:
                await proposal_repository.insert_with_limits(data)
            self.assertEqual(context.exception.code, "skill_not_available")

    async def test_publish_writes_skill_and_proposal_in_transaction(self):
        now = datetime.now(timezone.utc)
        row = SimpleNamespace(id="s", name="guide", description="d", content="c", mode="on_demand", enabled=True, sortOrder=0, createdAt=now, updatedAt=now)
        pending = SimpleNamespace(status="pending")
        model = SimpleNamespace(find_first=mock.AsyncMock(return_value=pending), update_many=mock.AsyncMock(return_value=1))
        skills = SimpleNamespace(create=mock.AsyncMock(return_value=row), update=mock.AsyncMock(return_value=row), find_many=mock.AsyncMock(return_value=[]))
        tx = SimpleNamespace(execute_raw=mock.AsyncMock(), instructionskillproposal=model, instructionskill=skills)
        manager = mock.MagicMock()
        manager.__aenter__ = mock.AsyncMock(return_value=tx)
        manager.__aexit__ = mock.AsyncMock(return_value=False)
        db = SimpleNamespace(tx=mock.MagicMock(return_value=manager))
        reviewer = SimpleNamespace(id="u", displayName=None, username="admin")
        skill = CreateInstructionSkill(name="guide", description="d", content="c")
        with mock.patch.object(proposal_repository, "get_db", mock.AsyncMock(return_value=db)):
            calls = mock.MagicMock()
            calls.attach_mock(skills.create, "create")
            calls.attach_mock(model.update_many, "review")
            result, proposal = await proposal_repository.publish_proposal("t", "p", reviewer, lambda proposal, skills: (None, skill))
            self.assertEqual((result.id, proposal), ("s", pending))
            self.assertEqual([call[0] for call in calls.mock_calls], ["create", "review"])
            self.assertEqual(skills.create.await_args.kwargs["data"]["sortOrder"], 0)
            self.assertNotIn("sort_order", skills.create.await_args.kwargs["data"])
            self.assertEqual(model.update_many.await_args.kwargs["data"]["publishedSkillId"], "s")
            self.assertEqual(model.update_many.await_args.kwargs["data"]["reviewedByName"], "admin")
            self.assertEqual(
                tx.execute_raw.await_args.args, ("SELECT pg_advisory_xact_lock($1::int, hashtext($2))", proposal_repository.TOOL_LOCK_NAMESPACE, "t")
            )
            model.update_many.return_value = 0
            with self.assertRaises(proposal_repository.ProposalRepositoryError):
                await proposal_repository.publish_proposal("t", "p", reviewer, lambda proposal, skills: (None, skill))
            self.assertIs(manager.__aexit__.await_args.args[0], proposal_repository.ProposalRepositoryError)

            def fail_build(proposal, skills):
                raise ValueError("validation")

            with self.assertRaises(ValueError):
                await proposal_repository.publish_proposal("t", "p", reviewer, fail_build)
            self.assertIs(manager.__aexit__.await_args.args[0], ValueError)
            for row, expected in ((None, "not_found"), (SimpleNamespace(status="rejected"), "already_reviewed")):
                model.find_first.return_value = row
                with self.assertRaises(proposal_repository.ProposalRepositoryError) as context:
                    await proposal_repository.publish_proposal("t", "p", reviewer, lambda proposal, skills: (None, skill))
                self.assertEqual(context.exception.code, expected)

    async def test_reject_uses_pending_condition(self):
        model = SimpleNamespace(update_many=mock.AsyncMock(return_value=1), find_first=mock.AsyncMock(return_value="rejected"))
        manager = mock.MagicMock()
        manager.__aenter__ = mock.AsyncMock(return_value=SimpleNamespace(instructionskillproposal=model))
        manager.__aexit__ = mock.AsyncMock(return_value=False)
        db = SimpleNamespace(tx=mock.MagicMock(return_value=manager))
        reviewer = SimpleNamespace(id="u", displayName="Admin", username="admin")
        with mock.patch.object(proposal_repository, "get_db", mock.AsyncMock(return_value=db)):
            self.assertEqual(await proposal_repository.reject_proposal("t", "p", reviewer), "rejected")
            self.assertEqual(model.update_many.await_args.kwargs["where"]["status"], "pending")
            model.update_many.return_value = 0
            with self.assertRaises(proposal_repository.ProposalRepositoryError):
                await proposal_repository.reject_proposal("t", "p", reviewer)

    async def test_revision_is_conditioned_on_fetched_timestamp(self):
        now = datetime.now(timezone.utc).replace(microsecond=123000)
        row = SimpleNamespace(id="s", name="guide", description="d", content="c", mode="on_demand", enabled=True, sortOrder=0, createdAt=now, updatedAt=now)
        model = SimpleNamespace(find_first=mock.AsyncMock(return_value=SimpleNamespace(status="pending")), update_many=mock.AsyncMock(return_value=1))
        skills = SimpleNamespace(
            find_many=mock.AsyncMock(return_value=[row]), update_many=mock.AsyncMock(return_value=0), find_first=mock.AsyncMock(return_value=row)
        )
        tx = SimpleNamespace(execute_raw=mock.AsyncMock(), instructionskillproposal=model, instructionskill=skills)
        manager = mock.MagicMock()
        manager.__aenter__ = mock.AsyncMock(return_value=tx)
        manager.__aexit__ = mock.AsyncMock(return_value=False)
        db = SimpleNamespace(tx=mock.MagicMock(return_value=manager))
        reviewer = SimpleNamespace(id="u", displayName="Admin", username="admin")
        skill = CreateInstructionSkill(name="guide", description="d", content="new")
        with mock.patch.object(proposal_repository, "get_db", mock.AsyncMock(return_value=db)):
            with self.assertRaises(proposal_repository.ProposalRepositoryError) as context:
                await proposal_repository.publish_proposal("t", "p", reviewer, lambda proposal, skills: ("s", skill))
            self.assertEqual(context.exception.code, "target_changed")
            self.assertEqual(
                skills.update_many.await_args.kwargs["where"],
                {
                    "id": "s",
                    "toolConfigId": "t",
                    "updatedAt": now,
                    "name": "guide",
                    "description": "d",
                    "content": "c",
                    "mode": "on_demand",
                    "enabled": True,
                    "sortOrder": 0,
                },
            )
            model.update_many.assert_not_awaited()
            self.assertIs(manager.__aexit__.await_args.args[0], proposal_repository.ProposalRepositoryError)


class ProposalRouteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id="admin", displayName="Admin", username="admin")
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        now = datetime.now(timezone.utc)
        self.skill = InstructionSkill(
            id="s",
            owner_kind="tool",
            owner_id="t",
            name="guide",
            description="old",
            content="old",
            mode="always",
            enabled=True,
            sort_order=7,
            uri="skill://tools/t/guide/SKILL.md",
            created_at=now,
            updated_at=now,
        )
        self.proposal = SimpleNamespace(
            id="p",
            toolConfigId="t",
            kind="revision",
            status="pending",
            name="guide",
            description="new",
            content="new",
            reason="why",
            source="chat",
            sourceRoute=None,
            proposedById="u",
            proposedByName="User",
            targetSkillId="s",
            targetContentHash=proposal_repository.content_hash("guide", "old", "old"),
            reviewedByName=None,
            reviewedAt=None,
            publishedSkillId=None,
            createdAt=now,
        )

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_list_and_target_changed(self):
        with (
            mock.patch("ragtime.skills.routes.repository.owner_exists", mock.AsyncMock(return_value=True)) as exists,
            mock.patch("ragtime.skills.routes.repository.list_instruction_skills", mock.AsyncMock(return_value=[self.skill])),
            mock.patch.object(proposal_repository, "list_proposals", mock.AsyncMock(return_value=[self.proposal])) as listing,
        ):
            response = await self.client.get("/indexes/tools/t/skill-proposals")
            self.assertFalse(response.json()[0]["target_changed"])
            listing.assert_awaited_with("t", "pending", 100, 0)
            self.proposal.targetContentHash = "different"
            response = await self.client.get("/indexes/tools/t/skill-proposals?status=all")
            self.assertTrue(response.json()[0]["target_changed"])
            listing.assert_awaited_with("t", "all", 100, 0)
            await self.client.get("/indexes/tools/t/skill-proposals?limit=20&offset=3")
            listing.assert_awaited_with("t", "pending", 20, 3)
            for query in ("limit=0", "limit=201", "offset=-1"):
                self.assertEqual((await self.client.get("/indexes/tools/t/skill-proposals?" + query)).status_code, 422)
            self.proposal.targetSkillId = None
            self.assertFalse((await self.client.get("/indexes/tools/t/skill-proposals")).json()[0]["target_changed"])
            self.proposal.kind = "new"
            self.proposal.targetSkillId = "s"
            self.assertFalse((await self.client.get("/indexes/tools/t/skill-proposals")).json()[0]["target_changed"])
            exists.return_value = False
            self.assertEqual((await self.client.get("/indexes/tools/no/skill-proposals")).status_code, 404)

    async def test_publish_revision_and_new(self):
        reviewed = SimpleNamespace(**{**vars(self.proposal), "status": "published", "publishedSkillId": "s", "reviewedByName": "Admin"})
        with (
            mock.patch.object(proposal_repository, "get_proposal", mock.AsyncMock(return_value=self.proposal)) as get,
            mock.patch("ragtime.skills.routes.repository.owner_exists", mock.AsyncMock(return_value=True)),
            mock.patch("ragtime.skills.routes.repository.list_instruction_skills", mock.AsyncMock(return_value=[self.skill])) as listing,
            mock.patch.object(proposal_repository, "publish_proposal", mock.AsyncMock(return_value=(self.skill, reviewed))) as publish,
            mock.patch("ragtime.skills.routes._refresh", mock.AsyncMock()) as refresh,
        ):
            path = "/indexes/tools/t/skill-proposals/p/publish"
            order = mock.MagicMock()
            order.attach_mock(publish, "publish")
            order.attach_mock(refresh, "refresh")
            response = await self.client.post(path, json={"description": "edited"})
            self.assertEqual(response.status_code, 200)
            call = publish.await_args
            assert call is not None
            target_id, skill = call.args[3](self.proposal, [self.skill])
            self.assertEqual((target_id, skill.mode, skill.enabled, skill.sort_order, skill.description), ("s", "always", True, 7, "edited"))
            refresh.assert_awaited_once_with("tool")
            self.assertEqual([call[0] for call in order.mock_calls], ["publish", "refresh"])
            self.proposal.targetSkillId = None
            listing.return_value = []
            await self.client.post(path, json={})
            call = publish.await_args
            assert call is not None
            target_id, skill = call.args[3](self.proposal, [])
            self.assertIsNone(target_id)
            self.assertEqual((skill.mode, skill.enabled, skill.sort_order), ("on_demand", True, 0))
            self.proposal.kind = "new"
            await self.client.post(path, json={})
            call = publish.await_args
            assert call is not None
            self.assertIsNone(call.args[3](self.proposal, [])[0])
            publish.side_effect = proposal_repository.ProposalRepositoryError("not_found")
            self.assertEqual((await self.client.post(path, json={})).status_code, 404)
            publish.side_effect = proposal_repository.ProposalRepositoryError("already_reviewed")
            self.assertEqual((await self.client.post(path, json={})).status_code, 409)

    async def test_publish_validation_and_review_conflict(self):
        with (
            mock.patch.object(proposal_repository, "get_proposal", mock.AsyncMock(return_value=self.proposal)),
            mock.patch("ragtime.skills.routes.repository.owner_exists", mock.AsyncMock(return_value=True)),
            mock.patch("ragtime.skills.routes.repository.list_instruction_skills", mock.AsyncMock(return_value=[self.skill])),
            mock.patch.object(
                proposal_repository, "publish_proposal", mock.AsyncMock(side_effect=proposal_repository.ProposalRepositoryError("already_reviewed"))
            ),
            mock.patch("ragtime.skills.routes._refresh", mock.AsyncMock()) as refresh,
        ):
            path = "/indexes/tools/t/skill-proposals/p/publish"
            self.assertEqual((await self.client.post(path, json={})).status_code, 409)
            publish = proposal_repository.publish_proposal
            publish.side_effect = proposal_repository.ProposalRepositoryError("target_missing")
            response = await self.client.post(path, json={})
            self.assertEqual(response.status_code, 409)
            self.assertEqual(response.json()["detail"], "The skill this proposal revises no longer exists. Reload and try again.")
            publish.side_effect = proposal_repository.ProposalRepositoryError("unexpected")
            with self.assertRaises(proposal_repository.ProposalRepositoryError):
                await self.client.post(path, json={})
            publish.side_effect = UniqueViolationError({})
            self.assertEqual((await self.client.post(path, json={})).json()["detail"], "Instruction skill name already exists")

            async def validate_build(tool_id, proposal_id, reviewer, build):
                return build(self.proposal, [self.skill])

            publish.side_effect = validate_build
            self.assertEqual((await self.client.post(path, json={"name": None})).status_code, 422)
            self.assertEqual((await self.client.post(path, json={"content": "x" * 32001})).status_code, 422)
            self.proposal.targetSkillId = None
            self.assertEqual((await self.client.post(path, json={})).status_code, 409)
            refresh.assert_not_awaited()

    async def test_reject_and_delete(self):
        rejected = SimpleNamespace(**{**vars(self.proposal), "status": "rejected"})
        with (
            mock.patch.object(proposal_repository, "get_proposal", mock.AsyncMock(return_value=self.proposal)),
            mock.patch.object(proposal_repository, "reject_proposal", mock.AsyncMock(return_value=rejected)) as reject,
            mock.patch.object(proposal_repository, "delete_proposal", mock.AsyncMock(return_value=1)) as delete,
            mock.patch("ragtime.skills.routes.repository.list_instruction_skills", mock.AsyncMock(return_value=[self.skill])),
            mock.patch("ragtime.skills.routes._refresh", mock.AsyncMock()) as refresh,
        ):
            path = "/indexes/tools/t/skill-proposals/p"
            self.assertEqual((await self.client.post(path + "/reject")).json()["status"], "rejected")
            reject.side_effect = proposal_repository.ProposalRepositoryError("already_reviewed")
            self.assertEqual((await self.client.post(path + "/reject")).status_code, 409)
            self.assertEqual((await self.client.delete(path)).json(), {"message": "Proposal deleted"})
            delete.return_value = 0
            self.assertEqual((await self.client.delete(path)).status_code, 404)
            refresh.assert_not_awaited()


@unittest.skipUnless(os.environ.get("INSTRUCTION_SKILLS_TEST_DATABASE_URL"), "Dedicated instruction skills test database not configured")
class ProposalDatabaseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.db = Prisma(datasource={"url": os.environ["INSTRUCTION_SKILLS_TEST_DATABASE_URL"]})
        await self.db.connect()
        self.user = await self.db.user.create(data={"username": f"proposal-{uuid.uuid4()}"})
        self.tool = await self.db.toolconfig.create(data={"name": f"proposal-{uuid.uuid4()}", "toolType": ToolType.postgres, "connectionConfig": Json({})})
        self.extra_tools = []
        self.patches = [
            mock.patch("ragtime.skills.proposal_repository.get_db", mock.AsyncMock(return_value=self.db)),
            mock.patch("ragtime.skills.repository.get_db", mock.AsyncMock(return_value=self.db)),
            mock.patch("ragtime.skills.routes._refresh", mock.AsyncMock()),
        ]
        for patch in self.patches:
            patch.start()
        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[require_admin] = lambda: self.user
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    async def asyncTearDown(self):
        await self.client.aclose()
        for tool_id in self.extra_tools:
            await self.db.toolconfig.delete(where={"id": tool_id})
        await self.db.toolconfig.delete(where={"id": self.tool.id})
        await self.db.user.delete(where={"id": self.user.id})
        for patch in self.patches:
            patch.stop()
        await self.db.disconnect()

    async def _proposal(self, name, target=None):
        return await self.db.instructionskillproposal.create(
            data={
                "toolConfigId": self.tool.id,
                "kind": "revision" if target else "new",
                "targetSkillId": target,
                "name": name,
                "description": "description",
                "content": "instructions",
                "reason": "reason",
                "contentHash": str(uuid.uuid4()),
                "source": "chat",
                "proposedById": self.user.id,
                "proposedByName": self.user.username,
            }
        )

    async def _assert_lock_blocks(self, namespace, key, operation):
        other = Prisma(datasource={"url": os.environ["INSTRUCTION_SKILLS_TEST_DATABASE_URL"]})
        await other.connect()
        entered = asyncio.Event()
        base = self.db

        class Proxy:
            def __init__(self, wrapped):
                self.wrapped = wrapped

            def __getattr__(self, name):
                return getattr(self.wrapped, name)

        @asynccontextmanager
        async def transaction(**kwargs):
            async with base.tx(**kwargs) as tx:

                async def execute_raw(sql, lock_namespace, lock_key):
                    if (lock_namespace, lock_key) == (namespace, key):
                        entered.set()
                    return await tx.execute_raw(sql, lock_namespace, lock_key)

                wrapped = cast(Any, Proxy(tx))
                wrapped.execute_raw = execute_raw
                yield wrapped

        proxy = cast(Any, Proxy(base))
        proxy.tx = transaction
        task = None
        try:
            async with other.tx(timeout=timedelta(seconds=30)) as lock:
                await lock.execute_raw("SELECT pg_advisory_xact_lock($1::int, hashtext($2))", namespace, key)
                with mock.patch.object(proposal_repository, "get_db", mock.AsyncMock(return_value=proxy)):
                    task = asyncio.create_task(operation())
                    await asyncio.wait_for(entered.wait(), timeout=10)
                    done, _ = await asyncio.wait({task}, timeout=0.2)
                    self.assertFalse(done, "operation did not wait for the advisory lock")
            return await asyncio.wait_for(task, timeout=20)
        finally:
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            await other.disconnect()

    async def test_publish_concurrency_respects_skill_limit(self):
        await self.db.instructionskill.create_many(
            data=[{"toolConfigId": self.tool.id, "name": f"skill-{index}", "description": "d", "content": "c"} for index in range(49)]
        )
        first, second = await self._proposal("first"), await self._proposal("second")
        self.assertEqual(await self.db.instructionskill.count(where={"toolConfigId": self.tool.id}), 49)
        responses = await asyncio.gather(
            *[self.client.post(f"/indexes/tools/{self.tool.id}/skill-proposals/{proposal.id}/publish", json={}) for proposal in (first, second)]
        )
        self.assertEqual(sorted(response.status_code for response in responses), [200, 422])
        self.assertEqual(await self.db.instructionskill.count(where={"toolConfigId": self.tool.id}), 50)

    async def test_revision_delete_and_reject_delete_races(self):
        skill = await self.db.instructionskill.create(data={"toolConfigId": self.tool.id, "name": "existing", "description": "d", "content": "c"})
        proposal = await self._proposal("existing", skill.id)
        path = f"/indexes/tools/{self.tool.id}/skill-proposals/{proposal.id}/publish"
        result, _ = await asyncio.gather(self.client.post(path, json={}), self.db.instructionskill.delete(where={"id": skill.id}))
        self.assertIn(result.status_code, (200, 409))
        reviewed = await self.db.instructionskillproposal.find_unique(where={"id": proposal.id})
        if reviewed.status == "published":
            self.assertTrue(reviewed.publishedSkillId is None or await self.db.instructionskill.find_unique(where={"id": reviewed.publishedSkillId}))
        proposal = await self._proposal("reject-race")
        base = f"/indexes/tools/{self.tool.id}/skill-proposals/{proposal.id}"
        reject, delete = await asyncio.gather(self.client.post(base + "/reject"), self.client.delete(base))
        self.assertIn(reject.status_code, (200, 404, 409))
        self.assertIn(delete.status_code, (200, 404))

    async def test_concurrent_submission_daily_limit_and_isolation(self):
        tool = {"id": self.tool.id, "name": self.tool.name, "skills": []}
        catalog = proposals.ProposalCatalog({self.tool.name.casefold(): tool}, {})
        proposer = proposals.SkillProposer(self.user.id, "chat")
        results = await asyncio.gather(
            *[
                proposals.propose_skill(
                    catalog, proposer, {"tool": self.tool.name, "name": f"skill-{index}", "description": "d", "content": f"body-{index}", "reason": "r"}
                )
                for index in range(15)
            ],
            return_exceptions=True,
        )
        self.assertEqual(sum(isinstance(item, dict) for item in results), 10, results)
        self.assertEqual({item.code for item in results if isinstance(item, proposals.SkillProposalError)}, {"daily_limit_reached"})
        self.assertEqual(await self.db.instructionskill.count(where={"toolConfigId": self.tool.id}), 0)
        self.assertEqual(await self.db.instructionskillproposal.count(where={"toolConfigId": self.tool.id}), 10)

    async def test_revision_timestamp_roundtrip_and_forced_interleaves(self):
        other = Prisma(datasource={"url": os.environ["INSTRUCTION_SKILLS_TEST_DATABASE_URL"]})
        await other.connect()
        try:
            for action in ("unchanged", "update", "same-timestamp", "delete"):
                skill = await self.db.instructionskill.create(
                    data={"toolConfigId": self.tool.id, "name": f"revision-{action}", "description": "d", "content": "original"}
                )
                proposal = await self._proposal(skill.name, skill.id)
                base = self.db

                @asynccontextmanager
                async def transaction(**kwargs):
                    async with base.tx(**kwargs) as tx:

                        async def find_many(**options):
                            rows = await tx.instructionskill.find_many(**options)
                            if action == "update":
                                await other.instructionskill.update(
                                    where={"id": skill.id}, data={"content": "competing", "enabled": False, "updatedAt": skill.updatedAt + timedelta(seconds=2)}
                                )
                            elif action == "same-timestamp":
                                await other.execute_raw(
                                    "UPDATE instruction_skills SET content = $1, updated_at = $2::timestamptz AT TIME ZONE 'UTC' WHERE id = $3",
                                    "competing",
                                    skill.updatedAt,
                                    skill.id,
                                )
                            elif action == "delete":
                                await other.instructionskill.delete(where={"id": skill.id})
                            return rows

                        wrapped_skills = SimpleNamespace(
                            find_many=find_many,
                            update_many=tx.instructionskill.update_many,
                            find_first=tx.instructionskill.find_first,
                            create=tx.instructionskill.create,
                        )
                        yield SimpleNamespace(execute_raw=tx.execute_raw, instructionskillproposal=tx.instructionskillproposal, instructionskill=wrapped_skills)

                proxy = SimpleNamespace(tx=transaction)
                with mock.patch.object(proposal_repository, "get_db", mock.AsyncMock(return_value=proxy)):
                    response = await self.client.post(f"/indexes/tools/{self.tool.id}/skill-proposals/{proposal.id}/publish", json={})
                stored = await self.db.instructionskillproposal.find_unique(where={"id": proposal.id})
                live = await self.db.instructionskill.find_unique(where={"id": skill.id})
                if action == "unchanged":
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(stored.status, "published")
                    self.assertEqual(live.content, "instructions")
                else:
                    self.assertEqual(response.status_code, 409, response.text)
                    self.assertEqual(response.json()["detail"], "The skill changed while publishing. Reload and try again.")
                    self.assertEqual(stored.status, "pending")
                    if action == "update":
                        self.assertEqual((live.content, live.enabled), ("competing", False))
                    elif action == "same-timestamp":
                        self.assertEqual((live.content, live.updatedAt), ("competing", skill.updatedAt))
                    else:
                        self.assertIsNone(live)
        finally:
            await other.disconnect()

    async def test_always_revision_budget_is_serialized(self):
        skills = [
            await self.db.instructionskill.create(
                data={"toolConfigId": self.tool.id, "name": f"always-{index}", "description": "d", "content": "old", "mode": "always"}
            )
            for index in range(2)
        ]
        proposals_to_publish = [await self._proposal(skill.name, skill.id) for skill in skills]
        for proposal in proposals_to_publish:
            await self.db.instructionskillproposal.update(where={"id": proposal.id}, data={"content": "x" * 20000})
        first = await self._assert_lock_blocks(
            proposal_repository.TOOL_LOCK_NAMESPACE,
            self.tool.id,
            lambda: self.client.post(f"/indexes/tools/{self.tool.id}/skill-proposals/{proposals_to_publish[0].id}/publish", json={}),
        )
        second = await self.client.post(f"/indexes/tools/{self.tool.id}/skill-proposals/{proposals_to_publish[1].id}/publish", json={})
        self.assertEqual((first.status_code, second.status_code), (200, 422))

    async def test_daily_limit_across_tools(self):
        tools = [self.tool]
        for _ in range(2):
            tool = await self.db.toolconfig.create(data={"name": f"proposal-{uuid.uuid4()}", "toolType": ToolType.postgres, "connectionConfig": Json({})})
            tools.append(tool)
            self.extra_tools.append(tool.id)
        configs = [{"id": tool.id, "name": tool.name, "skills": []} for tool in tools]
        catalog = proposals.ProposalCatalog({config["name"].casefold(): config for config in configs}, {})
        proposer = proposals.SkillProposer(self.user.id, "chat")
        first = await self._assert_lock_blocks(
            proposal_repository.USER_LOCK_NAMESPACE,
            self.user.id,
            lambda: proposals.propose_skill(
                catalog, proposer, {"tool": configs[0]["name"], "name": "first", "description": "d", "content": "first", "reason": "r"}
            ),
        )
        self.assertEqual(first["status"], "pending_review")
        results = await asyncio.gather(
            *[
                proposals.propose_skill(
                    catalog, proposer, {"tool": configs[index % 3]["name"], "name": f"skill-{index}", "description": "d", "content": f"c{index}", "reason": "r"}
                )
                for index in range(14)
            ],
            return_exceptions=True,
        )
        self.assertEqual(sum(isinstance(result, dict) for result in results), 9, results)
        self.assertEqual({result.code for result in results if isinstance(result, proposals.SkillProposalError)}, {"daily_limit_reached"})
        self.assertEqual(await self.db.instructionskillproposal.count(where={"proposedById": self.user.id}), 10)
