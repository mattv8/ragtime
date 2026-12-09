"""Rules for agent-submitted instruction skill proposals."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from ragtime.skills import proposal_repository
from ragtime.skills.contract import (
    BUILTIN_SKILL_ID_PREFIX,
    MAX_PENDING_PROPOSALS_PER_TOOL,
    MAX_PROPOSALS_PER_USER_PER_DAY,
    SKILL_NAME_MAX_LENGTH,
    SKILL_NAME_PATTERN,
    ProposalSource,
    SkillRecord,
)
from ragtime.skills.models import ProposeSkillInput


@dataclass(frozen=True)
class SkillProposer:
    user_id: str
    source: ProposalSource
    source_route: str | None = None


@dataclass(frozen=True)
class ProposalCatalog:
    tools: dict[str, dict[str, Any]]
    skills: dict[str, tuple[dict[str, Any], SkillRecord]]


class SkillProposalError(Exception):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


PROPOSE_SKILL_DESCRIPTION: str = (
    "Propose an instruction skill for a tool when you learned something reusable that its skills do not cover. "
    "An admin reviews it; it is not active until published. For a new skill give `tool` and `name`. "
    "To revise a listed skill give its `skill_uri`; `content` then replaces the whole text. Write complete Markdown instructions. "
    "Never include secrets, credentials or personal data."
)


def _without_titles(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_titles(item) for key, item in value.items() if key not in {"title", "minLength", "maxLength", "pattern"}}
    if isinstance(value, list):
        return [_without_titles(item) for item in value]
    return value


PROPOSE_SKILL_INPUT_SCHEMA: dict = _without_titles(ProposeSkillInput.model_json_schema())
PROPOSE_SKILL_INPUT_SCHEMA.pop("additionalProperties", None)
for _field in ("tool", "name", "skill_uri"):
    _property = PROPOSE_SKILL_INPUT_SCHEMA["properties"][_field]
    _string_schema = next(option for option in _property.pop("anyOf") if option.get("type") == "string")
    _property.pop("default", None)
    _property.update(_string_schema)
for _field, _limit in (("tool", 200), ("name", 64), ("skill_uri", 300), ("description", 1024), ("content", 48_000), ("reason", 1_000)):
    PROPOSE_SKILL_INPUT_SCHEMA["properties"][_field]["description"] += f" At most {_limit:,} characters."

_ERRORS = {
    "skill_not_available": "That skill is not available to revise. Use a uri from the tool's skill list.",
    "tool_not_available": "That tool is not available.",
    "name_taken": "A skill with that name already exists on this tool. To change it, propose a revision with its uri.",
    "not_allowed": "A known user is required to propose a skill.",
    "duplicate_proposal": "This text was already proposed for this tool.",
    "too_many_pending": f"This tool already has {MAX_PENDING_PROPOSALS_PER_TOOL} proposals waiting for review.",
    "daily_limit_reached": f"You have reached the limit of {MAX_PROPOSALS_PER_USER_PER_DAY} proposals in 24 hours.",
}


def proposal_error_payload(error: SkillProposalError) -> dict[str, Any]:
    return {"error": {"code": error.code, "message": error.message}}


async def propose_skill(catalog: ProposalCatalog, proposer: SkillProposer, arguments: Mapping[str, Any]) -> dict[str, Any]:
    try:
        request = ProposeSkillInput.model_validate(arguments)
    except ValidationError as exc:
        fields = set(ProposeSkillInput.model_fields)
        details = []
        for item in exc.errors():
            field = str(item["loc"][0]) if item["loc"] and item["loc"][0] in fields else "arguments"
            reason = {
                "missing": "required",
                "string_type": "must be a string",
                "string_too_short": "too short",
                "string_too_long": "too long",
                "value_error": "invalid value",
                "extra_forbidden": "unexpected field",
            }.get(item["type"], "invalid value")
            details.append(f"{field}: {reason}")
        raise SkillProposalError("invalid_arguments", "; ".join(details)) from exc
    revision_shape = bool(request.skill_uri) and request.tool is None and request.name is None
    new_shape = bool(request.tool) and bool(request.name) and request.skill_uri is None
    if not (revision_shape or new_shape):
        raise SkillProposalError("invalid_arguments", "Provide either skill_uri or both tool and name.")
    target = None
    if request.skill_uri:
        entry = catalog.skills.get(request.skill_uri)
        if entry is None:
            raise SkillProposalError("skill_not_available", _ERRORS["skill_not_available"])
        tool, target = entry
        if target["id"].startswith(BUILTIN_SKILL_ID_PREFIX):
            raise SkillProposalError("builtin_skill", "Built-in skills cannot be revised.")
        name = target["name"]
        kind = "revision"
    else:
        selected_tool = catalog.tools.get(request.tool.casefold()) if request.tool else None
        if selected_tool is None:
            raise SkillProposalError("tool_not_available", _ERRORS["tool_not_available"])
        tool = selected_tool
        name = request.name or ""
        if len(name) > SKILL_NAME_MAX_LENGTH or not SKILL_NAME_PATTERN.fullmatch(name):
            raise SkillProposalError("invalid_arguments", "name: invalid skill name")
        matching = [skill for skill in tool.get("skills", []) if skill["name"] == name]
        if any(skill["id"].startswith(BUILTIN_SKILL_ID_PREFIX) for skill in matching):
            raise SkillProposalError("builtin_skill", "A built-in skill uses that name. Choose another name.")
        if matching or await proposal_repository.name_exists(tool["id"], name):
            raise SkillProposalError("name_taken", _ERRORS["name_taken"])
        kind = "new"
    user = await proposal_repository.get_user(proposer.user_id)
    if user is None:
        raise SkillProposalError("not_allowed", _ERRORS["not_allowed"])
    data = {
        "toolConfigId": tool["id"],
        "kind": kind,
        "targetSkillId": target["id"] if target else None,
        "name": name,
        "description": request.description,
        "content": request.content,
        "reason": request.reason,
        "contentHash": proposal_repository.content_hash(kind, name, request.description, request.content),
        "source": proposer.source,
        "sourceRoute": proposer.source_route if proposer.source == "mcp" else None,
        "proposedById": proposer.user_id,
        "proposedByName": user.displayName or user.username,
    }
    try:
        record = await proposal_repository.insert_with_limits(data)
    except proposal_repository.ProposalRepositoryError as exc:
        raise SkillProposalError(exc.code, _ERRORS[exc.code]) from exc
    return {
        "status": "pending_review",
        "proposal_id": record.id,
        "tool": tool["name"],
        "name": name,
        "kind": kind,
        "message": "Stored for an admin to review. The skill is not active until an admin publishes it.",
    }
