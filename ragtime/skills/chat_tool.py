"""Request-scoped loader for tool-owned instruction skills."""

import json
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ragtime.skills.contract import (
    PROPOSE_SKILL_TOOL_NAME,
    READ_SKILL_TOOL_NAME,
    SKILL_MODE_ON_DEMAND,
    SKILL_OWNER_TOOL,
    SkillRecord,
    build_skill_uri,
    render_skill_markdown,
)
from ragtime.skills.models import ProposeSkillInput
from ragtime.skills.proposals import PROPOSE_SKILL_DESCRIPTION, ProposalCatalog, SkillProposalError, SkillProposer, proposal_error_payload, propose_skill


class _ReadInstructionSkillInput(BaseModel):
    uri: str = Field(description="The skill:// URI listed under SYSTEM TOOLS.")


def build_read_skill_tool(tool_configs: list[dict[str, Any]]) -> StructuredTool | None:
    """Build a loader restricted to instruction skills of visible tools."""
    instruction_skills: dict[str, SkillRecord] = {}
    has_on_demand = False
    for config in tool_configs:
        for instruction_skill in config.get("skills") or []:
            uri = build_skill_uri(SKILL_OWNER_TOOL, str(config.get("id") or ""), instruction_skill["name"])
            instruction_skills[uri] = instruction_skill
            has_on_demand |= instruction_skill["mode"] == SKILL_MODE_ON_DEMAND
    if not has_on_demand:
        return None

    async def read_instruction_skill(uri: str) -> str:
        instruction_skill = instruction_skills.get(uri)
        if instruction_skill is None:
            return json.dumps({"error": "Unknown instruction skill URI", "valid_uris": list(instruction_skills)}, ensure_ascii=False)
        return render_skill_markdown(instruction_skill)

    return StructuredTool.from_function(
        coroutine=read_instruction_skill,
        name=READ_SKILL_TOOL_NAME,
        description=(
            "Load admin-provided instruction skills listed under SYSTEM TOOLS by URI. "
            "This is unrelated to search_tool_skills and load_tool_skills, which load optional tools."
        ),
        args_schema=_ReadInstructionSkillInput,
        metadata={"instruction_skill_loader": True},
    )


def build_propose_skill_tool(catalog: ProposalCatalog, proposer: SkillProposer) -> StructuredTool | None:
    if not catalog.tools:
        return None
    names = list(dict.fromkeys(str(config["name"]) for config in catalog.tools.values()))
    display_names = ", ".join(names[:20])
    if len(names) > 20:
        display_names += f", and {len(names) - 20} more"

    async def submit_proposal(**arguments: Any) -> str:
        try:
            result = await propose_skill(catalog, proposer, arguments)
        except SkillProposalError as error:
            result = proposal_error_payload(error)
        return json.dumps(result, ensure_ascii=False)

    return StructuredTool.from_function(
        coroutine=submit_proposal,
        name=PROPOSE_SKILL_TOOL_NAME,
        description=f"{PROPOSE_SKILL_DESCRIPTION}\nTools you can propose for: {display_names}.",
        args_schema=ProposeSkillInput,
        metadata={"instruction_skill_proposer": True},
        handle_validation_error=json.dumps(
            {"error": {"code": "invalid_arguments", "message": "Invalid propose_skill arguments. Check the required fields and length limits."}}
        ),
    )
