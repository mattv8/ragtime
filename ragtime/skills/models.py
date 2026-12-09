"""Validation and API models for admin-authored instruction skills."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ragtime.skills.contract import (
    SKILL_CONTENT_MAX_LENGTH,
    SKILL_DESCRIPTION_MAX_LENGTH,
    SKILL_NAME_MAX_LENGTH,
    SKILL_NAME_PATTERN,
    SKILL_PROPOSAL_REASON_MAX_LENGTH,
    ProposalKind,
    ProposalSource,
    ProposalStatus,
    SkillMode,
    SkillOwnerKind,
)


class CreateInstructionSkill(BaseModel):
    name: str = Field(min_length=1, max_length=SKILL_NAME_MAX_LENGTH)
    description: str = Field(min_length=1, max_length=SKILL_DESCRIPTION_MAX_LENGTH)
    content: str = Field(max_length=SKILL_CONTENT_MAX_LENGTH)
    mode: SkillMode = "on_demand"
    enabled: bool = True
    sort_order: int = 0

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not SKILL_NAME_PATTERN.fullmatch(value):
            raise ValueError("Name must contain lowercase letters and numbers separated by single hyphens")
        return value

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Description must not be blank")
        return value


class UpdateInstructionSkill(BaseModel):
    name: str | None = None
    description: str | None = None
    content: str | None = None
    mode: SkillMode | None = None
    enabled: bool | None = None
    sort_order: int | None = None


class InstructionSkill(CreateInstructionSkill):
    id: str
    owner_kind: SkillOwnerKind
    owner_id: str
    uri: str
    created_at: datetime
    updated_at: datetime


class ReorderInstructionSkills(BaseModel):
    skill_ids: list[str]


class CopyInstructionSkills(BaseModel):
    source_tool_id: str


class InstructionSkillProposal(BaseModel):
    id: str
    tool_id: str
    kind: ProposalKind
    status: ProposalStatus
    name: str
    description: str
    content: str
    reason: str
    source: ProposalSource
    source_route: str | None
    proposed_by_id: str | None
    proposed_by_name: str
    target_skill_id: str | None
    target_changed: bool
    reviewed_by_name: str | None
    reviewed_at: datetime | None
    published_skill_id: str | None
    created_at: datetime


class PublishSkillProposal(BaseModel):
    name: str | None = None
    description: str | None = None
    content: str | None = None
    mode: SkillMode | None = None
    enabled: bool | None = None

    @field_validator("name", "description", "content")
    @classmethod
    def reject_nul(cls, value: str | None) -> str | None:
        if value is not None and "\x00" in value:
            raise ValueError("Must not contain NUL")
        return value


class PublishedSkillProposal(BaseModel):
    skill: InstructionSkill
    proposal: InstructionSkillProposal


class ProposeSkillInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: str | None = Field(default=None, max_length=200, description="Name of the tool the new skill is for, as listed. Use with name; omit when revising.")
    name: str | None = Field(
        default=None, max_length=SKILL_NAME_MAX_LENGTH, description="Name for the new skill: lowercase letters, digits and single hyphens."
    )
    skill_uri: str | None = Field(default=None, max_length=300, description="skill:// URI of the listed skill to revise. Omit tool and name.")
    description: str = Field(
        min_length=1, max_length=SKILL_DESCRIPTION_MAX_LENGTH, description="One or two sentences on what the skill covers and when to load it."
    )
    content: str = Field(
        min_length=1, max_length=SKILL_CONTENT_MAX_LENGTH, description="The complete Markdown instructions. For a revision this replaces the whole text."
    )
    reason: str = Field(
        min_length=1, max_length=SKILL_PROPOSAL_REASON_MAX_LENGTH, description="Why this is worth keeping: what you learned and how it helps next time."
    )

    @field_validator("tool", "name", "skill_uri", "description", "content", "reason")
    @classmethod
    def reject_nul(cls, value: str | None) -> str | None:
        if value is not None and "\x00" in value:
            raise ValueError("Must not contain NUL")
        return value

    @field_validator("description", "content", "reason")
    @classmethod
    def validate_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Must not be blank")
        return value
