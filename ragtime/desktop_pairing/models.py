"""Wire models shared by desktop pairing endpoints."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr

UnavailableCode = Literal["heartbeat_missing", "heartbeat_failed", "tool_disabled"]
HostedItemKind = Literal["tool_config", "document_index"]
CompanionKind = Literal["companion_schema", "companion_api"]
CallTargetKind = Literal["tool_config", "document_index", "companion_schema", "companion_api"]


class HostedSkillMeta(BaseModel):
    skill_id: str
    name: str
    description: str


class HostedCompanionDef(BaseModel):
    companion_kind: CompanionKind
    slug_suffix: Literal["schema", "api"]
    description: str
    input_schema: dict[str, Any]


class HostedCatalogItem(BaseModel):
    kind: HostedItemKind
    item_id: str
    slug: str
    name: str
    tool_type: str
    description: str
    read_description: str
    write_description: str
    group_id: str | None = None
    group_name: str | None = None
    effective_allow_write: bool
    available: bool
    unavailable_code: UnavailableCode | None = None
    read_input_schema: dict[str, Any]
    write_input_schema: dict[str, Any]
    skill_count: int
    skills: list[HostedSkillMeta] = Field(default_factory=list)
    companions: list[HostedCompanionDef] = Field(default_factory=list)


class HostedGroupItem(BaseModel):
    id: str
    name: str
    description: str = ""
    sort_order: int = 0


class PairedServerCatalogResponse(BaseModel):
    server_origin: str
    user_id: str
    username: str
    display_name: str | None
    checked_at: str
    catalog_hash: str
    groups: list[HostedGroupItem]
    items: list[HostedCatalogItem]


class DocumentIndexSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: StrictStr = Field(min_length=1, max_length=4000)
    k: StrictInt = Field(default=5, ge=1, le=50)


class HostedToolCallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str
    kind: CallTargetKind
    item_id: str
    arguments: dict[str, Any]
    allow_write: bool = False


class HostedToolCallResponse(BaseModel):
    call_id: str
    content: str


class HostedSkillReadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_id: str
    skill_id: str


class HostedSkillReadResponse(BaseModel):
    tool_id: str
    skill_id: str
    name: str
    content: str
