"""Shared SolidWorks tool metadata and LangChain factory."""

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ragtime.solidworks.linking import effective_link_write, links_of
from ragtime.solidworks.service import solidworks_service

_DESCRIPTION_MAX_LENGTH = 1499
_TIMEOUT_MAX_SECONDS = 3600
_TIMEOUT_DESCRIPTION = "Timeout in seconds; omit to use the configured maximum. Values above the maximum are clamped to it."

SOLIDWORKS_TOOL_INPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "operation": {"type": "string", "description": "Operation to execute; see the skills below and describe."},
        "arguments": {"type": "object", "description": "Arguments for the selected operation."},
        "timeout": {"type": "integer", "minimum": 1, "maximum": _TIMEOUT_MAX_SECONDS, "description": _TIMEOUT_DESCRIPTION},
    },
    "required": ["operation"],
}


def build_solidworks_tool_name(safe_name: str) -> str:
    return f"solidworks_{safe_name}"


def build_solidworks_tool_description(config: dict) -> str:
    prefix = (
        "Read SolidWorks model data (features, sketches, dimensions, mates, components, "
        f"properties, mass properties) from '{str(config.get('name', 'Unknown'))[:100]}' as JSON."
    )
    connection = config.get("connection_config") or {}
    version = connection.get("solidworks_version")
    configured_links = links_of(config)
    resolved_links = config.get("pdm_links") or ([config["pdm_link"]] if config.get("pdm_link") else [])
    resolved_by_id = {str(link.get("id")): link for link in resolved_links if link.get("id")}
    pdm_description = ""
    if len(configured_links) == 1:
        link = configured_links[0]
        resolved = resolved_by_id.get(link["pdm_tool_id"]) or (resolved_links[0] if resolved_links else {})
        name = (resolved.get("vault") or config.get("pdm_link_name") or resolved.get("name") or "Unknown")[:100]
        access = f"Vault changes: on in {len(link['approved_folders'])} approved folder(s)." if effective_link_write(config, link) else "Vault changes: off."
        pdm_description = f" Linked to PDM vault '{name}': find files with pdm.lookup and pdm.search, check state, get latest, check out and check in."
    elif configured_links:
        summaries = []
        for link in configured_links[:3]:
            resolved = resolved_by_id.get(link["pdm_tool_id"], {})
            name = str(resolved.get("vault") or resolved.get("name") or "Unknown")[:40]
            permission = f"changes in {len(link['approved_folders'])} folders" if effective_link_write(config, link) else "read-only"
            summaries.append(f"{name} ({permission})")
        more = f", and {len(configured_links) - 3} more" if len(configured_links) > 3 else ""
        access = f"Linked PDM vaults: {', '.join(summaries)}{more}."
        pdm_description = " Find files with pdm.lookup and pdm.search; pass vault in pdm.* calls."
    else:
        access = "No PDM vault linked."
    suffix = (
        f" Scripts: {'on' if connection.get('allow_scripts') else 'off'}. {access}{pdm_description}"
        f" Pinned to SolidWorks {str(version)[:100] if version is not None else 'any installed version'}. "
        "Load the skills listed below before acting; call describe for argument schemas."
    )
    parts = []
    available = max(0, _DESCRIPTION_MAX_LENGTH - len(prefix) - len(suffix))
    descriptions = [("", config.get("description")), *(("Vault index: ", link.get("description")) for link in resolved_links)]
    for label, text in descriptions:
        text = (text or "").strip().rstrip(".")
        if text and available > len(label) + 2:
            part = f" {label}{text[: available - len(label) - 2]}."
            parts.append(part)
            available -= len(part)
    return (prefix + "".join(parts) + suffix)[:_DESCRIPTION_MAX_LENGTH]


def create_solidworks_tool(config: dict, safe_name: str) -> StructuredTool:
    class SolidworksInput(BaseModel):
        operation: str = Field(description=SOLIDWORKS_TOOL_INPUT_SCHEMA["properties"]["operation"]["description"])
        arguments: dict | None = Field(default=None, description=SOLIDWORKS_TOOL_INPUT_SCHEMA["properties"]["arguments"]["description"])
        timeout: int | None = Field(
            default=None,
            ge=1,
            le=_TIMEOUT_MAX_SECONDS,
            description=SOLIDWORKS_TOOL_INPUT_SCHEMA["properties"]["timeout"]["description"],
        )

    async def execute_solidworks(operation: str, arguments: dict | None = None, timeout: int | None = None) -> str:
        return await solidworks_service.execute(config, operation, arguments, timeout)

    return StructuredTool.from_function(
        coroutine=execute_solidworks,
        name=build_solidworks_tool_name(safe_name),
        description=build_solidworks_tool_description(config),
        args_schema=SolidworksInput,
    )
