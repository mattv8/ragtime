"""Visibility rules for linked SolidWorks and PDM tools."""

from collections.abc import Iterable

MAX_LINKED_PDM_TOOLS = 10


def normalize_vault_folder(value: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 260:
        raise ValueError("A vault path must contain 1-260 characters.")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError("A vault path cannot contain control characters.")
    if any(ord(char) > 126 for char in value):
        raise ValueError("Use plain ASCII characters in approved folder paths.")
    path = value.replace("/", "\\")
    if not path.startswith("\\") or path.startswith("\\\\") or any(char in path for char in ':*?"<>|'):
        raise ValueError("A vault path must be vault-relative.")
    if path == "\\":
        return path
    segments = path[1:].split("\\")
    if any(not part or part in (".", "..") or part != part.strip(" ") or part.endswith(".") for part in segments):
        raise ValueError("A vault path contains an invalid segment.")
    return "\\" + "\\".join(segments)


def validate_approved_folders(values: list[str]) -> list[str]:
    if not isinstance(values, list) or len(values) > 25:
        raise ValueError("Provide at most 25 approved folders.")
    folders = [normalize_vault_folder(value) for value in values]
    folded = [folder.casefold() for folder in folders]
    if "\\" in folded or len(set(folded)) != len(folded):
        raise ValueError("Approved folders cannot include the root or duplicates.")
    if any(other.startswith(folder + "\\") for folder in folded for other in folded if folder != other):
        raise ValueError("Approved folders cannot overlap.")
    return folders


def links_of(config: dict, *, legacy_allow_write: bool | None = None) -> list[dict]:
    conn = config.get("connection_config", config) or {}
    if "pdm_links" in conn:
        links = conn["pdm_links"]
        if not isinstance(links, list):
            return []
        return [
            {
                "pdm_tool_id": entry["pdm_tool_id"],
                "allow_write": bool(entry.get("allow_write", False)),
                "approved_folders": list(entry.get("approved_folders") or []),
            }
            for entry in links
            if isinstance(entry, dict) and isinstance(entry.get("pdm_tool_id"), str) and entry["pdm_tool_id"]
        ]
    tool_id = conn.get("pdm_tool_id")
    if isinstance(tool_id, str) and tool_id:
        return [
            {
                "pdm_tool_id": tool_id,
                "allow_write": bool(config.get("allow_write", False)) if legacy_allow_write is None else legacy_allow_write,
                "approved_folders": list(conn.get("pdm_approved_folders") or []),
            }
        ]
    return []


def effective_link_write(config: dict, link: dict) -> bool:
    return bool(config.get("allow_write", False)) and bool(link.get("allow_write", False)) and bool(link.get("approved_folders"))


def any_effective_write(config: dict) -> bool:
    return bool(config.get("allow_write", False)) and any(effective_link_write(config, link) for link in links_of(config))


def hidden_pdm_config_ids(configs: Iterable[dict]) -> set[str]:
    configs = list(configs)
    pdm_ids = {str(config["id"]) for config in configs if config.get("tool_type") == "solidworks_pdm" and config.get("id")}
    linked_ids = {
        link["pdm_tool_id"] for config in configs if config.get("tool_type") == "solidworks" and config.get("enabled", True) for link in links_of(config)
    }
    return pdm_ids & linked_ids
