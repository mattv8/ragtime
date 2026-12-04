"""Canonical static User Space guidance for external instruction consumers."""

from __future__ import annotations

from ragtime.rag.prompts import (
    _COMMON_AGENT_INSTRUCTIONS_PROMPT,
    _USERSPACE_DATA_WIRING_BLOCK,
    _USERSPACE_MODE_PROMPT_TEMPLATE,
    _USERSPACE_OBJECT_STORAGE_SDK_GUIDANCE,
    _USERSPACE_RUNTIME_BRIDGE_BLOCK,
    BASE_SYSTEM_PROMPT_COMMON,
    USERSPACE_ENTRYPOINT_SETUP_PROMPT,
    USERSPACE_RESPONSE_BEHAVIOR_PROMPT,
    USERSPACE_ROLE_PROMPT,
    USERSPACE_SHARED_LIVE_DATA_GUARDRAILS,
    build_userspace_data_and_persistence_boundaries_fragment,
    build_userspace_turn_reminder,
)
from ragtime.userspace.instruction_facts import translate_internal_tool_references

GUIDANCE_TOPIC_METADATA: dict[str, dict[str, str]] = {
    "workspace": {
        "title": "Workspace workflow",
        "purpose": "Edit, validate, and snapshot workspace files safely.",
        "when_to_read": "Read first for workspace tasks and file changes.",
    },
    "runtime": {
        "title": "Workspace runtime",
        "purpose": "Build, start, debug, and preview workspace runtimes.",
        "when_to_read": "Read before runtime, preview, or application architecture work.",
    },
    "live-data": {
        "title": "Live data",
        "purpose": "Connect authorized live data tools to dashboards.",
        "when_to_read": "Read when using selected live data tools.",
    },
    "persistence": {
        "title": "Persistence",
        "purpose": "Apply SQLite persistence boundaries.",
        "when_to_read": "Read when workspace facts enable SQLite persistence.",
    },
    "identity": {
        "title": "Identity",
        "purpose": "Add identity-aware application behavior.",
        "when_to_read": "Read when adding authentication or identity-aware UI.",
    },
    "ui": {"title": "User Space UI", "purpose": "Build UI that follows User Space theme rules.", "when_to_read": "Read before changing workspace UI."},
    "storage": {"title": "Storage", "purpose": "Use authorized mounts and object storage.", "when_to_read": "Read before using mounts or object storage."},
}

_CONTENT_PROTECTION_REFUSAL_RELAY_GUIDANCE = """
## Content-protection refusals

If a platform tool returns a content-protection refusal, it includes a displayable `reason` and `next_step` alongside its code and request ID. Relay that reason and next step unchanged to the end user; do not automatically retry the blocked operation. A `recovery_action=produce_allowed_alternative` permits exactly one alternative for the logical turn, shared by parent agents and all subagents; the external harness owns that counter across requests. The alternative may use only permitted information: never reconstruct or paraphrase withheld material, change permissions, credentials, or audience to evade the refusal, or replay an operation marked `execution_status=completed_response_withheld`. On a second denial, stop and relay the refusal. Every request remains independently authenticated, authorized, and classified; no client counter grants access. Operational and inbound refusals do not grant a recovery attempt. This is guidance for harness behavior; unrelated third-party UIs may not obey it.
"""


def content_protection_refusal_relay_guidance() -> str:
    """Return the shared external-harness refusal relay contract."""
    return _CONTENT_PROTECTION_REFUSAL_RELAY_GUIDANCE


def _render_workspace_template() -> str:
    """Render canonical placeholders once with neutral fact references.

    ``str.format`` preserves the template's escaped JSON/braced path examples,
    unlike ad-hoc replacement which leaked doubled braces to external clients.
    """
    return _USERSPACE_MODE_PROMPT_TEMPLATE.format(
        workspace_continuity="Workspace continuity, selected tools, identity, environment keys, runtime state, mounts, and storage are supplied as separately authorized live facts.",
        sqlite_persistence_block="Persistence rules apply only when workspace facts declare the corresponding persistence mode.",
        data_wiring_block="Live-data rules apply only when caller-authorized workspace facts list selected live-data tools.",
    )


def _topic(text: str, start: str, end: str | None = None) -> str:
    """Take a named canonical template region without maintaining a copy."""
    begin = text.index(start)
    finish = text.index(end, begin) if end else len(text)
    return text[begin:finish]


def build_external_guidance_documents() -> dict[str, str]:
    """Canonical generic platform guidance by stable topic, without live facts.

    Callers append their separately authorized workspace facts.  In particular,
    this function never renders an entrypoint state, identity, selected tool, or
    storage configuration merely to make a document look complete.
    """

    template = _render_workspace_template()
    documents = {
        "workspace": USERSPACE_ROLE_PROMPT
        + _COMMON_AGENT_INSTRUCTIONS_PROMPT
        + BASE_SYSTEM_PROMPT_COMMON
        + USERSPACE_RESPONSE_BEHAVIOR_PROMPT
        + "\n## External harness responsibilities\n\nUse only authorized workspace operations and resources. Coordinate independent work with one integration owner. Read workspace facts and relevant files before mutation; validate changed source files and test in the actual workspace. Refresh context when facts change.\n"
        + content_protection_refusal_relay_guidance()
        + _topic(template, "## USER SPACE WORKSPACE CONTEXT", "#### Terminal tool")
        + _topic(template, "### File tool workflow", "### Theme + CSS rules")
        + "\n## Authorized SSH operations\n\nUse `ssh_execute` and `ssh_transfer` only through the `workspace_development` operation wrapper after reading their current contracts. SSH endpoints use only aliases advertised in authorized workspace resources; never infer connection addresses or credentials. `ssh_execute` requires both `exec` and `write` credential scopes. An exec-only credential can download a permitted SSH file to `inline` with `ssh_transfer`, but cannot write a remote or workspace destination. SSH transfer responses are capped at 24 KiB serialized UTF-8 JSON and file contents are never silently truncated: send larger UTF-8 text to `workspace:/relative/path`, and keep larger binary transfers SSH-to-SSH. SSH command output may be explicitly truncated to fit that budget. A workspace transfer destination is bound to the enclosing workspace and requires `expected_content_hash`; explicit `null` creates only, while a SHA-256 digest replaces only that version. Do not include `workspace_id` in transfer arguments.\n"
        + "\n## Per-turn completion checklist\n"
        + "\n".join(
            line
            for line in build_userspace_turn_reminder(include_sqlite_persistence=False).splitlines()
            if "batched" not in line.lower() and "snapshot" not in line.lower()
        )
        + "\nFinalization sequence: validate, fix errors, and validate again.\n"
        + """
## External workflow

For a small edit, read the file and use `file_patch` with its current `content_hash`. Use `edits` for ordered, unique replacements. For several files, `files_manifest` supplies base hashes and `files_apply` applies an inline changeset. A batch can apply partially: inspect each result and refresh the manifest when the server cannot confirm the final state.

For larger edits with access to a local shell, use the `ragtime-workspace/scripts/ragtime_mirror.py` helper from your skill pack:

1. Call `files_export`, download its one-use relative `path` from the same Ragtime origin, and send the returned transfer grant only in its header. Unpack the JSON into an empty local directory with `ragtime_mirror.py unpack`.
2. Edit and test locally, then use `ragtime_mirror.py diff --dir … --out …`. Approve new text files explicitly with `--add` when the export is complete.
3. Pass the payload's SHA-256 and byte count to `transfer_stage_create`. Upload the exact bytes with `Content-Type: application/json; charset=utf-8` and the returned grant header, then call `files_apply` with `staged_id`. Uploading alone does not change workspace files.
4. Reconcile the returned result with `ragtime_mirror.py reconcile`. After a partial or ambiguous outcome, get a fresh export and preserve local edits; do not resubmit blindly.

Keep one integration owner. Validate and test in the actual workspace; `exec_start` and `exec_get` can wait briefly and still return a job ID. Only snapshot if authorized. A normal snapshot can trigger a configured SCM push, so check the workspace's SCM settings first. Installed skills are optional. Check the effective skill revision against context, and when stale or unknown, read the authorized guidance documents instead.

## Transport, recovery, and coordination

Use HTTPS for remote clients. When the instance runs HTTPS, transfer and skill-pack routes refuse plaintext with `https_required`, and a grant sent in plaintext is revoked; re-export or re-stage over HTTPS. A credential or token sent over plaintext should be treated as exposed and rotated; proxies that terminate TLS must overwrite `X-Forwarded-Proto`. Do not follow redirects or send the transfer grant header to any other host. `files_export`, `transfer_stage_create`, and staged `files_apply` exist only on `/mcp`; the HTTP adapter offers inline `files_apply` only. Expired grants and staged payloads are refused: re-stage or re-export.

Recovery: `file_authority_changed` means refresh with `files_manifest` before writing. `exec_job_not_found` means the job is unknown and does not require a runtime restart. `workspace_busy` means retry later. `already_exists` means re-read before creating. `path_alias` and `path_overlap` reject only the affected changes: give each path one spelling and avoid file/descendant overlap, then resubmit them. If an exec wait returns `observation_unavailable`, keep the job ID and retrieve it with `exec_get`; never resubmit the command. After a 504 on `exec_start` (outcome unknown), do not resubmit: call `exec_list` first.

Coordination: saved-tree writes are coordinated across server processes. Gitignore maintenance, bootstrap, manager-side Git, archive and SCM import, snapshot restore, and writers outside Ragtime are not coordinated across server processes; do not run them while editing the same workspace. `context` is observational and unpinned; use `files_manifest` for write hashes.
""",
        "runtime": USERSPACE_ENTRYPOINT_SETUP_PROMPT
        + "\n\n"
        + _USERSPACE_RUNTIME_BRIDGE_BLOCK
        + _topic(template, "#### Terminal tool", "### File tool workflow"),
        "live-data": _USERSPACE_DATA_WIRING_BLOCK.format(userspace_shared_live_data_guardrails=USERSPACE_SHARED_LIVE_DATA_GUARDRAILS.strip()),
        "persistence": (
            "## Persistence applicability\n\n"
            "Apply Lane A only when caller-authorized workspace facts list selected live-data tools. "
            "Apply Lane B only when caller-authorized workspace facts declare SQLite persistence enabled. "
            "Shared targets are supplied separately.\n"
            + build_userspace_data_and_persistence_boundaries_fragment(include_sqlite_persistence=None, has_live_data_tools=None, shared_sqlite_databases=[])
        ),
        "identity": _topic(template, "#### Optional platform primitives", "#### Terminal tool"),
        "ui": _topic(template, "### Theme + CSS rules"),
        "storage": (
            "\n### Mount and object-storage facts\n\nOnly caller-authorized facts enumerate mount paths, bucket names, public/private roots, source availability, and writeability. Do not infer unlisted filesystem or object-storage access.\n"
            + _USERSPACE_OBJECT_STORAGE_SDK_GUIDANCE
        ),
    }
    documents["workspace"] += (
        "\n## Environment value redaction\n\nEnvironment values are intentionally absent from external guidance and facts. Only `has_value` indicates whether a variable is set or missing; it never reveals the value.\n"
    )
    return {topic: translate_internal_tool_references(text) for topic, text in documents.items()}
