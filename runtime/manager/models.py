from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..core.shared import RUNTIME_EXEC_TIMEOUT_HARD_CAP_SECONDS, RuntimeSessionState


@dataclass
class ManagerSession:
    provider_session_id: str
    workspace_id: str
    leased_by_user_id: str
    worker_session_id: str
    pty_access_token: str
    preview_internal_url: str
    launch_framework: str | None
    launch_command: str | None
    launch_cwd: str | None
    launch_port: int | None
    runtime_capabilities: dict[str, Any] | None
    state: RuntimeSessionState
    devserver_running: bool
    last_error: str | None
    runtime_operation_id: str | None
    runtime_operation_phase: str | None
    runtime_operation_started_at: datetime | None
    runtime_operation_updated_at: datetime | None
    bridge_credential: RuntimeBridgeCredentialMetadata | None
    updated_at: datetime
    lease_expires_at: datetime
    file_authority: str | None = None


class StartSessionRequest(BaseModel):
    workspace_id: str = Field(description="Workspace ID")
    leased_by_user_id: str = Field(description="User ID leasing the runtime")
    provider_session_id: str | None = Field(
        default=None,
        description="Optional provider session id for idempotent resume",
    )
    workspace_env: dict[str, str] = Field(
        default_factory=dict,
        description=("Workspace environment variables resolved by control plane. Values are injected server-side into devserver runtime only."),
    )
    workspace_env_visibility: dict[str, bool] = Field(
        default_factory=dict,
        description=(
            "Workspace environment variable visibility map for agent-facing shells. Keys are variable names and values indicate whether a secret value exists."
        ),
    )
    workspace_mounts: list[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "Workspace mount specs resolved by control plane. Each entry has source_local_path, target_path, "
            "source_type, mount_backend, read_only, and optional runtime_mount_mode."
        ),
    )
    bridge_credential_mode: Literal["worker_file"] = "worker_file"
    bridge_token_file_initial_token: str | None = Field(default=None, exclude=True)


class RuntimeBridgeCredentialMetadata(BaseModel):
    bridge_url: str = Field(description="Runtime bridge URL")
    token_kind: str = Field(description="Decoded bridge token kind")
    workspace_id: str = Field(description="Workspace ID bound to the bridge token")
    session_id: str = Field(description="Workspace session ID bound to the bridge token")
    issued_at: datetime = Field(description="Token issued-at timestamp")
    expires_at: datetime = Field(description="Token expiration timestamp")
    mode: Literal["worker_file"] = "worker_file"
    revision: int = Field(default=0, ge=0)


class BridgeCredentialRefreshRequest(BaseModel):
    token: str = Field(min_length=1)
    expected_session_id: str = Field(min_length=1)
    expected_revision: int = Field(ge=0)
    request_id: str = Field(min_length=8, max_length=128)


class RuntimeAppRestartRequest(BaseModel):
    request_id: str = Field(min_length=8, max_length=128)


class _BaseSessionFields(BaseModel):
    """Shared fields across manager and worker session responses."""

    workspace_id: str = Field(description="Workspace ID")
    state: RuntimeSessionState = Field(description="Runtime state")
    preview_internal_url: str = Field(description="Internal preview URL")
    launch_framework: str | None = Field(
        default=None,
        description="Detected runtime framework",
    )
    launch_command: str | None = Field(
        default=None,
        description="Launch command for the runtime devserver",
    )
    launch_cwd: str | None = Field(
        default=None,
        description="Workspace-relative directory used to launch runtime",
    )
    launch_port: int | None = Field(
        default=None,
        description="Worker-local devserver port",
    )
    runtime_capabilities: dict[str, Any] | None = Field(
        default=None,
        description="Runtime worker capability metadata",
    )
    devserver_running: bool = Field(description="Whether devserver is running")
    last_error: str | None = Field(default=None, description="Last runtime error")
    runtime_operation_id: str | None = Field(
        default=None,
        description="Current async runtime operation id",
    )
    runtime_operation_phase: str | None = Field(
        default=None,
        description="Current async runtime operation phase",
    )
    runtime_operation_started_at: datetime | None = Field(
        default=None,
        description="Timestamp when current runtime operation started",
    )
    runtime_operation_updated_at: datetime | None = Field(
        default=None,
        description="Timestamp when current runtime operation phase was last updated",
    )
    bridge_credential: RuntimeBridgeCredentialMetadata | None = Field(
        default=None,
        description="Safe runtime bridge credential metadata derived from workspace env",
    )
    updated_at: datetime = Field(description="Session update time")


FILE_AUTHORITY_SAVED = "saved"


def file_authority_changed_detail() -> dict[str, str]:
    return {"code": "file_authority_changed", "message": "Workspace file authority changed; retry against the current tree"}


class RuntimeSessionResponse(_BaseSessionFields):
    provider_session_id: str = Field(description="Runtime provider session identifier")
    file_authority: str | None = Field(
        default=None,
        description="Opaque live workspace file tree generation observed from the worker",
    )


class WorkerStartSessionRequest(BaseModel):
    workspace_id: str = Field(description="Workspace ID")
    provider_session_id: str = Field(description="Manager provider session identifier")
    pty_access_token: str = Field(description="Manager-issued PTY access token")
    workspace_env: dict[str, str] = Field(
        default_factory=dict,
        description="Workspace env map for devserver injection",
    )
    workspace_env_visibility: dict[str, bool] = Field(
        default_factory=dict,
        description=("Workspace env visibility map for agent-facing PTY and exec commands"),
    )
    workspace_mounts: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Workspace mount specs for sandbox materialization or live bind mounting",
    )
    bridge_credential_mode: Literal["worker_file"] = "worker_file"
    bridge_token_file_initial_token: str | None = Field(default=None, exclude=True)


class WorkerSessionResponse(_BaseSessionFields):
    worker_session_id: str = Field(description="Worker-local session id")
    file_authority: str | None = Field(default=None, description="Opaque live workspace file tree generation")


class RuntimePtyUrlResponse(BaseModel):
    ws_url: str = Field(description="Websocket URL for PTY stream")


class RuntimeFileReadResponse(BaseModel):
    path: str = Field(description="Workspace-relative path")
    content: str = Field(description="File content")
    exists: bool = Field(description="Whether the file exists")
    updated_at: datetime = Field(description="Updated timestamp")
    actual_updated_at: datetime | None = Field(default=None, description="Filesystem modification timestamp")
    content_hash: str | None = Field(default=None, description="SHA-256 hash of the UTF-8 file content")
    artifact_metadata: dict[str, Any] | None = Field(default=None, description="Artifact sidecar metadata")
    is_utf8_text: bool = Field(default=True, description="Whether content is valid UTF-8 text")


class RuntimeFileWriteRequest(BaseModel):
    content: str = Field(description="File content to persist")
    expected_content_hash: str | None = Field(default=None, description="Required current SHA-256 hash; null requires the file be absent")
    require_content_hash: bool = Field(default=False, description="Whether expected_content_hash must match, including null for an absent file")
    artifact_metadata: dict[str, Any] | None = Field(default=None, description="Artifact sidecar metadata to persist with the file")


class RuntimeFileDeleteRequest(BaseModel):
    expected_content_hash: str | None = Field(default=None, description="Required current SHA-256 hash; null requires the file be absent")
    require_content_hash: bool = Field(default=False, description="Whether expected_content_hash must match, including null for an absent file")


class RuntimeFileMoveRequest(BaseModel):
    old_path: str = Field(min_length=1, description="Existing workspace-relative path")
    new_path: str = Field(min_length=1, description="New workspace-relative path")
    expected_content_hash: str | None = None
    require_content_hash: bool = False


class RuntimeContentProbeRequest(BaseModel):
    path: str = Field(default="", description="Workspace-relative preview path")
    timeout_ms: int = Field(default=15000, description="Navigation timeout in ms")
    wait_after_load_ms: int = Field(
        default=2000,
        description="Post-load settle wait for JS rendering",
    )
    inject_mock_context: bool = Field(
        default=False,
        description="Inject a mock window.__ragtime_context so live-data rendering code paths execute during probe",
    )


class RuntimeContentProbeResponse(BaseModel):
    ok: bool = Field(description="Whether the content probe succeeded")
    workspace_id: str = Field(description="Workspace ID")
    preview_path: str = Field(description="Workspace-relative preview path")
    status_code: int | None = Field(default=None, description="HTTP status code from the page")
    body_text_length: int = Field(default=0, description="Length of visible text in the rendered page")
    body_text_preview: str = Field(default="", description="First 200 chars of visible text")
    body_html_length: int = Field(default=0, description="Length of innerHTML in the rendered page")
    title: str = Field(default="", description="Document title after render")
    has_error_indicator: bool = Field(
        default=False,
        description="Whether common error strings were found in page text",
    )
    console_errors: list[str] = Field(
        default_factory=list,
        description="First few console errors captured during page load",
    )
    mcp: dict[str, Any] | None = Field(
        default=None,
        description="MCP request/response metadata for the runtime tool call",
    )


class RuntimeScreenshotRequest(BaseModel):
    path: str = Field(default="", description="Workspace-relative preview path")
    width: int = Field(default=1440, description="Requested viewport width")
    height: int = Field(default=900, description="Requested viewport height")
    full_page: bool = Field(default=True, description="Capture full page screenshot")
    timeout_ms: int = Field(default=25000, description="Navigation timeout in ms")
    wait_for_selector: str = Field(
        default="body",
        description="Optional selector to wait for before capture",
    )
    capture_element: bool = Field(
        default=False,
        description=("Capture the unique visible element matched by wait_for_selector. Fails when selector is missing or ambiguous."),
    )
    clip_padding_px: int = Field(
        default=16,
        ge=0,
        le=256,
        description="Optional padding around element clip in pixels",
    )
    wait_after_load_ms: int = Field(
        default=1800,
        description="Extra post-load settle wait before capture (helps absorb HMR reloads)",
    )
    refresh_before_capture: bool = Field(
        default=True,
        description="Refresh the page once before screenshot capture",
    )


class RuntimeScreenshotResponse(BaseModel):
    ok: bool = Field(description="Whether screenshot capture succeeded")
    workspace_id: str = Field(description="Workspace ID")
    preview_path: str = Field(description="Workspace-relative preview path")
    screenshot_path: str = Field(description="Absolute screenshot file path")
    screenshot_size_bytes: int = Field(description="Screenshot file size in bytes")
    render: dict[str, Any] = Field(description="Capture/render settings metadata")
    probe: dict[str, Any] = Field(description=("Captured browser probe metadata including optional element clipping diagnostics"))
    mcp: dict[str, Any] | None = Field(
        default=None,
        description="MCP request/response metadata for the runtime tool call",
    )


class RuntimeMcpToolCallRequest(BaseModel):
    server_name: str = Field(
        default="playwright",
        description="Runtime MCP server name to route the call to (e.g. 'playwright')",
    )
    tool_name: str = Field(description="Runtime MCP tool name to call")
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON arguments passed to the MCP tool",
    )
    timeout_ms: int = Field(
        default=25000,
        ge=1000,
        le=60000,
        description="MCP tool call timeout in milliseconds",
    )


class RuntimeMcpToolCallResponse(BaseModel):
    ok: bool = Field(description="Whether the MCP tool call succeeded")
    server_id: str = Field(description="Runtime MCP server identifier")
    server_name: str = Field(description="Runtime MCP server display name")
    tool_name: str = Field(description="MCP tool name")
    request: dict[str, Any] = Field(description="MCP tool request payload")
    response: dict[str, Any] = Field(description="MCP tool response payload")


class RuntimeMcpToolInfo(BaseModel):
    server_name: str = Field(description="Runtime MCP server name the tool belongs to")
    server_id: str = Field(description="Runtime MCP server identifier")
    name: str = Field(description="MCP tool name")
    description: str = Field(default="", description="Tool description")
    input_schema: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON Schema describing the tool's input arguments",
    )
    agent_excluded: bool = Field(
        default=False,
        description="Whether this tool is reserved for UI/backend use and hidden from the agent",
    )


class RuntimeMcpToolListResponse(BaseModel):
    tools: list[RuntimeMcpToolInfo] = Field(
        default_factory=list,
        description="Aggregated tools across all registered runtime MCP servers",
    )


class RuntimeRestartRequest(BaseModel):
    workspace_env: dict[str, str] | None = Field(
        default=None,
        description="If provided, update workspace environment variables before restart",
    )
    workspace_env_visibility: dict[str, bool] | None = Field(
        default=None,
        description=("If provided, update the redacted workspace environment visibility view used by PTY and terminal exec before restart"),
    )
    workspace_mounts: list[dict[str, Any]] | None = Field(
        default=None,
        description="If provided, refresh workspace mounts before restart",
    )


class RuntimeMountRefreshRequest(BaseModel):
    workspace_mounts: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Workspace mount specs to rematerialize into the active sandbox",
    )
    replace: bool = Field(
        default=False,
        description="Replace the active runtime mount set instead of merging the provided specs by target path",
    )


class RuntimeExecRequest(BaseModel):
    command: str = Field(description="Shell command to execute")
    timeout_seconds: int = Field(
        default=120,
        ge=1,
        le=RUNTIME_EXEC_TIMEOUT_HARD_CAP_SECONDS,
        description="Maximum execution time in seconds",
    )
    cwd: str | None = Field(
        default=None,
        description="Optional workspace-relative working directory",
    )


class RuntimeExecResponse(BaseModel):
    exit_code: int = Field(description="Process exit code")
    stdout: str = Field(description="Standard output (truncated if large)")
    stderr: str = Field(description="Standard error (truncated if large)")
    timed_out: bool = Field(default=False, description="Whether command timed out")
    truncated: bool = Field(
        default=False,
        description="Whether output was truncated due to size limits",
    )


class RuntimeExecJobRequest(RuntimeExecRequest):
    """Addressable, disconnect-safe programmatic sandbox execution request."""

    user_id: str | None = Field(default=None, description="Acting user ID for minimal job attribution")
    credential_id: str | None = Field(default=None, description="Development credential ID for minimal job attribution")
    operation: str = Field(default="exec", min_length=1, max_length=64, description="Calling operation name for minimal job attribution")


class RuntimeExecJobResponse(BaseModel):
    id: str = Field(description="Addressable execution job ID")
    status: str = Field(description="running, completed, failed, cancelled, timed_out, or interrupted")
    exit_code: int | None = Field(default=None, description="Process exit code once known")
    output: str = Field(default="", description="Bounded output after the requested cursor")
    cursor: int = Field(default=0, description="Effective absolute output cursor used for this response")
    next_cursor: int = Field(default=0, description="Absolute cursor for the next output request")
    truncated_before: int = Field(default=0, description="Output before this absolute cursor was discarded")
    timed_out: bool = Field(default=False, description="Whether the job reached its timeout")
    created_at: datetime = Field(description="Job creation timestamp")
    finished_at: datetime | None = Field(default=None, description="Terminal transition timestamp")
    user_id: str | None = Field(default=None, description="Minimal acting-user attribution")
    credential_id: str | None = Field(default=None, description="Minimal credential attribution")
    operation: str = Field(default="exec", description="Calling operation attribution")


class RuntimeExternalBrowseRequest(BaseModel):
    url: str = Field(description="Absolute http/https URL to navigate to")
    timeout_ms: int = Field(
        default=20000,
        ge=1000,
        le=60000,
        description="Navigation timeout in milliseconds",
    )
    wait_after_load_ms: int = Field(
        default=1500,
        ge=0,
        le=15000,
        description="Post-load settle delay before extracting content",
    )
    extract_links: bool = Field(
        default=True,
        description="Whether to extract a small set of top links from the page",
    )
    max_text_chars: int = Field(
        default=4000,
        ge=200,
        le=20000,
        description="Maximum visible-text characters to return",
    )
    max_links: int = Field(
        default=20,
        ge=0,
        le=100,
        description="Maximum number of links to return when extract_links is true",
    )
    user_agent: str = Field(
        default="",
        description="Optional User-Agent override; empty uses Playwright default",
    )


class RuntimeExternalBrowseLink(BaseModel):
    url: str = Field(description="Absolute URL of the link")
    text: str = Field(default="", description="Anchor text, trimmed")


class RuntimeExternalBrowseResponse(BaseModel):
    ok: bool = Field(description="Whether the navigation succeeded")
    url: str = Field(description="Final URL after redirects")
    requested_url: str = Field(description="Originally requested URL")
    status_code: int | None = Field(default=None, description="HTTP status code from the navigation")
    title: str = Field(default="", description="Document title after render")
    text: str = Field(default="", description="Visible page text (truncated)")
    text_length: int = Field(
        default=0,
        description="Length of the full visible text before truncation",
    )
    truncated: bool = Field(
        default=False,
        description="Whether returned text was truncated",
    )
    links: list[RuntimeExternalBrowseLink] = Field(
        default_factory=list,
        description="Top extracted links from the page",
    )
    console_errors: list[str] = Field(
        default_factory=list,
        description="First few console errors observed during navigation",
    )
    mcp: dict[str, Any] | None = Field(
        default=None,
        description="MCP request/response metadata for the runtime tool call",
    )


class RuntimePdfReadRequest(BaseModel):
    url: str = Field(description="Absolute http/https URL of the PDF to fetch")
    start_char: int = Field(
        default=0,
        ge=0,
        description="Character offset into extracted text for range reads",
    )
    max_chars: int = Field(
        default=8000,
        ge=1,
        le=50000,
        description="Maximum extracted text characters to return",
    )
    query: str = Field(
        default="",
        description="Optional phrase or terms to locate inside the extracted PDF text",
    )
    max_matches: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum query-centered snippets to return when query is set",
    )
    max_bytes: int = Field(
        default=10 * 1024 * 1024,
        ge=256 * 1024,
        le=50 * 1024 * 1024,
        description="Maximum PDF bytes to download before aborting",
    )
    user_agent: str = Field(
        default="",
        description="Optional User-Agent override; empty uses runtime default",
    )


class RuntimePdfReadMatch(BaseModel):
    match_start_char: int = Field(description="Match start character offset")
    match_end_char: int = Field(description="Match end character offset")
    snippet_start_char: int = Field(description="Snippet start character offset")
    snippet_end_char: int = Field(description="Snippet end character offset")
    text: str = Field(description="Snippet text")


class RuntimePdfReadResponse(BaseModel):
    status: str = Field(description="ok, error, too_large, not_pdf, empty, or skipped")
    ok: bool = Field(default=False, description="Whether PDF text was extracted")
    url: str = Field(description="Final URL after redirects")
    requested_url: str = Field(description="Originally requested URL")
    status_code: int | None = Field(default=None, description="Upstream HTTP status")
    content_type: str = Field(default="", description="Upstream content type")
    byte_count: int = Field(default=0, description="Downloaded PDF byte count")
    byte_limit: int = Field(default=0, description="Configured byte limit")
    declared_bytes: int | None = Field(default=None, description="Content-Length when provided")
    downloaded_bytes: int | None = Field(default=None, description="Bytes downloaded before aborting")
    failure_mode: str = Field(default="", description="Machine-readable failure class")
    error: str = Field(default="", description="Human-readable failure explanation")
    body_preview: str = Field(default="", description="Sanitized upstream response preview")
    text: str = Field(default="", description="Returned PDF text range or query snippets")
    text_start_char: int | None = Field(default=None, description="Returned range start")
    text_end_char: int | None = Field(default=None, description="Returned range end")
    text_length: int = Field(default=0, description="Full extracted text length")
    truncated: bool = Field(default=False, description="Whether more text remains")
    query: str = Field(default="", description="Normalized query used for snippets")
    max_chars: int = Field(default=0, description="Effective text character cap")
    matches: list[RuntimePdfReadMatch] = Field(
        default_factory=list,
        description="Query-centered matches when query is set",
    )
    match_count: int = Field(default=0, description="Number of returned matches")


class RuntimeWorkspaceFileInfo(BaseModel):
    path: str = Field(description="Workspace-relative path")
    size_bytes: int = Field(description="Entry size in bytes")
    updated_at: datetime = Field(description="Updated timestamp")
    entry_type: str = Field(description="Entry type: file or directory")


class RuntimeWorkspaceFileListRequest(BaseModel):
    include_dirs: bool = Field(
        default=False,
        description="Whether to include directories in the response",
    )
    workspace_mounts: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Resolved workspace mount specs used to project mounted files",
    )


class RuntimeWorkspaceFileListResponse(BaseModel):
    files: list[RuntimeWorkspaceFileInfo] = Field(
        default_factory=list,
        description="Workspace file tree entries",
    )


class RuntimeWorkspaceGitCommandRequest(BaseModel):
    args: list[str] = Field(
        default_factory=list,
        description="Git CLI arguments excluding the git executable",
    )
    env: dict[str, str] | None = Field(
        default=None,
        description="Optional environment override for the git subprocess",
    )
    sqlite_history_operation_id: str | None = Field(
        default=None,
        description="Trusted guarded SQLite-history restore operation authorizing this Git command",
    )
    legacy_maintenance_lease_id: str | None = Field(
        default=None,
        description="Trusted legacy SQLite maintenance lease authorizing this Git command",
    )


class RuntimeWorkspaceGitCommandResponse(BaseModel):
    returncode: int = Field(description="Git process exit code")
    stdout_b64: str = Field(description="Base64 encoded stdout bytes")
    stderr_b64: str = Field(description="Base64 encoded stderr bytes")


class RuntimeWorkspaceScmStatusResponse(BaseModel):
    has_sync_scope_files: bool = Field(description="Whether the workspace has any sync-scoped files")
    has_uncommitted_changes: bool = Field(description="Whether git status reports local changes")
    current_commit_hash: str | None = Field(
        default=None,
        description="Current HEAD commit hash when available",
    )


class ManagerSessionSummary(BaseModel):
    provider_session_id: str = Field(description="Provider session ID")
    workspace_id: str = Field(description="Workspace ID")
    state: str = Field(description="Session state")
    devserver_running: bool = Field(description="Whether devserver is running")


class RuntimeManagerHealthResponse(BaseModel):
    status: str = Field(description="Service status")
    workers_total: int = Field(description="Configured worker count")
    workers_leased: int = Field(description="Currently leased worker count")
    active_sessions: int = Field(description="Active runtime session count")
    max_sessions: int = Field(description="Maximum concurrent sessions")
    sessions: list[ManagerSessionSummary] = Field(default_factory=list, description="Summary of active sessions")
    metadata: dict[str, Any] | None = Field(
        default=None,
        description="Authenticated runtime capability metadata; null for unauthenticated liveness",
    )


class RuntimeManagerMaintenanceAcquireRequest(BaseModel):
    lease_id: str = Field(description="Caller-provided maintenance lease identifier")
    reason: str | None = Field(default=None, description="Optional reason for holding maintenance")
    retry_after_seconds: int = Field(
        default=60,
        ge=1,
        le=86400,
        description="Retry-After hint exposed while maintenance is active",
    )


class RuntimeManagerMaintenanceRenewRequest(BaseModel):
    ttl_seconds: int | None = Field(
        default=None,
        ge=1,
        le=86400,
        description="Optional lease TTL extension in seconds; defaults to the manager lease TTL",
    )


class RuntimeManagerMaintenanceLeaseResponse(BaseModel):
    active: bool = Field(description="Whether a maintenance lease is currently held")
    lease_id: str | None = Field(default=None, description="Active maintenance lease identifier")
    reason: str | None = Field(default=None, description="Reason associated with the active lease")
    retry_after_seconds: int | None = Field(default=None, description="Retry-After hint for callers")
    acquired_at: datetime | None = Field(default=None, description="When the current lease was acquired")
    expires_at: datetime | None = Field(default=None, description="When the current lease expires if unreleased")
    active_session_count: int = Field(default=0, description="Active runtime sessions remaining while maintenance is held")

    @classmethod
    def inactive(cls) -> "RuntimeManagerMaintenanceLeaseResponse":
        return cls(active=False, active_session_count=0)


class RuntimeWorkspaceMaintenanceRequest(BaseModel):
    """A non-retryable, per-workspace SQLite maintenance fence request."""

    lease_id: str = Field(min_length=1, max_length=128, description="Opaque caller-held maintenance lease ID")
    maintenance: bool = Field(description="True drains the workspace; false pins its current authoritative root")


class RuntimeWorkspaceMaintenanceResponse(BaseModel):
    workspace_id: str = Field(description="Validated workspace ID")
    lease_id: str = Field(description="Lease owning this workspace fence")
    authoritative_root: str = Field(description="Pinned authoritative workspace files root")
    sandbox_mode: str = Field(description="bind or chroot")
    maintenance: bool = Field(description="Whether the lease drains and blocks the workspace")
    container_instance: str | None = Field(default=None, description="Runtime container generation, when available")


class RuntimeLegacyGitDrainRequest(BaseModel):
    container_instance: str | None = None


class RuntimeLegacyGitDrainResponse(BaseModel):
    drained: bool
    lease_known: bool


class WorkerHealthResponse(BaseModel):
    status: str = Field(description="Worker status")
    service_mode: str = Field(description="Runtime service mode")
    active_sessions: int = Field(description="Active worker sessions")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Worker metadata")
