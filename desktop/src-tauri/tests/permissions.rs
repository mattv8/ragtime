#[path = "../src/permissions.rs"]
mod permissions;

#[test]
fn only_named_paths_and_methods_cross_the_native_boundary() {
    for (method, path) in [
        ("GET", "/desktop/profile"),
        (
            "GET",
            "/indexes/tasks/9c862309-6a9a-4d39-8d24-bae63eb87b10/stream?since_version=12",
        ),
        ("POST", "/indexes/conversations/abc-123/attachments"),
        ("PUT", "/desktop/provider"),
        ("GET", "/desktop/connections"),
        ("POST", "/desktop/connections/test"),
        ("PUT", "/desktop/tools/chat-id"),
        ("GET", "/indexes/conversations/summaries?owner_scope=self"),
    ] {
        assert!(permissions::admitted(method, path), "{method} {path}");
    }
    for (method, path) in [
        ("DELETE", "/desktop/profile"),
        ("GET", "/indexes/conversations/abc/share-links"),
        ("GET", "//example.test/desktop/profile"),
        ("POST", "/desktop/folders/grant"),
        ("POST", "/desktop/engineering/document"),
        ("POST", "/desktop/data/transfer"),
        ("POST", "/desktop/stop"),
        ("POST", "/desktop/activate"),
        ("POST", "/desktop/quiesce"),
        ("GET", "/desktop/activity"),
        ("PUT", "/indexes/conversations/id/tools"),
        ("POST", "/desktop/company/finish"),
        ("POST", "/desktop/company/begin"),
        (
            "GET",
            "/desktop/engineering/artifact/0123456789abcdef0123456789abcdef",
        ),
        ("GET", "/indexes/conversations/summaries?owner_scope=others"),
        ("GET", "/indexes/tasks/../../auth/me"),
        ("GET", "/indexes/conversations/%2e%2e"),
        ("GET", "/indexes/conversations/abc?workspace_id=xyz"),
        ("GET", "/indexes/conversations/abc?%77orkspace_id=xyz"),
        ("GET", "/auth/me#test"),
        ("GET", "/v1/models"),
    ] {
        assert!(!permissions::admitted(method, path), "{method} {path}");
    }
}

#[test]
fn desktop_indexer_routes_are_scoped_to_review_and_sources() {
    for (method, path) in [
        ("POST", "/desktop/indexer/drafts/draft_123/analyze"),
        ("POST", "/desktop/indexer/drafts/draft_123/start"),
        ("DELETE", "/desktop/indexer/drafts/draft_123"),
        ("POST", "/desktop/folders/src-abc/analyze"),
        ("GET", "/desktop/git"),
        ("POST", "/desktop/git/branches"),
        ("POST", "/desktop/indexer/git-drafts/analyze"),
        ("POST", "/desktop/indexer/git-drafts/draft_123/start"),
        ("DELETE", "/desktop/indexer/git-drafts/draft_123"),
        ("POST", "/desktop/git/src-abc/analyze"),
        ("POST", "/desktop/git/src-abc/refresh"),
        ("POST", "/desktop/git/src-abc/cancel"),
        ("DELETE", "/desktop/git/src-abc"),
    ] {
        assert!(permissions::admitted(method, path), "{method} {path}");
    }
    for (method, path) in [
        ("POST", "/desktop/folders/grant"),
        ("POST", "/desktop/indexer/drafts"),
        ("GET", "/desktop/indexer/drafts"),
        ("POST", "/desktop/indexer/drafts/../../etc/passwd/analyze"),
        ("POST", "/desktop/git/grant"),
        ("POST", "/desktop/indexer/git-drafts"),
        ("GET", "/desktop/git/abc/refresh"),
        ("DELETE", "/desktop/git/branches"),
        ("POST", "/desktop/folders/abc/start"),
        ("GET", "/desktop/git/drafts"),
    ] {
        assert!(!permissions::admitted(method, path), "{method} {path}");
    }
}

#[test]
fn desktop_settings_routes_are_admitted() {
    let operation_id = "AbC-123_xyz0AbC-123_xyz0AbC-12";
    let server_id = "0123456789abcdef0123456789abcdef";
    for (method, path) in [
        ("GET", "/desktop/provider/catalog".to_owned()),
        ("PATCH", "/desktop/provider/preferences".to_owned()),
        ("DELETE", "/desktop/provider/openai".to_owned()),
        ("DELETE", "/desktop/provider/claude_code".to_owned()),
        ("DELETE", "/desktop/provider/llama_cpp".to_owned()),
        ("DELETE", "/desktop/provider/openai_compatible".to_owned()),
        (
            "GET",
            "/desktop/provider-auth/claude_code/status".to_owned(),
        ),
        (
            "PUT",
            "/desktop/provider-auth/claude_code/executable".to_owned(),
        ),
        (
            "POST",
            "/desktop/provider-auth/claude_code/start".to_owned(),
        ),
        (
            "POST",
            "/desktop/provider-auth/claude_code/complete".to_owned(),
        ),
        (
            "POST",
            "/desktop/provider-auth/claude_code/cancel".to_owned(),
        ),
        (
            "GET",
            "/desktop/provider-auth/github_copilot/status".to_owned(),
        ),
        (
            "GET",
            "/desktop/provider-auth/openai_codex/status".to_owned(),
        ),
        (
            "POST",
            "/desktop/provider-auth/github_copilot/start".to_owned(),
        ),
        (
            "POST",
            "/desktop/provider-auth/github_copilot/poll".to_owned(),
        ),
        (
            "POST",
            "/desktop/provider-auth/github_copilot/cancel".to_owned(),
        ),
        (
            "POST",
            "/desktop/provider-auth/github_copilot/clear".to_owned(),
        ),
        (
            "POST",
            "/desktop/provider-auth/openai_codex/start".to_owned(),
        ),
        (
            "POST",
            "/desktop/provider-auth/openai_codex/poll".to_owned(),
        ),
        (
            "POST",
            "/desktop/provider-auth/openai_codex/cancel".to_owned(),
        ),
        (
            "POST",
            "/desktop/provider-auth/openai_codex/clear".to_owned(),
        ),
        ("GET", "/desktop/mcp/servers".to_owned()),
        ("POST", "/desktop/mcp/servers".to_owned()),
        ("POST", "/desktop/mcp/servers/test".to_owned()),
        ("GET", format!("/desktop/mcp/servers/test/{operation_id}")),
        (
            "DELETE",
            format!("/desktop/mcp/servers/test/{operation_id}"),
        ),
        ("PUT", format!("/desktop/mcp/servers/{server_id}")),
        ("DELETE", format!("/desktop/mcp/servers/{server_id}")),
        ("POST", format!("/desktop/mcp/servers/{server_id}/refresh")),
        ("GET", "/desktop/agent-settings".to_owned()),
        ("PUT", "/desktop/agent-settings".to_owned()),
    ] {
        assert!(permissions::admitted(method, &path), "{method} {path}");
    }
}

#[test]
fn desktop_provider_refresh_route_is_admitted_for_known_providers() {
    for provider in [
        "openai",
        "openai_codex",
        "ollama",
        "claude_code",
        "openai_compatible",
    ] {
        let path = format!("/desktop/provider/{provider}/refresh");
        assert!(permissions::admitted("POST", &path), "POST {path}");
    }
}

#[test]
fn desktop_provider_refresh_route_rejects_other_methods_and_bad_shapes() {
    for (method, path) in [
        ("GET", "/desktop/provider/openai/refresh"),
        ("DELETE", "/desktop/provider/openai/refresh"),
        ("PUT", "/desktop/provider/openai/refresh"),
        ("PATCH", "/desktop/provider/openai/refresh"),
        ("POST", "/desktop/provider/unknown/refresh"),
        ("POST", "/desktop/provider/test/refresh"),
        ("POST", "/desktop/provider/../etc/refresh"),
        ("POST", "/desktop/provider//refresh"),
        ("POST", "/desktop/provider/openai/refresh/extra"),
        ("POST", "/desktop/provider/openai/refresh?workspace_id=xyz"),
        ("POST", "/desktop/provider/OpenAI/refresh"),
    ] {
        assert!(!permissions::admitted(method, path), "{method} {path}");
    }
}

#[test]
fn desktop_settings_routes_reject_unknown_providers_and_wrong_shapes() {
    let server_path = "/desktop/mcp/servers/0123456789abcdef0123456789abcdef";
    let refresh_path = format!("{server_path}/refresh");
    for (method, path) in [
        ("DELETE", "/desktop/provider/unknown"),
        ("DELETE", "/desktop/provider/test"),
        ("GET", "/desktop/provider-auth/unknown/status"),
        ("POST", "/desktop/provider/catalog"),
        ("GET", "/desktop/provider/openai"),
        ("POST", "/desktop/mcp/servers/test/abc"),
        ("PUT", "/desktop/provider-auth/github_copilot/executable"),
        ("PUT", "/desktop/provider-auth/claude_code/start"),
        ("DELETE", "/desktop/provider-auth/claude_code/status"),
        ("DELETE", "/desktop/agent-settings"),
        ("POST", "/desktop/agent-settings"),
        ("POST", "/desktop/mcp/servers/abc/call"),
        ("GET", "/desktop/mcp/servers/abc"),
        ("GET", "/desktop/mcp/servers/abc/refresh"),
        ("POST", "/desktop/mcp/servers/test/abc/extra"),
        ("PATCH", "/desktop/mcp/servers/test"),
        ("POST", server_path),
        ("PATCH", refresh_path.as_str()),
        ("GET", refresh_path.as_str()),
        ("GET", "/desktop/mcp/servers/test/abc?workspace_id=xyz"),
        ("GET", "/desktop/provider/catalog?workspace_id=xyz"),
        ("GET", "/desktop/agent-settings?foo=bar"),
        ("PUT", "/desktop/mcp/servers/abc?workspace_id=xyz"),
        ("PUT", "/desktop/mcp/servers/test"),
        ("DELETE", "/desktop/mcp/servers/test"),
        ("POST", "/desktop/mcp/servers/test/refresh"),
        ("PUT", "/desktop/mcp/servers/abc-123"),
        ("DELETE", "/desktop/mcp/servers/abc-123"),
        ("POST", "/desktop/mcp/servers/abc-123/refresh"),
        (
            "PUT",
            "/desktop/mcp/servers/0123456789ABCDEF0123456789ABCDEF",
        ),
    ] {
        assert!(!permissions::admitted(method, path), "{method} {path}");
    }
}
