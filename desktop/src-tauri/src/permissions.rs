fn identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

fn mcp_server_id(value: &str) -> bool {
    value.len() == 32
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn provider_id(value: &str) -> bool {
    matches!(
        value,
        "openai"
            | "anthropic"
            | "openrouter"
            | "ollama"
            | "llama_cpp"
            | "lmstudio"
            | "omlx"
            | "openai_compatible"
            | "github_copilot"
            | "openai_codex"
            | "claude_code"
    )
}

fn query_allowed(query: &str) -> bool {
    query.len() <= 4096
        && query.split('&').all(|pair| {
            let Some((name, value)) = pair.split_once('=') else {
                return false;
            };
            if name == "owner_scope" {
                return value == "self";
            }
            matches!(
                name,
                "cursor"
                    | "since_version"
                    | "since"
                    | "until"
                    | "limit"
                    | "cursor_updated_at"
                    | "cursor_id"
                    | "offset"
                    | "before"
                    | "after"
                    | "anchor"
                    | "start"
                    | "end"
                    | "revision"
                    | "start_index"
                    | "end_index"
                    | "before_index"
                    | "after_index"
                    | "around_index"
                    | "max_bytes"
                    | "branch_id"
            )
        })
}

pub fn admitted(method: &str, path: &str) -> bool {
    if path.contains(['#', '\\', '\r', '\n']) || path.len() > 8192 {
        return false;
    }
    let route = match path.split_once('?') {
        Some((route, query)) if query_allowed(query) => route,
        Some(_) => return false,
        None => path,
    };
    let parts: Vec<_> = route.split('/').collect();
    match (method, parts.as_slice()) {
        ("GET", ["", "health"] | ["", "auth", "status"] | ["", "desktop", "profile"]) => true,
        ("GET" | "PATCH", ["", "auth", "me"]) => true,
        ("GET" | "PUT", ["", "desktop", "provider"]) => true,
        ("POST", ["", "desktop", "provider", "test"]) => true,
        ("GET", ["", "desktop", "provider", "catalog"]) => true,
        ("PATCH", ["", "desktop", "provider", "preferences"]) => true,
        ("DELETE", ["", "desktop", "provider", provider]) => provider_id(provider),
        ("GET", ["", "desktop", "provider-auth", "claude_code", "status"]) => true,
        ("PUT", ["", "desktop", "provider-auth", "claude_code", "executable"]) => true,
        (
            "POST",
            ["", "desktop", "provider-auth", "claude_code", "start" | "complete" | "cancel"],
        ) => true,
        ("GET", ["", "desktop", "provider-auth", "github_copilot" | "openai_codex", "status"]) => {
            true
        }
        (
            "POST",
            ["", "desktop", "provider-auth", "github_copilot" | "openai_codex", "start" | "poll" | "cancel" | "clear"],
        ) => true,
        ("GET", ["", "desktop", "folders"]) => true,
        ("POST", ["", "desktop", "folders", "search" | "preview"]) => true,
        ("POST", ["", "desktop", "folders", id, "scan" | "cancel" | "analyze"]) => identifier(id),
        ("DELETE", ["", "desktop", "folders", id]) => identifier(id),
        ("POST", ["", "desktop", "indexer", "drafts", id, "analyze" | "start"])
        | ("DELETE", ["", "desktop", "indexer", "drafts", id]) => identifier(id),
        ("GET", ["", "desktop", "git"]) => true,
        ("POST", ["", "desktop", "git", "branches"]) => true,
        ("POST", ["", "desktop", "indexer", "git-drafts", "analyze"]) => true,
        ("POST", ["", "desktop", "indexer", "git-drafts", id, "start"])
        | ("DELETE", ["", "desktop", "indexer", "git-drafts", id]) => identifier(id),
        ("POST", ["", "desktop", "git", id, "analyze" | "refresh" | "cancel"]) => identifier(id),
        ("DELETE", ["", "desktop", "git", id]) => *id != "branches" && identifier(id),
        ("GET" | "POST", ["", "desktop", "connections"]) => true,
        ("GET" | "DELETE", ["", "desktop", "company"]) => true,
        ("POST", ["", "desktop", "company", "refresh"]) => true,
        ("POST", ["", "desktop", "connections", "test"]) => true,
        ("GET" | "PUT", ["", "desktop", "tools", id]) => identifier(id),
        ("POST", ["", "desktop", "connections", id, "read"])
        | ("DELETE", ["", "desktop", "connections", id]) => identifier(id),
        ("POST", ["", "desktop", "engineering", "execute" | "vault"])
        | ("DELETE", ["", "desktop", "engineering", "document" | "vault"]) => cfg!(windows),
        ("GET", ["", "desktop", "engineering", "preview", id]) => cfg!(windows) && identifier(id),
        ("GET", ["", "desktop", "engineering", "selection"]) => cfg!(windows),
        ("GET", ["", "indexes", "chat", "available-models" | "model-preferences"]) => true,
        ("GET" | "POST", ["", "indexes", "conversations"]) => true,
        ("GET" | "DELETE", ["", "indexes", "conversations", id]) => identifier(id),
        ("POST", ["", "indexes", "conversations", "branches", "search"]) => true,
        (
            "GET",
            ["", "indexes", "conversations", id, "latest-exchange" | "message-window" | "branches" | "branch-points" | "task"
            | "task-state" | "interrupted-task" | "events" | "queue"],
        ) => identifier(id),
        ("GET", ["", "indexes", "conversations", id, "messages", index]) => {
            identifier(id) && index.parse::<usize>().is_ok()
        }
        (
            "PATCH",
            ["", "indexes", "conversations", id, "title" | "model" | "tool-output-mode" | "compaction-marker"],
        ) => identifier(id),
        (
            "POST",
            ["", "indexes", "conversations", id, "truncate" | "compact" | "attachments" | "queue" | "branches"],
        ) => identifier(id),
        (
            "POST",
            ["", "indexes", "conversations", id, "messages", "background"]
            | ["", "indexes", "conversations", id, "queue", "dispatch"]
            | ["", "indexes", "conversations", id, "branches", "edit-resend" | "switch" | "release"],
        ) => identifier(id),
        ("DELETE", ["", "indexes", "conversations", id, "queue" | "branches", item]) => {
            identifier(id) && identifier(item)
        }
        ("GET", ["", "indexes", "tasks", id] | ["", "indexes", "tasks", id, "stream"])
        | ("POST", ["", "indexes", "tasks", id, "cancel"]) => identifier(id),
        ("GET" | "POST", ["", "desktop", "mcp", "servers"]) => true,
        ("POST", ["", "desktop", "mcp", "servers", "test"]) => true,
        ("GET" | "DELETE", ["", "desktop", "mcp", "servers", "test", id]) => identifier(id),
        ("PUT" | "DELETE", ["", "desktop", "mcp", "servers", id]) => mcp_server_id(id),
        ("POST", ["", "desktop", "mcp", "servers", id, "refresh"]) => mcp_server_id(id),
        ("GET" | "PUT", ["", "desktop", "agent-settings"]) => true,
        _ => false,
    }
}
