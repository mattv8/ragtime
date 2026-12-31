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
            if matches!(name, "enabled" | "enabled_only" | "refresh") {
                return matches!(value, "true" | "false");
            }
            if name == "status" {
                return matches!(value, "pending" | "all");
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
        ("GET" | "POST", ["", "indexes", "tools"] | ["", "indexes", "tool-groups"]) => true,
        (
            "POST",
            ["", "indexes", "tools", "reorder" | "import" | "test"]
            | ["", "indexes", "tool-groups", "reorder"],
        ) => true,
        ("GET", ["", "indexes", "tools", "heartbeat"] | ["", "indexes", "skills", "summary"]) => {
            true
        }
        (
            "POST",
            ["", "indexes", "tools", "postgres" | "mysql" | "mssql", "discover"]
            | ["", "indexes", "tools", "ssh", "generate-keypair"]
            | ["", "indexes", "filesystem", "ssh", "browse"]
            | ["", "indexes", "tools", "http-api", "openapi", "normalize"]
            | ["", "indexes", "tools", "http-api", "oauth", "discover" | "start" | "poll"],
        ) => true,
        ("GET" | "PUT" | "DELETE", ["", "indexes", "tools", id]) => {
            !matches!(
                *id,
                "reorder"
                    | "import"
                    | "test"
                    | "heartbeat"
                    | "postgres"
                    | "mysql"
                    | "mssql"
                    | "ssh"
                    | "http-api"
                    | "health"
            ) && identifier(id)
        }
        ("PUT" | "DELETE", ["", "indexes", "tool-groups", id]) => {
            *id != "reorder" && identifier(id)
        }
        (
            "POST",
            ["", "indexes", "tools", id, "toggle" | "export" | "clear-undecryptable-credentials" | "test"],
        )
        | ("GET", ["", "indexes", "tools", id, "http-api-edit-config" | "skill-proposals"]) => {
            identifier(id)
        }
        ("GET" | "POST", ["", "indexes", "tools", id, "skills"]) => identifier(id),
        ("PUT", ["", "indexes", "tools", id, "skills", "order"])
        | ("POST", ["", "indexes", "tools", id, "skills", "copy"])
        | ("GET", ["", "indexes", "tools", id, "skills", "builtin"]) => identifier(id),
        ("PUT" | "DELETE", ["", "indexes", "tools", id, "skills", skill]) => {
            identifier(id) && identifier(skill) && !matches!(*skill, "order" | "copy" | "builtin")
        }
        ("GET", ["", "health"] | ["", "auth", "status"] | ["", "desktop", "profile"]) => true,
        ("GET" | "PATCH", ["", "auth", "me"]) => true,
        ("GET" | "PUT", ["", "desktop", "provider"]) => true,
        ("POST", ["", "desktop", "provider", "test"]) => true,
        ("GET", ["", "desktop", "provider", "catalog"]) => true,
        ("PATCH", ["", "desktop", "provider", "preferences"]) => true,
        ("DELETE", ["", "desktop", "provider", provider]) => provider_id(provider),
        ("POST", ["", "desktop", "provider", provider, "refresh"]) => provider_id(provider),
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
        ("GET", ["", "desktop", "paired-servers"] | ["", "desktop", "paired-servers", "events"]) => {
            true
        }
        // begin, finish and cancel are native-only: they carry the loopback OAuth flow.
        ("POST", ["", "desktop", "paired-servers", id, "refresh"]) => {
            *id != "begin" && *id != "finish" && *id != "cancel" && identifier(id)
        }
        ("DELETE", ["", "desktop", "paired-servers", id]) => identifier(id),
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

#[cfg(test)]
mod paired_server_tests {
    use super::admitted;

    #[test]
    fn paired_server_management_routes_are_admitted_for_the_webview() {
        for (method, path) in [
            ("GET", "/desktop/paired-servers"),
            ("GET", "/desktop/paired-servers/events"),
            ("POST", "/desktop/paired-servers/a1b2c3d4e5f60718/refresh"),
            ("DELETE", "/desktop/paired-servers/a1b2c3d4e5f60718"),
        ] {
            assert!(admitted(method, path), "{method} {path}");
        }
    }

    #[test]
    fn native_only_pairing_steps_are_blocked_for_the_webview() {
        for (method, path) in [
            ("POST", "/desktop/paired-servers/begin"),
            ("POST", "/desktop/paired-servers/finish"),
            ("POST", "/desktop/paired-servers/cancel"),
            ("POST", "/desktop/paired-servers/begin/refresh"),
            ("POST", "/desktop/paired-servers/finish/refresh"),
            ("POST", "/desktop/paired-servers/cancel/refresh"),
            ("POST", "/desktop/paired-servers/bad%20id/refresh"),
            ("GET", "/desktop/paired-servers/begin"),
            ("DELETE", "/desktop/paired-servers/a/b"),
            ("DELETE", "/desktop/paired-servers/begin/refresh"),
        ] {
            assert!(!admitted(method, path), "{method} {path}");
        }
    }
}

#[cfg(test)]
mod tool_tests {
    use super::admitted;

    #[test]
    fn desktop_tool_and_skill_routes() {
        let routes = [
            ("GET", "/indexes/tools"),
            ("POST", "/indexes/tools"),
            ("POST", "/indexes/tools/reorder"),
            ("POST", "/indexes/tools/import"),
            ("GET", "/indexes/tools/t1"),
            ("PUT", "/indexes/tools/t1"),
            ("DELETE", "/indexes/tools/t1"),
            ("POST", "/indexes/tools/t1/toggle"),
            ("POST", "/indexes/tools/t1/export"),
            ("POST", "/indexes/tools/t1/clear-undecryptable-credentials"),
            ("GET", "/indexes/tool-groups"),
            ("POST", "/indexes/tool-groups"),
            ("POST", "/indexes/tool-groups/reorder"),
            ("PUT", "/indexes/tool-groups/g1"),
            ("DELETE", "/indexes/tool-groups/g1"),
            ("POST", "/indexes/tools/test"),
            ("POST", "/indexes/tools/t1/test"),
            ("GET", "/indexes/tools/heartbeat"),
            ("POST", "/indexes/tools/postgres/discover"),
            ("POST", "/indexes/tools/mysql/discover"),
            ("POST", "/indexes/tools/mssql/discover"),
            ("POST", "/indexes/tools/ssh/generate-keypair"),
            ("POST", "/indexes/filesystem/ssh/browse"),
            ("POST", "/indexes/tools/http-api/openapi/normalize"),
            ("GET", "/indexes/tools/t1/http-api-edit-config"),
            ("POST", "/indexes/tools/http-api/oauth/discover"),
            ("POST", "/indexes/tools/http-api/oauth/start"),
            ("POST", "/indexes/tools/http-api/oauth/poll"),
            ("GET", "/indexes/tools/t1/skills"),
            ("POST", "/indexes/tools/t1/skills"),
            ("PUT", "/indexes/tools/t1/skills/order"),
            ("POST", "/indexes/tools/t1/skills/copy"),
            ("PUT", "/indexes/tools/t1/skills/s1"),
            ("DELETE", "/indexes/tools/t1/skills/s1"),
            ("GET", "/indexes/tools/t1/skills/builtin"),
            ("GET", "/indexes/skills/summary"),
            ("GET", "/indexes/tools/t1/skill-proposals?status=pending"),
            (
                "GET",
                "/indexes/tools?enabled=true&enabled_only=true&refresh=false",
            ),
        ];
        for (method, path) in routes {
            assert!(admitted(method, path), "{method} {path}");
        }
        for (method, path) in [
            ("GET", "/indexes/tools/t1/access"),
            ("GET", "/indexes/tools/health/events"),
            ("GET", "/indexes/docker/discover"),
            ("GET", "/indexes/remote/pairings"),
            ("GET", "/indexes/mcp-routes/r1/skills"),
            ("GET", "/indexes/tools?enabled=1"),
            ("GET", "/indexes/tools?status=other"),
            ("GET", "/indexes/tools/health"),
            ("DELETE", "/indexes/tools/t1/skills/order"),
            ("DELETE", "/indexes/tool-groups/reorder"),
        ] {
            assert!(!admitted(method, path), "{method} {path}");
        }
    }
}
