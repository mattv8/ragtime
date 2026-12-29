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
