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
