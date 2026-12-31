-- MCP tool access and document index ACL tables. Idempotent: safe to re-run.

-- Tool MCP access (fail-closed: existing policies default MCP to deny).
ALTER TABLE "tool_access_policies"
    ADD COLUMN IF NOT EXISTS "default_mcp_access" "tool_access_level" NOT NULL DEFAULT 'deny';

ALTER TABLE "tool_user_access"
    ADD COLUMN IF NOT EXISTS "mcp_access" "tool_access_level";

ALTER TABLE "tool_auth_group_access"
    ADD COLUMN IF NOT EXISTS "mcp_access" "tool_access_level";

-- Document index ACLs (read-only levels: read_write is forbidden by CHECK).
CREATE TABLE IF NOT EXISTS "index_access_policies" (
    "id" TEXT PRIMARY KEY DEFAULT gen_random_uuid()::text,
    "index_metadata_id" TEXT NOT NULL,
    "default_chat_access" "tool_access_level" NOT NULL DEFAULT 'deny',
    "default_workspace_access" "tool_access_level" NOT NULL DEFAULT 'deny',
    "default_mcp_access" "tool_access_level" NOT NULL DEFAULT 'deny',
    "created_at" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS "index_user_access" (
    "id" TEXT PRIMARY KEY DEFAULT gen_random_uuid()::text,
    "policy_id" TEXT NOT NULL,
    "user_id" TEXT NOT NULL,
    "chat_access" "tool_access_level",
    "workspace_access" "tool_access_level",
    "mcp_access" "tool_access_level",
    "created_at" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS "index_auth_group_access" (
    "id" TEXT PRIMARY KEY DEFAULT gen_random_uuid()::text,
    "policy_id" TEXT NOT NULL,
    "auth_group_id" TEXT NOT NULL,
    "chat_access" "tool_access_level",
    "workspace_access" "tool_access_level",
    "mcp_access" "tool_access_level",
    "created_at" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE UNIQUE INDEX IF NOT EXISTS "index_access_policies_index_metadata_id_key"
    ON "index_access_policies" ("index_metadata_id");

CREATE UNIQUE INDEX IF NOT EXISTS "index_user_access_policy_id_user_id_key"
    ON "index_user_access" ("policy_id", "user_id");

CREATE INDEX IF NOT EXISTS "index_user_access_user_id_idx"
    ON "index_user_access" ("user_id");

CREATE UNIQUE INDEX IF NOT EXISTS "index_auth_group_access_policy_id_auth_group_id_key"
    ON "index_auth_group_access" ("policy_id", "auth_group_id");

CREATE INDEX IF NOT EXISTS "index_auth_group_access_auth_group_id_idx"
    ON "index_auth_group_access" ("auth_group_id");

ALTER TABLE "index_access_policies"
    DROP CONSTRAINT IF EXISTS "index_access_policies_index_metadata_id_fkey",
    ADD CONSTRAINT "index_access_policies_index_metadata_id_fkey"
        FOREIGN KEY ("index_metadata_id") REFERENCES "index_metadata" ("id") ON DELETE CASCADE ON UPDATE CASCADE;

ALTER TABLE "index_user_access"
    DROP CONSTRAINT IF EXISTS "index_user_access_policy_id_fkey",
    ADD CONSTRAINT "index_user_access_policy_id_fkey"
        FOREIGN KEY ("policy_id") REFERENCES "index_access_policies" ("id") ON DELETE CASCADE ON UPDATE CASCADE;

ALTER TABLE "index_user_access"
    DROP CONSTRAINT IF EXISTS "index_user_access_user_id_fkey",
    ADD CONSTRAINT "index_user_access_user_id_fkey"
        FOREIGN KEY ("user_id") REFERENCES "users" ("id") ON DELETE CASCADE ON UPDATE CASCADE;

ALTER TABLE "index_auth_group_access"
    DROP CONSTRAINT IF EXISTS "index_auth_group_access_policy_id_fkey",
    ADD CONSTRAINT "index_auth_group_access_policy_id_fkey"
        FOREIGN KEY ("policy_id") REFERENCES "index_access_policies" ("id") ON DELETE CASCADE ON UPDATE CASCADE;

ALTER TABLE "index_auth_group_access"
    DROP CONSTRAINT IF EXISTS "index_auth_group_access_auth_group_id_fkey",
    ADD CONSTRAINT "index_auth_group_access_auth_group_id_fkey"
        FOREIGN KEY ("auth_group_id") REFERENCES "auth_groups" ("id") ON DELETE CASCADE ON UPDATE CASCADE;

ALTER TABLE "index_access_policies"
    DROP CONSTRAINT IF EXISTS "index_access_policies_read_only_check",
    ADD CONSTRAINT "index_access_policies_read_only_check"
        CHECK ("default_chat_access" IN ('deny', 'read')
            AND "default_workspace_access" IN ('deny', 'read')
            AND "default_mcp_access" IN ('deny', 'read'));

ALTER TABLE "index_user_access"
    DROP CONSTRAINT IF EXISTS "index_user_access_read_only_check",
    ADD CONSTRAINT "index_user_access_read_only_check"
        CHECK (("chat_access" IS NULL OR "chat_access" IN ('deny', 'read'))
            AND ("workspace_access" IS NULL OR "workspace_access" IN ('deny', 'read'))
            AND ("mcp_access" IS NULL OR "mcp_access" IN ('deny', 'read')));

ALTER TABLE "index_auth_group_access"
    DROP CONSTRAINT IF EXISTS "index_auth_group_access_read_only_check",
    ADD CONSTRAINT "index_auth_group_access_read_only_check"
        CHECK (("chat_access" IS NULL OR "chat_access" IN ('deny', 'read'))
            AND ("workspace_access" IS NULL OR "workspace_access" IN ('deny', 'read'))
            AND ("mcp_access" IS NULL OR "mcp_access" IN ('deny', 'read')));

-- Backfill existing document indexes: keep Chat/Workspace RAG working, fail MCP closed.
INSERT INTO "index_access_policies" (id, index_metadata_id, default_chat_access, default_workspace_access, default_mcp_access)
SELECT gen_random_uuid()::text, im.id, 'read', 'read', 'deny'
FROM "index_metadata" im
WHERE NOT EXISTS (SELECT 1 FROM "index_access_policies" p WHERE p.index_metadata_id = im.id);
