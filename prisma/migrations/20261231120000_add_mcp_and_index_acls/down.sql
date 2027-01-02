DROP TABLE IF EXISTS "index_auth_group_access";
DROP TABLE IF EXISTS "index_user_access";
DROP TABLE IF EXISTS "index_access_policies";

ALTER TABLE "tool_auth_group_access" DROP COLUMN IF EXISTS "mcp_access";
ALTER TABLE "tool_user_access" DROP COLUMN IF EXISTS "mcp_access";
ALTER TABLE "tool_access_policies" DROP COLUMN IF EXISTS "default_mcp_access";
