BEGIN;
-- Previously open servers need OAuth2 without activating dormant settings.
UPDATE "app_settings"
SET "mcp_default_route_auth_method" = 'oauth2',
    "mcp_default_route_password" = NULL,
    "mcp_default_route_client_id" = NULL,
    "mcp_default_route_allowed_group" = NULL
WHERE "mcp_default_route_auth" = false;
ALTER TABLE "app_settings" ALTER COLUMN "mcp_default_route_auth_method" SET DEFAULT 'oauth2';
ALTER TABLE "app_settings" DROP COLUMN IF EXISTS "mcp_default_route_auth";
COMMIT;
