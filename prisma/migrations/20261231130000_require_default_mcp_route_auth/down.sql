ALTER TABLE "app_settings" ADD COLUMN "mcp_default_route_auth" BOOLEAN NOT NULL DEFAULT true;
ALTER TABLE "app_settings" ALTER COLUMN "mcp_default_route_auth" SET DEFAULT false;
ALTER TABLE "app_settings" ALTER COLUMN "mcp_default_route_auth_method" SET DEFAULT 'password';
