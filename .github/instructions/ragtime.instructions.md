---
applyTo: '**'
---
## Big Picture

- FastAPI app in `ragtime/main.py` composes the OpenAI API (`/v1/*`), auth (`/auth/*`), indexer/admin UI (`/indexes/*` + `/`), and MCP (`/mcp*`), plus User Space, runtime, external-agent, SolidWorks, content-protection, instruction-skill, backup, webhook, and remote-client routers. Its `include_router` calls are the full list.
- Dev stack containers (`docker/docker-compose.dev.yml`): `ragtime-dev` (API + Vite + tool execution), `ragtime-db-dev` (Postgres+pgvector), `runtime-dev` (User Space runtime manager/worker), `runtime-s3-dev` (object-storage gateway), and `searxng-dev` (web search).
- Core startup sequence (`lifespan` in `ragtime/main.py`): connect DB -> `rag.initialize()` -> recover/cleanup index jobs -> start background chat tasks -> start MCP session manager. Health monitors, the resource governor, backups, and User Space services start around these steps; read `lifespan` for the exact order.
- Health/readiness is progressive: `/health` is `initializing` until core LLM/tool setup finishes; FAISS indexes can continue loading in background.
- CRITICAL: Always search first for existing code paths and import and reuse existing functions/components when implementing features or fixes; avoid copy-pasting or bypassing established patterns without strong justification. Always use DRY methodology.
- Domain notes in `.agents/` hold verified detail for one area each: MCP surfaces, User Space runtime, SQLite history, object storage, SolidWorks, PDM, external agent tasks, CI and release, switching the dev stack between worktrees, and UX review. Read the note that covers your change before editing that area.

## Data and Retrieval Architecture

- Persistence is Prisma (`ragtime/core/database.py`, schema in `prisma/schema.prisma`) using mapped snake_case tables.
- Upload/Git indexes support both backends:
  - `faiss`: files under `.data/indexes/<name>/`, loaded into memory at startup.
  - `pgvector`: embeddings in DB tables (`filesystem_embeddings`, etc.).
- Schema and PDM indexers are pgvector-only (`schema_embeddings`, `pdm_embeddings`).
- `ragtime/rag/components.py` rebuilds the agent when tools/indexes change; avoid bypassing this when changing retrieval/tool wiring.

## Tooling Pattern (Important)

- Static tools are auto-discovered from `ragtime/tools/` by `ragtime/tools/registry.py`.
- Discovery convention: module `my_tool.py` should export `my_tool_tool` (or `tool`) as a `StructuredTool`.
- Runtime tools come from DB `tool_configs` and are materialized in `ragtime/rag/components.py` (not just filesystem modules).
- Tool schemas must use Pydantic fields with descriptions (LLM-facing contract quality matters).
- The `solidworks` tool type is one `solidworks_<name>` wrapper served by `ragtime/solidworks/` and a Windows host program in `dotnet/`; read `.agents/solidworks.md` before changing either.

## Auth, MCP, and User Space

- Session auth uses `ragtime_session` cookie (JWT-backed); `get_session_token` also accepts `Authorization: Bearer`.
- Local admin usernames are stored with `local:` prefix to avoid LDAP collisions.
- MCP HTTP transport (`ragtime/mcp/routes.py`) supports default route plus dynamic custom routes and optional auth/group filters.
- MCP custom-route OAuth discovery must match the route's actual `auth_method`: `client_credentials` routes should serve route-scoped metadata, while `oauth2` routes must fall back to the app-level auth-code metadata in `ragtime/mcp/oauth.py`.
- E.g. Claude probes both route-form and path-form well-known MCP discovery URLs; when changing discovery behavior, keep compatibility routes in `ragtime/mcp/routes.py` aligned so custom routes do not regress.
- Keep app-level PKCE/auth-code handlers in `ragtime/main.py` (`/authorize`, `/token`, and the root well-known OAuth metadata routes) authoritative; MCP compatibility routes must coexist with them, not intercept or redefine them.
- RFC 9728 protected-resource metadata must list authorization-server issuer URLs in `authorization_servers`, not `.well-known` metadata document URLs.
- User Space is file-backed under `${INDEX_DATA_PATH}/_userspace/workspaces/*` with git-based snapshots (`ragtime/userspace/service.py`).

## Developer Workflow

- Preferred dev loop: VS Code task `Start Development Stack` (`docker/docker-compose.dev.yml`).
- The dev stack is shared between worktrees and serves one checkout at a time. Switch it only with `scripts/switch-dev-worktree.sh` (see `.agents/dev-worktree-switching.md`); do not assume it is running your branch.
- Dev URL: `http://localhost:8000` serves the API and Vite UI with hot reload (`DEBUG_MODE=true`). Inside the Ragtime container, FastAPI listens on `8000` and Vite defaults to `8001`.
- If `ragtime/frontend/package.json` changes, run `docker exec ragtime-dev sh -c "cd /ragtime/ragtime/frontend && npm ci"`.
- Documentation sync rule: the expanded `.env` template and `docker-compose.yml` blocks in `README.md` are checked against their source files by `.github/actions/sync-readme/action.yml` and `tests/check_readme_sync.sh`. When updating env or compose docs, edit the canonical source first and run `bash tests/check_readme_sync.sh --write` to refresh the README snippets.
- Prisma workflow after schema edits:
  - `docker exec ragtime-dev python -m prisma generate`
  - Use migrations for durable changes (`python -m prisma migrate dev` / `migrate deploy`), not ad-hoc DB edits.

## Prisma + Migration Gotchas

- Before creating a new migration, check `git status prisma/migrations/`; if an uncommitted migration already exists, append to it instead of creating another.
- For complex DDL or Prisma diff failures, use manual migration folders (`prisma/migrations/<timestamp>_name/migration.sql`) and verify with `docker exec ragtime-dev python -m prisma migrate deploy`.
- Keep migration SQL idempotent for pgvector environments (`IF NOT EXISTS`, safe enum updates, `DO $$ ... EXCEPTION WHEN duplicate_object`).
- In this repo, avoid relying on `db push` for production-like behavior; entrypoint and deploy paths are migration-first.

## Security + Secrets Nuance

- Secrets are encrypted in DB as `enc::...`; key is persisted at `.data/.encryption_key` and must be included in backups with `--include-secret`.
- High-impact encrypted fields include:
  - `app_settings` API keys/passwords
  - credential fields inside `tool_configs.connection_config`
  - MCP route auth passwords
  - stored git tokens in index records.
- Validators in `ragtime/core/security.py` are intentionally strict; adjust there (not in prompting) when tool behavior appears blocked.

## Retrieval/Embedding Compatibility

- Upload/Git can be `faiss` or `pgvector`; schema and PDM remain pgvector-only.
- Embedding provider/model changes can invalidate existing vector compatibility; respect embedding tracking fields in `app_settings` (`embedding_dimension`, `embedding_config_hash`) before reusing indexed data.
- If embedding config changes across existing indexes, prefer full re-index over partial patching.

## Project-Specific Guardrails

- Security validators are strict by design (`ragtime/core/security.py`): SQL read-only checks (including `LIMIT` expectations), Odoo write-op blocking, SSH command filtering.
- Secrets in DB are encrypted (`enc::`), key persisted at `.data/.encryption_key`; backups need `--include-secret` when secret portability matters.
- OAuth endpoints consumed by external MCP clients are strict about response shape: return RFC 6749 top-level JSON errors from `/token` via `JSONResponse`, not `HTTPException(detail={...})`, which FastAPI wraps as `{"detail": ...}`.
- With `allow_credentials=True`, `ALLOWED_ORIGINS` entries must be full origins including scheme (for example `https://ragtime.hammerton.com`), not bare hostnames.
- Keep async style and existing logging pattern (`get_logger` / `setup_logging`), and preserve mapped Prisma field naming conventions.
- Tests: pytest in `tests/` (see `testing.instructions.md`), Vitest files beside frontend sources, the SolidWorks host's xUnit tests in `dotnet/tests/`, and the storage service's Maven tests in `storage/`. `bash tests/run_all_tests.sh` runs the full local gate.
- House style: keep type hints and Pydantic `Field(description=...)` on LLM-facing schemas; avoid emojis in logs/UI text.
