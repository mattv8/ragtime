# MCP surfaces: `/mcp` BYOH vs `/mcp/<custom_route>`

Scope: MCP transport, route authentication, the bring-your-own-harness (BYOH)
workspace-development lane, and diagnosing "tool missing" reports from external
agents. Read this before recommending a connector URL or changing MCP auth.

Ragtime has three external-agent surfaces. Do not substitute one for another:

| Surface | Purpose | Identity | Tools |
|---|---|---|---|
| `/mcp` (default route) | BYOH workspace development, plus the general tool catalog for admitted users | Depends on default-route auth settings (see below) | General tools when admitted; workspace-development tools only when a development principal resolves |
| `/mcp/<route_path>` (custom route) | A curated general-tool catalog for one integration | The route's own auth method and optional allowed group | Only the route's selected tools; never workspace-development tools |
| `/agent/w/{token}` | External build briefs | Agent token acting as its creator | Manifest-advertised HTTP routes; see `external-agent-tasks.md` |

## `/mcp` BYOH is intentional

- BYOH deliberately uses the shared default `/mcp` endpoint. Setup callers
  (`ConnectYourAgentPanel`, `UserSpacePanel`) pass `${origin}/mcp` to the client
  guides. Never recommend a custom route as the fix for a BYOH connector.
  MCP OAuth tokens are bound to the resource path, so a `/mcp` grant does not
  work on `/mcp/<route>` anyway.
- `MCPTransportEndpoint` (`ragtime/mcp/routes.py`) resolves the caller.
  `_resolve_default_development_principal` is authoritative:
  - `rtdev_` credential: `workspace_development` lane. Bound to one workspace and
    its scopes; general tools are hidden.
  - Default-route auth `oauth2`, user in the allowed group: `oauth2`. General
    tools (narrowed by a matching default-route group filter, if any) plus
    workspace-development tools.
  - Default-route auth `oauth2`, user outside the allowed group: admitted as
    `oauth2_development` on `/mcp` only. Workspace-development tools only;
    general tools are neither listed nor callable.
  - Default-route auth `password`, `client_credentials`, or disabled: no
    development principal, so no workspace-development tools. BYOH OAuth setup
    needs default-route auth enabled with method `oauth2`.
- `general_tools_allowed` on `DevelopmentPrincipal` controls only the general
  catalog. Workspace authorization (membership role, credential scopes,
  workspace tool selection, and tool ACLs on the `workspace` surface) is
  checked independently on every development operation.
- When an `oauth2_development` user is supposed to have general tools, the fix is
  the default route's allowed group. That is an admin decision after confirming
  intent. Do not change group membership or route auth as an agent workaround
  for a BYOH user who only needs workspace resources.

## `/mcp/<custom_route>` is a curated catalog

- `MCPCustomRouteEndpoint` rejects `rtdev_` credentials with 401
  ("Workspace development credentials are accepted only on /mcp").
- An OAuth group mismatch on a custom route is a 401. There is no
  development-only fallback.
- Custom routes register handlers with `development_tools=False`; calling a
  `workspace_development*` name there returns `tool_not_available`.

## Diagnosing "the Odoo/SQL tool disappeared"

1. Establish the connector URL and identity before concluding a tool is
   disabled, unhealthy, or offline. MCP disabled returns 503 on every route.
2. A tool list of only `workspace_development*` names (see
   `_DEVELOPMENT_TOOL_NAMES` in `ragtime/mcp/server.py`) means the caller is in
   a development-only lane, not that general tools are broken. User principals
   without a credential binding (OAuth or session) also get
   `workspace_development_workspaces` and `workspace_development_create`;
   `rtdev_` credentials never do.
3. Check `mcp_request_logs.auth_method`. The values are whatever `_log_mcp`
   receives in `routes.py`, including `oauth2_development` and
   `workspace_development`; read the code rather than trusting a cached list.
4. Workspace tools require a workspace UUID. Setup supplies it in the
   verification prompt or copied instructions; user principals can list
   workspaces with `workspace_development_workspaces`.
5. If a selected tool is absent from `workspace_development_resources`, check
   in this order: the workspace tool selection (directly or via tool group);
   the tool is enabled and healthy; the caller's `workspace`-surface tool ACL is
   `read` or `read_write`; the workspace owner's tool access; and whether the
   canonical runtime tool builds (`_enrich_authorized_tool` drops failures).

## Selected tools inside BYOH

- Workspace-selected tools appear as resources:
  `workspace_development_context` -> `workspace_development_resources` ->
  `workspace_development_resource_contract`. They are not top-level MCP tools.
- `execute_component` has two lanes. `development_service.py` chooses the lane
  by tool type; the type sets live in `ragtime/userspace/service.py`:
  - Browser read-only lane (`_USPACE_EXEC_BROWSER_SUPPORTED_TOOL_TYPES`: SQL and
    HTTP API tools). Needs only `read` scope.
  - Server-direct lane (`_USPACE_DEVELOPMENT_SERVER_LANE_TOOL_TYPES`, currently
    `odoo_shell`) via `execute_component_from_development_server_lane`. Needs
    `exec` scope and workspace editor role, the same gate as `exec_start`. It
    adds no capability beyond the runtime bridge; it skips starting a runtime.
    Writes require tool `allow_write`, the workspace write opt-in, owner
    `read_write`, caller workspace-surface `read_write`, and `write` scope.
    Odoo "read" is best-effort validation of Python code, not a sandbox.
- Every execution lane caps a single call at the proxy-safe HTTP timeout
  (`get_http_proxy_safe_timeout_seconds`); the server-direct lane sets the
  Odoo tool's own timeout just below it so the shell process is terminated.
  Split long work into smaller calls. The runtime bridge does not raise the
  per-call limit.
- The server runtime bridge remains the path for app-embedded server code:
  start the runtime, run server code via `exec_start` that POSTs to
  `${RAGTIME_BRIDGE_URL}/execute-component` with the token read from
  `RAGTIME_BRIDGE_TOKEN_FILE` per request.
- Do not add a separate ACL to "block BYOH Odoo": the bridge grants the same
  callers the same access. The real controls are workspace tool selection,
  `workspace`-surface tool ACLs, workspace roles, and credential scopes.
- SSH uses the dedicated `ssh_execute` / `ssh_transfer` operations, not
  `execute_component`.
- Each resource contract's `execute_component.supported` and
  `execution_lanes.*.supported` fields state which lane applies. Read them
  before calling.

## Server instructions and route skills

- `/mcp` and its default-route group-filter servers compose MCP `instructions`
  per request. `ragtime/mcp/guide.py` holds the guide text and the composition.
  `_enable_default_route_instructions` in `ragtime/mcp/server.py` wraps
  `create_initialization_options`, so the text reflects the caller bound during
  `initialize`. The wrapper sets `instructions` on a copy of the options and
  keeps `listChanged` from `_enable_dynamic_tool_refresh`.
- Composition order on `/mcp`:
  1. The general guide, when the caller can use the general tools.
  2. The workspace guide, when the caller has a development principal and the
     server lists `workspace_development*` tools.
  3. Admin default-route skills, only for callers that can use the general tools.
- Default-route skills are a per-request snapshot, `RouteSkillSet`, in
  `ragtime/mcp/skills.py`. It holds the records and an `inline_always` flag.
  `default_route_skills_context()` in `ragtime/mcp/server.py` loads the cached
  records, computes the flag, and binds the snapshot with a ContextVar. `routes.py`
  enters it inside `mcp_request_context` on both default-route paths: the plain
  default route and the filtered route. The initialize wrapper reads the same
  snapshot.
- `inline_always` is True only when the snapshot has records, the caller can use
  the general tools, and `classification_required()` returns False for that
  caller. Any exception counts as False. When it is False, always-applied
  default-route skills appear as pointers in the instructions: the name, a
  description, the URI, and an instruction to load the skill before using the
  server's tools. Their content is never sent inline. Content leaves only through
  a `read_skill` call or `resources/read`. Both call `authorize_external_content`.
- Unbound callers (stdio, or any path without a bound snapshot) get no
  default-route skills on any surface: not in instructions, not in `read_skill`
  or `resources/list`, not in `resources/read`. The loader returns an empty
  `RouteSkillSet` in that case.
- Custom routes send only their `route_instructions`. They get no built-in
  guide and no default-route skills. Their always-applied content is inline
  without the `classification_required()` check. That is pre-existing behavior
  and out of scope here. Do not work around it in an agent or config; change it
  in code as its own change.
- `skill_catalog` in `ragtime/mcp/server.py` gates `read_skill`,
  `resources/list`, and `resources/read` with the same caller rules. A caller
  that cannot see a skill cannot list or read it.
- Default-route skills are `instruction_skills` rows with `default_route = true`
  and the reserved owner id `default` (`DEFAULT_ROUTE_OWNER_ID`). Their URI is
  `skill://routes/default/<name>/SKILL.md`.
- The owner CHECK and the partial unique index for default-route rows exist only
  in `prisma/migrations/20261124120000_add_default_route_instruction_skills/migration.sql`.
  `schema.prisma` cannot express them. A `prisma migrate dev` diff drops them, so
  never accept one for `instruction_skills`. Deploy with `prisma migrate deploy`.
- The default-route skill cache uses a generation counter. `notify_tools_changed()`
  clears the cache and increments the counter. A load keeps its result only if
  the counter is unchanged when the load finishes. A load that straddles an
  invalidation is not cached, though its own request still uses its result. A
  failed load is logged and returns no skills, and the failure is not cached.

## Tool skills and the linked pair on every route

- Tool skills are not route skills. Admin tool skills and built-in tool skills
  (`builtin:` ids, `ragtime/skills/builtin.py`) reach an MCP caller through the
  tool's description: `_build_tool_description` (`ragtime/mcp/tools.py`) appends
  `tool_skill_lines` (`ragtime/mcp/skills.py`). That applies on `/mcp`, on
  group-filtered routes and on custom routes alike, so a custom route with a
  SolidWorks tool still gets its skill list.
- Always-applied built-ins are always inlined. Admin always-applied tool skills
  are inlined while they total within `MCP_INLINE_SKILL_TEXT_LIMIT`; otherwise the
  description tells the agent to load them first.
- Linked pair: when a caller's tool set contains a SolidWorks tool that links a
  PDM tool, the PDM tool is not listed to that caller on any MCP route. Its
  `search_<name>` is not offered either. The SolidWorks tool carries the PDM
  tool's skills, and `read_skill` and `resources/read` still resolve their
  `skill://` URIs, because `visible_skills` registers them whether or not the PDM
  tool is listed. The rule uses the route's selected, enabled configs; PDM health
  does not change it. The PDM tool stays listed when the linked SolidWorks tool
  is not in the caller's set.
- Do not work around the rule in an agent or config. Giving a caller the
  standalone PDM tool means leaving the linked SolidWorks tool out of that
  caller's route selection; that is an admin decision.

## Skill proposals

- Eligibility: `propose_skill` is offered when the request carries a
  server-verified user identity and the caller can use the route's general tools,
  whichever credential established them. Examples: allowed-group OAuth; a valid
  OAuth token outside the group that passed the route password; a verified web
  session on the open default route. Ragtime knows the user; it does not check
  the auth lane.
- Never offered to `rtdev_`, `oauth2_development`, pure password,
  client-credential, unauthenticated, or stdio callers.
- Visibility: arguments show in the proposing conversation's tool activity,
  including for other members of a shared conversation, like any tool call.
  Proposed text is never served as a skill before an admin publishes it.
- Chat: offered only to an authenticated session user, from the
  `authenticated_actor` marker on the request's user context. Anonymous
  shared-chat visitors and `/v1/chat/completions` callers never get it. Chat
  subagents never get it, because the marker is not propagated to them.
- The rules live in `ragtime/skills/proposals.py`, and the database access in
  `ragtime/skills/proposal_repository.py`. The MCP handler
  (`ragtime/mcp/server.py`) and the chat tool (`ragtime/skills/chat_tool.py`) are
  thin callers. Keep rules out of them.
- `PROPOSE_SKILL_INPUT_SCHEMA` carries no length or pattern keywords and does not
  forbid extra properties. The MCP SDK validates against it first and echoes
  jsonschema messages, which quote input. `ProposeSkillInput` rejects limit
  breaches and unexpected fields with sanitized messages.
- Synthetic MCP definitions such as `ssh_transfer` are not proposal targets.
- Proposals live in `instruction_skill_proposals`. No reader of
  `instruction_skills` knows about them: not the chat prompt, MCP descriptions,
  `read_skill`, resources, export, duplication, or counts. Do not add a join.
- Storing a proposal refreshes no cache. Publishing calls `_refresh("tool")`,
  the same refresh an admin edit uses.
- Publish and reject exist only on the admin API, under
  `/indexes/tools/{tool_id}/skill-proposals/`. Publish runs in one transaction
  under a per-tool advisory lock: it reads the proposal and the tool's skills,
  validates, writes the skill, then marks the proposal published only if it is
  still pending. Reject is a conditional update that returns the updated row.
  Both return 409 when the proposal is no longer pending.
- Publishes serialize with each other per tool. Publish returns 409 when the
  target skill changed during the publish. Ordinary skill create and update are
  not serialized with publish.
- The list endpoint is paginated (`limit` 1..200, default 100; `offset`).
- The migration `20261209120000_add_instruction_skill_proposals` is hand-written.
  It must not touch `instruction_skills`, and a `prisma migrate dev` diff for
  that table is never accepted. Deploy with `prisma migrate deploy`.
