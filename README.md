# Ragtime

<div align="center">
  <p>
    All your tools.<br />
    All your context.
  </p>
  <h1>In one place.</h1>
  <p><em>Self-hosted, OpenAI-compatible RAG API + MCP server that plugs local knowledge into existing LLM clients.</em></p>
</div>

<p align="center">
  <a href="https://github.com/mattv8/ragtime/actions/workflows/build-container.yml?query=branch%3Amain">
    <img src="https://github.com/mattv8/ragtime/actions/workflows/build-container.yml/badge.svg?branch=main" alt="Build" />
  </a>
  <a href="https://github.com/mattv8/ragtime/actions/workflows/build-container.yml?query=branch%3Amain+is%3Asuccess">
    <img src="https://img.shields.io/badge/Container-signed%20with%20Cosign-0a7cff" alt="Container Signed" />
  </a>
  <a href="https://github.com/mattv8/ragtime/actions/workflows/build-container.yml?query=branch%3Amain+is%3Asuccess">
    <img src="https://img.shields.io/badge/SBOM-SPDX%20artifact-4c1" alt="SBOM" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT" />
  </a>
</p>

<p align="center">
  <a href="CONTRIBUTING.md">Contributing Guide</a>
</p>

https://github.com/user-attachments/assets/be21f93e-edec-402e-a861-d6ea7d8f8a4d

## Table of Contents

- [Overview](#overview)
- [Ragtime Desktop](#ragtime-desktop)
- [Quick Start](#quick-start)
- [Post-Install Setup](#post-install-setup)
- [Concepts](#concepts)
- [Integrations](#integrations)
- [Operations](#operations)
- [Contributing](#contributing)
- [License](#license)

## Overview

What Ragtime provides and how the main pieces fit together.

### Features

- **Chat UI** built in, with tool visualization, interactive charts, DataTables, and sandboxed HTML components: no external client required
- **[Model providers](#model-providers)**: hosted APIs, subscription auth (OpenAI Codex, Claude Code), and local runtimes, all configurable in Settings
- **[Workspaces](#workspaces)** with live previews run in isolated runtime sessions; shared links use clean public URLs (`/{owner}/{slug}`), with optional password-protected full-page access
- **[MCP server](#model-context-protocol-mcp-integration)** (HTTP Streamable + stdio transports) exposing tools to Claude Desktop, VS Code Copilot, Cursor, and JetBrains IDEs with auth
- **OpenAI-compatible API** `/v1/chat/completions` endpoint with streaming: works with [OpenWebUI](#connecting-to-openwebui), Continue, and any OpenAI client
- **[Search](#creating-indexes)**: Match words, code symbols and part numbers, or include semantic matches using the built-in model or an external provider
- **[SolidWorks](#solidworks)**: agents read feature trees, sketches, dimensions, mates and mass properties from SolidWorks on a Windows machine, search a linked PDM vault, and, when an administrator allows it, change approved vault folders and run C# build scripts
- **[Tool security](#security)**: SQL injection prevention via allowlist patterns, LIMIT enforcement, Odoo code validation, optional write-ops flag

### Model Providers

Choose a chat model separately from [search and embeddings](#creating-indexes). New installations use local embeddings, so you don't need a chat provider or API key to index files. For external providers, Settings lists models by provider (for example, Anthropic API key vs Claude Code subscription) so you can tell which account pays for a request.

| Provider | Auth | Chat (LLM) | Embeddings |
|----------|------|:----------:|:----------:|
| **Built-in (local)** | None | - | Yes |
| **OpenAI** | API key | Yes | Yes |
| **OpenAI Codex** | ChatGPT subscription (OAuth device flow) | Yes | Existing configurations |
| **Anthropic** | API key | Yes | - |
| **Claude Code** | Claude Pro/Max subscription (CLI/OAuth) | Yes | - |
| **OpenRouter** | API key | Yes | Yes |
| **OpenAI-compatible** | API key, if required by the endpoint | Yes | Yes, when supported by the endpoint |
| **GitHub Copilot** | OAuth device flow or PAT | Yes | - |
| **Ollama** | Local (self-hosted) | Yes | Yes |
| **llama.cpp** | Local (self-hosted) | Yes | Yes |
| **LM Studio** | Local (self-hosted) | Yes | Yes |
| **oMLX** | Local (self-hosted) | Yes | Yes |

Subscription-backed providers (OpenAI Codex, Claude Code) authenticate from the Settings UI without an API key. Claude Code uses the Claude Code CLI subscription and discovers the full Claude model family your plan serves.

Claude Code chat requires CLI **2.1.290 or newer**. It uses your saved CLI login or `CLAUDE_CODE_OAUTH_TOKEN`, with Ragtime handling tool execution. Responses arrive as complete chunks rather than token-by-token. This transport supports text, not image attachments, and rejects tool schemas larger than 120,000 bytes. The legacy-CPU image retains an older CLI and does not support Claude Code chat; its other providers remain available.

The CLI login is stored in `/data/_claude_code` (set by `CLAUDE_CONFIG_DIR`), so it survives container updates as long as `/data` is a persistent, writable mount. After upgrading from an image that kept the login inside the container, sign in to Claude Code once more in Settings. To keep it elsewhere, set `CLAUDE_CONFIG_DIR` in the container environment to a dedicated directory on a persistent mount; `CLAUDE_SECURESTORAGE_CONFIG_DIR`, if set, takes precedence for the credentials file. Server backups and filesystem indexes leave this directory out. Ragtime refreshes the 8-hour access token in the background through the CLI, so idle periods do not require signing in again; you still need to sign in again if the login is revoked or its refresh token expires.

#### Connect an OpenAI-compatible service

**Security:** Public generic OpenAI API model endpoints receive prompts and tool results and can influence tool calls; use only providers you trust. Ragtime shows this notice to administrators when an OpenAI-compatible provider is configured, or when an Ollama, llama.cpp, LM Studio, or oMLX chat endpoint uses a public host.

In the model-provider settings, select **OpenAI-compatible**, enter the service's full API base URL and API key, then fetch its models. Include the API path in the URL (for example, `https://api.example.com/v1`); Ragtime preserves that path and does not add `/v1`. Chat discovery requires a compatible `/models` endpoint. This connection uses the Chat Completions API for chat, streaming, and tool calls. Model and endpoint support for tools can vary. Images use Ragtime's OCR path; this provider does not enable native image input or the Responses API.

For embeddings, select **OpenAI-compatible** under **Settings → Search & Embeddings**. Chat and embeddings share the generic connection's URL, key, and provider name, but use separate model selections. Fetch embedding models or enter an exact embedding model ID to probe it through `/embeddings`. Only models that return valid vectors are listed. A manually entered embedding model can be checked even when the service does not expose `/models`.

Use the optional **Provider Name** to label the connection in model pickers; leaving it blank uses **OpenAI-compatible**. This label does not change model IDs or request routing.

**Save LLM Configuration** enables the selected generic chat model in an existing Chat Models allowlist while preserving the other allowed models. Use **Chat Models** to manage the remaining selections.

Model lists do not always include token limits. Ragtime resolves each model's context and output limits from administrator overrides, then endpoint metadata, then an exact model match in an explicitly selected **models.dev catalog reference**. Choose a catalog reference only when it describes your service's limits; the same model can have different limits on different services. Missing values remain unknown. Before using a model with an unknown context limit, enter its documented context limit in the per-model settings. An unknown output limit does not become an invented provider maximum; Ragtime uses the configured response budget and the known context window.

If a successful model listing omits a deployment's model ID, enter that exact ID and its documented context limit to configure it manually. Ragtime keeps these entries separate from models the endpoint explicitly identifies as non-chat models.

The generic connection has its own API key and provider-scoped model IDs (`openai_compatible::model-id`). Changing its base URL clears the loaded key in the form so you can enter credentials for the new endpoint. Settings API updates also clear the previous key when the URL changes unless the update supplies a replacement. API keys use the same encrypted storage and administrator-only settings access as the other providers.

### Architecture

```mermaid
flowchart LR
  Tools["Tools<br/>(SQL, SSH, Odoo, SolidWorks)"] -->|tool runs + results| Ragtime
  Context["Knowledge Sources<br/>(FAISS, pgvector)"] -->|retrieved context| Ragtime
  LLM["LLM Provider<br/>(OpenAI, Anthropic, Ollama, llama.cpp, LM Studio)"] -->|LLM API| Ragtime

  subgraph Ragtime["Ragtime"]
    direction TB
    API["/v1/chat/completions"]
    MCP["/mcp"]
    UI["Web UI"]
  end

  Ragtime -->|chat responses| Clients["Clients<br/>(OpenWebUI, Claude, VS Code)"]
  Clients -->|chat queries| Ragtime

  style Ragtime fill:#1a365d,stroke:#3182ce,stroke-width:3px,color:#fff
```

## Ragtime Desktop

Open a [development build](CONTRIBUTING.md#build-ragtime-desktop) of **Ragtime** as your regular OS user. Unlock your system key store (Secret Service on Linux) because Ragtime needs it to open the local database and protect saved credentials. The app opens in **Chat**. You can skip the Docker setup below.

- **Search offline:** In **Indexer**, choose **Add a folder**. When the scan finishes, use **Search files**. The search model is bundled, so you don't need a chat provider or API key.
- **Chat:** On the **Connect a model** setup page, choose a provider and enter credentials or a local server address, or sign in for a subscription provider. Select **Show models**, choose a model and select **Connect**. Ragtime saves history locally, but your model provider receives messages, included file content and tool results.
- **Tools:** Select tools under **Tools for this chat**. PostgreSQL, MySQL, SQL Server, HTTPS, SSH and Odoo over SSH can contact remote hosts. For company tools, use **Settings → Connect to Ragtime** and a separate chat. Your company server receives the tool arguments.
- **Windows only:** CAD needs licensed SolidWorks and a standalone `.sldprt` outside the vault cache with no external references. For PDM, sign in to the vault in the PDM client first.

Under **Settings → Encrypted backup**, enter a password and select **Export backup**. Keep the password so you can restore provider settings, saved connections, local chats, branches and available attachments into a new, empty profile. Restart Ragtime after restoring. Backups exclude company and vault chats, pending tasks, access grants and folder indexes.

On Windows, Microsoft's WebView2 component sends diagnostic data to Microsoft. If it crashes, its report may contain parts of what was on screen, such as chat text. You can limit optional diagnostic data in Windows Settings under **Diagnostics & feedback**.

## Quick Start

### Prerequisites

- Docker and Docker Compose
- A `.env` file with your configuration

### Setup

1. **Create `.env`:**

   Copy [.env.example](.env.example) to [.env](.env).
  The expanded block below is CI-checked against [.env.example](.env.example), so future edits should go there instead of the README snippet:

   <details>
   <summary>Click to expand .env template</summary>

   ```bash
   # =============================================================================
   # Ragtime RAG API - Environment Configuration
   # =============================================================================
   # Copy this file to .env and fill in your values

   # -----------------------------------------------------------------------------
   # Database Configuration
   # -----------------------------------------------------------------------------
   # PostgreSQL password (used by both database container and ragtime)
   POSTGRES_PASSWORD=changeme

   # Development only: PostgreSQL on 127.0.0.1. Set this in the primary checkout.
   # RAGTIME_DEV_DB_PORT=15434

   # -----------------------------------------------------------------------------
   # Authentication Configuration
   # -----------------------------------------------------------------------------
   # Local admin account credentials
   LOCAL_ADMIN_USER=admin
   LOCAL_ADMIN_PASSWORD=changeme_admin

   # Optional comma-separated OAuth callback URLs to trust in addition to built-in
   # loopback/IDE callback handling.
   # OAUTH_TRUSTED_REDIRECT_URIS=https://example-1/oauth/callback,https://example-2/oauth/callback

   # -----------------------------------------------------------------------------
   # Server Configuration
   # -----------------------------------------------------------------------------
   # API port (default: 8000)
   PORT=8000

   # CORS allowed origins (comma-separated)
   # Leave empty to allow loopback-only origins.
   # Example: https://ragtime.example.com,https://chat.example.com
   ALLOWED_ORIGINS=

   # Canonical public Ragtime origin (scheme + host, no trailing slash), for example:
   # https://ragtime.example.com
   # Set it only when Ragtime sees a different origin than users do
   # (for example behind TLS termination) or public URLs must stay fixed.
   # EXTERNAL_BASE_URL=https://ragtime.example.com

   # Optional preview base-domain override for userspace subdomain previews.
   # Leave unset to derive preview hosts from the current Ragtime origin
   # (for example https://ragtime.example.com -> https://<workspace>.ragtime.example.com).
   # Set this when previews should use a separate wildcard host family such as
   # example-userspaces.com. Wildcard DNS/TLS must route *.example-userspaces.com
   # back to Ragtime.
   # USERSPACE_PREVIEW_BASE_DOMAIN=example-userspaces.com

   # -----------------------------------------------------------------------------
   # Security Configuration
   # -----------------------------------------------------------------------------
   # API Key for OpenAI-compatible endpoint authentication (strongly recommended
   # for non-local deployments)
   # Generate with: openssl rand -base64 32
   API_KEY=

   # Ragtime manages its own encryption key at /data/.encryption_key.
   # Keep that managed file recoverable through your data backups if you need to
   # restore encrypted API keys and connection passwords later.

   # Optional GitHub OAuth App client ID for GitHub Copilot device auth flow.
   # If not set, Ragtime falls back to the built-in default client id.
   # Create your own OAuth app to control consent screen branding (e.g., app name "Ragtime").
   # Note: this is the Client ID only (not the Client Secret).
   # GITHUB_COPILOT_CLIENT_ID=Ovxxxxxxxxxxxxxxxxxx

   # Optional OAuth apps for SharePoint/OneDrive and Google Drive userspace mounts.
   # Microsoft client ID/secret: https://portal.azure.com/#view/Microsoft_AAD_RegisteredApps/ApplicationsListBlade
   # Microsoft tenant ID: use the Azure Directory (tenant) ID or primary tenant domain for single-tenant app registrations.
   # Microsoft Graph delegated permissions for read/write mounts: offline_access, User.Read, Files.ReadWrite.All, Sites.ReadWrite.All. Admin consent may be required.
   # Google client ID/secret: https://console.cloud.google.com/apis/credentials
   # Google API library: enable Google Drive API (drive.googleapis.com) for the same project as the OAuth client.
   # Google OAuth consent screen scopes for read/write mounts: https://www.googleapis.com/auth/drive and https://www.googleapis.com/auth/userinfo.email
   # CLOUD_MOUNT_MICROSOFT_CLIENT_ID=
   # CLOUD_MOUNT_MICROSOFT_CLIENT_SECRET=
   # CLOUD_MOUNT_MICROSOFT_TENANT_ID=
   # CLOUD_MOUNT_GOOGLE_CLIENT_ID=
   # CLOUD_MOUNT_GOOGLE_CLIENT_SECRET=

   # HTTPS: Enable built-in TLS with self-signed certificate (auto-generated on first run)
   # To use your own certs, place them at ./data/ssl/server.crt and ./data/ssl/server.key
   # ENABLE_HTTPS=true

   # Set to true if behind an HTTPS reverse proxy (nginx, Caddy, Traefik)
   # This marks cookies as Secure. Auto-enabled when ENABLE_HTTPS=true.
   SESSION_COOKIE_SECURE=false

   # Trust forwarded headers only from named reverse-proxy peer IPs. The proxy must
   # remove client-supplied forwarded headers before adding its own. Never use *.
   # FORWARDED_ALLOW_IPS=127.0.0.1

   # -----------------------------------------------------------------------------
   # Runtime Configuration
   # -----------------------------------------------------------------------------

   # Base URL Ragtime uses for outbound calls to the runtime-manager API that
   # creates and controls userspace runtime sessions. In the default Docker setup,
   # this should stay pointed at the internal runtime service.
   # Set to blank/non-http to force local placeholder runtime mode.
   # RUNTIME_MANAGER_URL=http://runtime:8090

   # Internal Ragtime URL for User Space runtime workers.
   # Set only for remote/custom runtime networks where automatic discovery cannot reach Ragtime.
   # RUNTIME_BRIDGE_BASE_URL=http://ragtime:8000

   # Shared bearer token for Ragtime <-> runtime service calls. If unset, User
   # Space runtime features stay disabled and admins see a security warning in
   # the UI. Generate with: openssl rand -base64 32
   RUNTIME_AUTH_TOKEN=

   # Maximum concurrent runtime sessions in running/starting state (default: 12)
   # RUNTIME_MAX_SESSIONS=12

   # Optional override for concurrent workspace startup/bootstrap operations per
   # runtime worker. By default, the worker sizes this automatically from runtime
   # namespace isolation, CPU, memory, and session capacity.
   # RUNTIME_STARTUP_CONCURRENCY=

   # Chat web search uses the bundled internal SearXNG service by default.
   # Set TAVILY_API_KEY to use Tavily instead (get a key at https://app.tavily.com/home).
   # TAVILY_API_KEY=

   ############################################################
   # Developer Only - Typically do not modify below this line #
   ############################################################

   # Debug mode (enables verbose logging and hot-reload)
   DEBUG_MODE=false

   # Database URL (auto-configured by docker-compose, override for external DB)
   # DATABASE_URL=postgresql://ragtime:password@hostname:5432/ragtime
   ```

   </details>

2. **Edit `.env`** with your actual values.

3. **Create `docker-compose.yml`** if you want the standalone self-hosted compose setup shown below:

   <details>
   <summary>Click to expand docker-compose.yml</summary>

   ```yaml
   # =============================================================================
   # Ragtime - Self-Hosted Docker Compose
   # =============================================================================
   # For self-hosted deployment. See README.md for setup instructions.
   #
   # Usage:
   #   1. Create .env file with your configuration
   #   2. docker compose up -d
   #   3. Access at http://localhost:${PORT:-8000}

   services:
     # PostgreSQL database for Prisma persistence
     ragtime-db:
       image: pgvector/pgvector:pg18
       container_name: ragtime-db
       restart: unless-stopped
       environment:
         POSTGRES_USER: ragtime
         POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
         POSTGRES_DB: ragtime
       volumes:
         - ragtime-db-data:/var/lib/postgresql
       networks:
         - ragtime-network
       healthcheck:
         test: ["CMD-SHELL", "pg_isready -U ragtime -d ragtime"]
         interval: 10s
         timeout: 5s
         retries: 5

     searxng:
       image: ghcr.io/searxng/searxng:latest
       container_name: searxng
       restart: unless-stopped
       environment:
         SEARXNG_BASE_URL: http://searxng:8080/
         SEARXNG_SECRET: ${SEARXNG_SECRET:-ragtime-internal-searxng}
       configs:
         - source: searxng-settings
           target: /etc/searxng/settings.yml
       volumes:
         - searxng-cache:/var/cache/searxng
       networks:
         - ragtime-network
       healthcheck:
         test:
           [
             "CMD",
             "python",
             "-c",
             "import urllib.request; urllib.request.urlopen('http://localhost:8080/healthz', timeout=5).read()",
           ]
         interval: 30s
         timeout: 10s
         retries: 5
         start_period: 10s

     # Ragtime RAG API
     ragtime:
       # For older CPUs without X86_V2 support, use the legacy tag:
       # image: hub.docker.visnovsky.us/library/ragtime:legacy
       image: hub.docker.visnovsky.us/library/ragtime:main
       container_name: ragtime
       restart: unless-stopped
       ports:
         - "${PORT:-8000}:8000"
       env_file:
         - .env
       environment:
         # Database connection (uses container network)
         DATABASE_URL: postgresql://ragtime:${POSTGRES_PASSWORD}@ragtime-db:5432/ragtime
         # Recommended defaults
         DEBUG_MODE: "false"
         RUNTIME_MANAGER_URL: ${RUNTIME_MANAGER_URL:-http://runtime:8090}
         RUNTIME_BRIDGE_BASE_URL: ${RUNTIME_BRIDGE_BASE_URL:-}
         # Shared Ragtime <-> runtime token. If unset, User Space runtime features
         # stay disabled and admins see a security warning in the UI.
         RUNTIME_AUTH_TOKEN: ${RUNTIME_AUTH_TOKEN:-}
         OBJECT_STORAGE_ENDPOINT: ${OBJECT_STORAGE_ENDPOINT:-http://runtime-s3:9000}
         OBJECT_STORAGE_CONTROL_URL: ${OBJECT_STORAGE_CONTROL_URL:-http://runtime-s3:9001}
       volumes:
         # Data persistence (indexes, SSL certs, etc.)
         - ./data:/data
         - keystore:/run/ragtime-keystore
         # Optional: mount docker.sock only if you need Docker tool execution.
         # The Docker API can control the host even when the socket is mounted read-only.
         # - /var/run/docker.sock:/var/run/docker.sock:ro
         # Optional: host SMB/NFS shares. Bind the parent directory with rslave,
         # never the share mountpoint itself; a share that is down at boot then
         # cannot stop the container from starting. See README "Docker & Mounts".
         # - /mnt/shares:/mnt/shares:rslave
       security_opt:
         - no-new-privileges:true
       # Uncomment below if using SMB/NFS mounting inside container (consider mounting via docker volume instead)
       # privileged: true
       # cap_add:
       #   - SYS_ADMIN
       networks:
         - ragtime-network
       depends_on:
         ragtime-db:
           condition: service_healthy
         runtime:
           condition: service_healthy
         searxng:
           condition: service_healthy
       healthcheck:
         # Verify the API and both required runtime-s3 listeners after startup.
         test: ["CMD-SHELL", "if [ \"$${ENABLE_HTTPS:-false}\" = \"true\" ]; then curl -fsk --max-time 2 -o /dev/null https://localhost:8000/health; else curl -fs --max-time 2 -o /dev/null http://localhost:8000/health; fi && curl -fsS --max-time 2 -o /dev/null \"$${OBJECT_STORAGE_CONTROL_URL:-http://runtime-s3:9001}/health\" && curl -sS --max-time 2 -o /dev/null \"$${OBJECT_STORAGE_ENDPOINT:-http://runtime-s3:9000}\""]
         interval: 30s
         timeout: 10s
         retries: 3
         # Initial settings creation publishes the storage encryption key.
         start_period: 5m

     # Internal, persistent workspace S3 gateway. It waits for Ragtime's managed
     # encryption key and intentionally has no host-published ports.
     runtime-s3:
       image: hub.docker.visnovsky.us/library/ragtime-storage:main
       container_name: runtime-s3
       restart: unless-stopped
       volumes:
         - ./data/_userspace/_object_storage:/data/_userspace/_object_storage
         - keystore:/run/ragtime-keystore:ro
       networks:
         - ragtime-network
       depends_on:
         ragtime:
           # Start after Ragtime begins so it can publish the key; Ragtime health
           # checks this gateway's readiness, so waiting for healthy would cycle.
           condition: service_started
       healthcheck:
         # Make the image's control/S3 listener check explicit for Compose users.
         # A 403 from the unauthenticated S3 listener is a valid reachability result.
         test: ["CMD-SHELL", "curl -fsS --max-time 2 -o /dev/null \"http://localhost:$${STORAGE_CONTROL_PORT}/health\" && curl -sS --max-time 2 -o /dev/null \"http://localhost:$${S3_PORT}\""]
         interval: 30s
         timeout: 10s
         retries: 3
         # Allow Ragtime's key bootstrap and the gateway's startup wait.
         start_period: 5m

     runtime:
       image: hub.docker.visnovsky.us/library/runtime:main
       container_name: runtime
       restart: unless-stopped
       environment:
         PORT: "8090"
         RUNTIME_SERVICE_MODE: manager
         # Shared Ragtime <-> runtime token. If unset, User Space runtime features
         # stay disabled and admins see a security warning in the UI.
         RUNTIME_AUTH_TOKEN: ${RUNTIME_AUTH_TOKEN:-}
         RUNTIME_WORKER_BASE_URL: ${RUNTIME_WORKER_BASE_URL:-http://runtime:8090}
         RUNTIME_WORKSPACE_ROOT: ${RUNTIME_WORKSPACE_ROOT:-/data/_userspace}
         RUNTIME_MAX_SESSIONS: ${RUNTIME_MAX_SESSIONS:-12}
         RUNTIME_STARTUP_CONCURRENCY: ${RUNTIME_STARTUP_CONCURRENCY:-}
         RUNTIME_LEASE_TTL_SECONDS: ${RUNTIME_LEASE_TTL_SECONDS:-3600}
         RUNTIME_RECONCILE_INTERVAL_SECONDS: ${RUNTIME_RECONCILE_INTERVAL_SECONDS:-15}
       volumes:
         - ./data:/data
         # Optional: host SMB/NFS shares for User Space; same parent-bind pattern as ragtime.
         # - /mnt/shares:/mnt/shares:rslave
       security_opt:
         - no-new-privileges:true
       # Uncomment below to enable full runtime sandbox isolation when the host
       # permits mount and PID namespaces (otherwise runtime falls back to chroot).
       # privileged: true
       # cap_add:
       #   - SYS_ADMIN
       networks:
         - ragtime-network
       healthcheck:
         test: ["CMD", "curl", "-fs", "http://localhost:8090/health"]
         interval: 30s
         timeout: 10s
         retries: 3
         start_period: 5s

   networks:
     ragtime-network:
       driver: bridge

   configs:
     searxng-settings:
       content: |
         use_default_settings: true

         search:
           formats:
             - html
             - json

   volumes:
     ragtime-db-data:
     searxng-cache:
     keystore:
   ```

    > **Note:** Ragtime configuration variables are loaded from the `.env` file via `env_file`. The `ragtime.environment` section only overrides values that should use the internal container network.

    > **Runtime mode compatibility:** `pivot_root` with `CAP_SYS_ADMIN` is the preferred steady-state runtime mode. If the runtime starts without mount authority, Ragtime falls back to a `chroot` compatibility mode that mirrors workspace files into the sandbox. Switching an existing workspace fleet from chroot fallback to full isolation is supported, but should be treated as a one-time migration event. Transitioning between `chroot` and `pivot_root` can cause loss of snapshot history! It is recommended to take a full backup before transitioning.

   </details>

   Upgrading an existing deployment to the file-only bridge credential and
   keystore layout? Follow the [safe cutover guide](docker/bridge-credential-cutover.md).

   **SQLite history host requirement:** Workspace SQLite history capture requires
   Landlock ABI 3 or newer, enabled and accessible inside the Ragtime container.
   ABI 3 is available in upstream Linux 6.2 and newer; Linux 6.1 provides ABI 2.
   An unsupported host cannot capture SQLite history safely. Updating only the
   container image does not update the host kernel.

4. **Start the application:**
   ```bash
   docker compose up -d
   ```

   The database, searxng, and runtime start in parallel. Ragtime waits until all three are healthy, then publishes the encryption key needed by runtime-s3. Storage starts after Ragtime's container starts; Ragtime's healthcheck requires its API and both storage endpoints to respond. The detached `up -d` command starts this sequence in the background. Use `docker compose ps` to see each service's health as startup progresses.

5. **Access the application:**
   - Web UI: http://localhost:8000
   - API docs: http://localhost:8000/docs (available when `DEBUG_MODE=true`)

   Default credentials: `admin` / (set via `LOCAL_ADMIN_PASSWORD` in `.env`)

## Post-Install Setup

After the stack is running, configure the capabilities Ragtime will expose.

### Tool Configuration

<div align="center">
  <img src=".github/images/Screenshot 2026-02-28 131951.png" alt="Screenshot 2" height="360" />
</div>

Configure tools in the Ragtime web UI before connecting MCP clients. Enabled tools are available to chat; MCP exposure additionally applies heartbeat health filtering.

1. Open the web UI at http://localhost:8000 and log in with your admin account.
2. Navigate to the **Tools** tab.
3. Click **Add Tool** and select the tool type (PostgreSQL, Odoo, SSH, filesystem indexer, etc.).
4. Fill in connection details (hostnames, credentials, database names, paths) for each tool.
5. Use the built-in test button to verify each tool connection.

For Linux, macOS, or Windows shell access, add an **SSH Shell** or **Windows Remote** tool and use **Quick Connect** (direct SSH, outbound HTTPS tunnel, or offline installer) or a manual SSH configuration.

For SolidWorks on a Windows machine, see [SolidWorks](#solidworks).

Once the required tools are healthy, continue with [MCP Integration](#model-context-protocol-mcp-integration).

### Creating Indexes

On a new server, open **Settings → Search & Embeddings** to check the default for new indexes. For [Desktop folder search](#ragtime-desktop), use **Indexer** in the app.

- **Text, structure & semantic** (hybrid) combines words and identifiers with matches by meaning. The default **Built-in (local)** model, `bge-small-en-v1.5`, runs where Ragtime runs. It loads on first use, so **Idle** is normal before the first request.
- **Text & structure only** indexes and searches without loading an embedding model or calling an embedding provider. Use it for exact names, part numbers or code symbols, or to avoid the extra CPU and memory cost of embeddings.

Both modes respect the same access rules. Choosing text-only search doesn't grant access to another workspace, index or tool. On Desktop, authorize each folder with **Add a folder**. If access lapses, use **Select again** to restore it.

To use another model for hybrid search, select its **Embedding provider** and model, then choose **Save search and OCR settings**. That endpoint receives the text to embed (both indexed content and search queries). Check [OCR](#ocr-indexing), chat and source connections separately because they can still contact other services even with local or text-only search.

The server image includes the local model and tokenizer in `/opt/ragtime/models`. CPU inference doesn't require a GPU. If the runtime finds an accelerator, it checks the results and speed before using it, so a machine with a GPU may still show **Ready on CPU**. Check the device in **Search & Embeddings** after first use. See [Checking native search](CONTRIBUTING.md#checking-native-search) to measure performance on your hardware.

Open **Indexes** at http://localhost:8000 and choose a source. If the form offers **Search mode**, wait for the defaults to load. If they don't load, choose **Retry search settings** or explicitly select **Text & structure only**. Follow the indexing job and read any file warnings. Try a known identifier first, then a related phrase to check semantic matches.

| Source | [Vector store](#vector-store-abstraction) for hybrid search | Use case |
|--------|-----------------------|----------|
| **Upload** (zip/tar) | FAISS or pgvector | Static codebases, documentation snapshots |
| **Git Clone** | FAISS or pgvector | Repositories with optional private token auth |
| **Filesystem** | FAISS or pgvector | Live SMB/NFS shares, Docker volumes, local paths |
| **Schema** | pgvector | PostgreSQL/MSSQL/MySQL metadata (enable in [Tool Configuration](#tool-configuration)) |
| **PDM** | pgvector | Checked-in SolidWorks PDM metadata from SQL Server, including configurations and per-value origin versions |

**PDM deletions:** Incremental runs keep documents that have been deleted from the vault, even when the vault returns no documents. This applies to manual, scheduled and webhook refreshes. Only a manual full re-index removes missing documents from search results.

#### Upgrading or recovering an index

Changing the default doesn't convert existing indexes. An ordinary refresh keeps the index's search settings because vectors from different models aren't interchangeable, even when they have the same number of dimensions.

**Older Upload and Git indexes (FAISS or pgvector):** Semantic search needs a record of the provider and model used to build that particular index. Restoring the original settings only helps if Ragtime can verify them against the index's saved identity (including its endpoint and dimensions) or a matching configuration hash on that index. A placeholder model name, the vector size or the server's current settings alone aren't enough.

If Ragtime can't verify the model, it won't automatically re-embed the source. Older vector-only indexes also need a rebuild for text and structure search. Git history can still use fuzzy matching against the local log. To rebuild, choose **Text & structure only** or **Text, structure & semantic**. An external embedding provider may charge for processing the entire source again.

- **Git:** Save any source edits first. Under **Indexes**, choose **Edit → Change search settings**, select the mode and choose **Rebuild index**. **Pull & Re-index** alone keeps the current settings.
- **Upload:** You may need to upload the original source archive again. If the index shows **Recover**, choose it and supply the archive. After **Analyze Archive**, open **Indexing Configuration**, check **Change search settings**, choose the mode and select **Create Index**. A downloaded FAISS index isn't a source archive.

If a rebuild request times out or you lose the connection, check the indexing jobs before retrying. The server may already have queued the rebuild.

For failed or canceled **Filesystem**, **Schema** or **PDM** jobs, **Retry** keeps the saved search mode and repeats the original action (incremental refresh or full rebuild) only if Ragtime can verify it. If the job is too old to verify or the source or settings changed, start a new refresh to keep the current mode. To adopt new settings, choose **Change search settings → Rebuild index** on the saved tool. A full rebuild can incur embedding charges and removes missing PDM documents from the index.

If the built-in model is unavailable, hybrid search can still return text and structure matches. Check **Search & Embeddings** for the local model status and select **Retry**. If the model files are missing or damaged, restore the matching application image or installer, then refresh the index. Retrying the model alone doesn't re-index files. If an earlier folder refresh lost unchanged files, run a full re-index from the original source.

### SolidWorks

A **SolidWorks** tool lets AI agents read SolidWorks models on a Windows machine: open documents, configurations, the feature tree, sketches, dimensions, equations, custom and mass properties, and assembly components and mates. Results are JSON in SI units (meters, kilograms, radians). Ragtime reaches the machine over SSH and calls the SolidWorks agent, a small Ragtime program that runs in the Windows account's desktop session. A tool can also link a SolidWorks PDM vault, and an administrator can let AI agents change approved vault folders and run C# scripts that build models.

#### Requirements

- A 64-bit Windows machine with SolidWorks 2022 or later. The SolidWorks agent targets .NET Framework 4.8.
- The Windows account that uses SolidWorks, signed in to a desktop session. A disconnected Remote Desktop session is enough; a signed-out account is not.
- SSH access to that account, through **Quick Connect** or a manual SSH connection.
- For PDM vault access: a **SolidWorks PDM** tool that indexes the vault database (see [Creating Indexes](#creating-indexes)), and on the machine the SOLIDWORKS PDM client with a local view of that vault. The SolidWorks agent uses the view's automatic login for that Windows account; Ragtime stores no PDM user credentials.

#### Set up the SolidWorks tool

1. In **Tools**, click **Add Tool** and select **SolidWorks**.
2. In **Configure Connection**, choose **Quick Connect** and run the installation command on the Windows machine as the account that uses SolidWorks, or enter an existing SSH connection manually.
3. In the **SolidWorks** step, click **Install agent**. Ragtime uploads the agent package, verifies its SHA-256 hash, installs it in `%LOCALAPPDATA%\RagtimeSolidWorks\host` (the folder keeps its old name) for that account only, and registers a logon task that starts it. Wait until the **SolidWorks agent** panel shows **Running**. If the automatic install fails, follow **Install manually instead**.
4. In the same **SolidWorks** step, set the [options](#solidworks-options) and turn on **Allow scripts** if agents should run C# scripts ([Scripts](#scripts)).
5. Click **Test Connection** in the **SolidWorks** step.
6. In **SolidWorks PDM**, optionally link a [PDM vault](#pdm-vault-access) and check the machine's vault view and user. To let agents change vault files, set **Allow changes** and approve the folders they can use.
7. Complete the remaining steps and save in **Review & Save**. To create a [sandbox folder](#sandbox-folder), reopen the saved tool and go to **SolidWorks PDM**. If you're editing an enabled tool, you can also save a new vault link by going back to **SolidWorks** and clicking **Test Connection**.

When the Ragtime image includes a newer agent version than the installed one, Ragtime updates the agent by itself once it is idle: no request is running, none has run for five minutes, and no document is open in a SolidWorks instance the agent started. The **Keep the agent up to date** switch on the tool (on by default) turns this off. **Update agent** in the agent panel updates at once. Either way, the update closes the SolidWorks instances the agent started. A failed update restores the previous version and is retried later. Ragtime never installs an older agent. While the agent is running, **Uninstall agent** stops it, removes its logon task and deletes the agent folder; logs, the work folder and PDM check-out records under `%LOCALAPPDATA%\RagtimeSolidWorks` remain. Deleting the tool does not uninstall the agent, so uninstall it first if you want it removed from the machine.

#### SolidWorks options

| Option | Values | Default |
|--------|--------|---------|
| **Instance mode** | **Background instance**: the agent starts its own hidden SolidWorks and closes it when idle; suited to a shared or unattended machine. **Attach to open SolidWorks**: uses the session the user already has open. AI agents can read only documents that are already open, and the SolidWorks agent never closes or kills that SolidWorks. | Background instance |
| **Version** | Any installed version (the newest found), or a pinned release year | Any installed version |
| **Max instances** | 1–4 background SolidWorks processes at once. Each uses memory and may use a license seat. | 1 |
| **Timeout** | 15–3,600 seconds per call. Calls over about 120 seconds may be cut off by the web proxy. | 100 seconds |
| **Close idle after** | 1–1,440 minutes without a call, for background instances. The next call starts a new instance in about 10 seconds. | 15 minutes |
| **Allow scripts** | On or off ([Scripts](#scripts)) | Off |
| **Allow changes** | On or off; needs a linked PDM tool and approved folders ([PDM vault access](#pdm-vault-access)). A [sandbox folder](#sandbox-folder) approves a folder and turns this on in one step | Off |

#### Agent operations

Each SolidWorks tool is one AI-agent tool, `solidworks_{tool}`, called with an `operation`, its `arguments` and an optional `timeout`. AI agents call `guide` for the guidance topics and `describe` for the operations the installed SolidWorks agent supports.

| Operations | Purpose | Requires |
|------------|---------|----------|
| `guide`, `describe`, `status` | Guidance topics, the operation list with argument schemas, SolidWorks agent and instance state | - |
| `documents.list`, `document.open`, `document.close` | List open documents; open a local `.sldprt`, `.sldasm` or `.slddrw` file read-only, reporting its `load_warnings` and `missing_references`; close a document the SolidWorks agent opened | `document.open` and `document.close`: background mode |
| `document.copy` | Copy an open document and its references into a new folder under the work folder's `copies` folder. The source is never saved or renamed (see **Copies** below the table) | An open document. The repair routine also needs `document.open`, so background mode |
| `model.summary`, `configurations.list`, `features.list`, `feature.get`, `sketch.get`, `dimensions.list`, `equations.list`, `properties.get`, `mass_properties.get` | Read model data | - |
| `components.list`, `mates.list` | Read assembly structure. `only_problems: true` returns only the broken items: components whose file is missing, and mates with an error, a warning or an unresolved entity. A mate's `error` gives the SolidWorks error name and its meaning, and `whats_wrong` gives the feature's message | An assembly |
| `model.preview`, `model.export` | Render a PNG of the model; export it as STEP, STL, 3MF, GLB or the native SolidWorks file. Neither saves the document | An open document (attach mode) or `document.open` (background mode) |
| `pdm.search`, `pdm.lookup` | Search the linked PDM tool's index; look up indexed documents by ID, file name or part number, with filters and paging ([lookup](#pdm-vault-access)) | A linked PDM tool |
| `pdm.status`, `pdm.folder.list`, `pdm.file.info`, `pdm.variables.get`, `pdm.file.get_latest` | Read live vault state and data cards; copy the latest version of a file, and its references, to the local view | A linked PDM tool and the PDM client, except for `pdm.status` |
| `pdm.folder.create`, `pdm.file.add`, `pdm.file.checkout`, `pdm.file.undo_checkout`, `pdm.file.checkin`, `pdm.variables.set` | Change files in approved vault folders | **Allow changes** and approved folders |
| `script.run` | Compile and run a C# 5 script against SolidWorks | **Allow scripts** |

A refused call says what to change and what still works: its `error.details` holds the `setting`, an `admin_action` and `still_available`. The refusals tied to a setting are `write_not_allowed` (**Allow changes**), `pdm_folder_not_approved` (no approved folder) and `scripts_not_allowed` (**Allow scripts**).

**Copies.** `document.copy` writes its folder under the work folder's `copies` folder. The agent deletes copy folders older than 7 days when it starts and once an hour, and keeps a folder that holds a document open in an instance it started. A copy is refused above 2 GiB, when the `copies` folder would exceed 10 GiB, or when less than 5 GiB would stay free on the volume.

#### Built-in skills

Ragtime ships SolidWorks skills with the code: how to find a model, repair an assembly, write scripts, and more. Their text is the same as the guide topics that `guide` returns, and agents receive them through the same channels as admin skills ([Agent guidance and instruction skills](#agent-guidance-and-instruction-skills)). Admins see them in the tool's **Skills** dialog under **Built in**, marked **Active** or **Not active** with the reason. They are not stored in the database, so exports, copies and skill counts leave them out.

- **Essentials** always applies, and its text is part of the tool description.
- **Scripts** needs **Allow scripts**, and **PDM** needs a linked PDM tool. Without them, those skills are not active.
- To replace a built-in skill, add an admin skill with the same name. The built-in stays replaced while that skill exists, enabled or disabled. To turn a built-in off, add a disabled skill with its name.

#### PDM vault access

A SolidWorks tool can link one **SolidWorks PDM** tool. The link gives agents two kinds of vault access, each with its own identity:

- **Search index (SQL).** `pdm.search` and `pdm.lookup` read the PDM tool's index in Ragtime: file names, part numbers, data-card values, configurations, folders and assembly BOMs of checked-in files. Agents use it to find similar models before they build or change one. The PDM tool reads the vault database for the index with its own SQL Server login; a read-only login is enough, and vault access never uses it. The index is a snapshot and can lag the vault.
- **Vault access (PDM client).** Every other `pdm.*` operation runs on the Windows machine through the SOLIDWORKS PDM client, as the PDM user logged in to the vault view there. This is the only PDM user the tool works as: it needs read rights, and with **Allow changes** on, rights to add files and check out in the approved folders. Ragtime uses the PDM tool's database name as the vault name, so the machine needs a vault view with that name.

The **SolidWorks PDM** step shows both: the linked PDM tool with its index state, and the machine's PDM client, vault view and logged-in user. When the SolidWorks agent is running, the wizard also checks that user's rights: read access to the vault, and add and check-out rights in each approved folder. Folder rights do not include workflow-state permissions, so a file's state can still refuse a check-out or check-in.

Everyone who can use the SolidWorks tool can search the linked vault, whatever the PDM tool's own access settings. A PDM tool set up from the SolidWorks PDM step starts with chat and workspace access denied. Deleting or disabling the linked PDM tool turns off the SolidWorks tool's vault access.

When a caller can use a SolidWorks tool that links a PDM tool, the PDM tool is not listed to that caller, in chat or over MCP, and its `search_{tool}` and `lookup_{tool}` tools are not offered. The SolidWorks tool carries the PDM tool's description and skills instead, and its `pdm.search` and `pdm.lookup` operations cover the same index. Callers who cannot use the SolidWorks tool still see the PDM tool.

**Lookup and search.** `pdm.lookup` takes `document_id`, `filename` or `part_number` (at least one), with optional `configuration`, `document_type` (`SLDPRT`, `SLDASM` or `SLDDRW`), `limit` (1–25, default 10), `offset` (0–1,000) and `detail` (`summary`, the default, or `full`). Results rank an exact file name first (with or without the extension), then names that start with the term, then other CAD files, then the rest. Each item has `matched_on` (`filename`, `part_number`, `properties` or `document_id`). `next_offset` is the offset of the next page, or null on the last page. `pdm.search` with a single word that contains a digit, such as a part number, returns up to five file-name matches first (`match: "filename"`), then semantic matches (`match: "semantic"`).

**Allow changes** is off by default. When it is on, agents can create folders, add files, check out, set data-card values, check in and undo their own check-outs, only inside the approved folders. Type vault-relative paths such as `\Projects\Fixtures`, or pick folders in the wizard's vault browser. Each approved folder includes its subfolders; up to 25 are allowed. Paths must use plain ASCII characters, and the vault root itself cannot be approved.

The `pdm.*` operations follow these rules whatever the settings:

- They never delete, rename or move files, and never change workflow state.
- They check in, change or undo only files the tool checked out or added itself, within 24 hours.
- Get latest never overwrites a local file that is checked out on the machine, not tracked by PDM, or changed since PDM wrote it.
- Ragtime starts each check-in comment with the tool name and the Ragtime user.

Scripts are not bound by these rules; see [Scripts](#scripts).

#### Sandbox folder

To let agents change vault files without approving a folder that already exists, an admin can create a sandbox folder once the PDM link is saved. In the **SolidWorks PDM** step, choose **Create sandbox folder…**, pick the parent folder in the vault browser and enter a folder name. The default is **Ragtime Sandbox**; a name may use letters, digits, spaces, dots, hyphens and underscores, up to 64 characters, and must not end in a dot or a space. **Create folder** creates the folder in the vault through the SolidWorks agent, approves it and turns on **Allow changes**, in one step. It does not change **Allow scripts**.

- The PDM user on the machine needs read, add-folder, add-file and check-out rights on the parent folder. Otherwise nothing is created, and the form names the missing rights.
- A name that already exists in the parent folder is refused, and so is a folder that contains an approved folder. A folder inside an approved folder is created without changing the approved list.
- Ragtime never deletes vault folders. A PDM administrator removes a sandbox folder when it is no longer needed.

#### Previews and exports

`model.preview` renders a PNG of the model, and `model.export` saves it as STEP, STL, 3MF, GLB or the native SolidWorks file (an assembly comes as a zip with its referenced files). In Ragtime chat, a preview appears as a card with a 3D view and a download link; MCP clients get the preview image and a link to the file. Exported files are kept for 7 days and capped at 100 MB each. Downloads and the 3D view need Ragtime sign-in, and the chat model sees the latest preview.

#### Scripts

With **Allow scripts** on, AI agents can call `script.run` to compile and run a C# 5 script against SolidWorks in a separate worker process on the machine. AI agents use scripts to create or change models, save them in the SolidWorks agent's work folder, then add and check them in with the PDM operations. With **Allow scripts** off, `script.run` is refused with `scripts_not_allowed`, and the built-in skills that need scripts are not active.

Scripts are not sandboxed: they run as the Windows account, with its file, network and PDM rights. In attach mode they act on the user's open SolidWorks session. Content protection reviews each script before it runs when its coverage rules include the tool; with content protection off, scripts run without review. A run is limited to the tool's timeout or 600 seconds, whichever is lower, and a script that times out may already have changed open documents.

#### SolidWorks agent troubleshooting

| Agent panel shows | Meaning and action |
|------------|--------------------|
| **Installer missing** | This Ragtime image has no SolidWorks agent package. Update or rebuild Ragtime with the package (see [dotnet/README.md](dotnet/README.md)). |
| **Waiting for desktop session** | The agent is installed, but the account has no desktop session. Sign in to the machine as that account. Ragtime checks again every 10 seconds for about five minutes; after that, choose **Check again**. |
| **Not running** | The account is signed in, but the agent did not answer. Choose **Reinstall agent** to register and start its logon task again. The agent log is `%LOCALAPPDATA%\RagtimeSolidWorks\logs\host.log` on the machine (the file keeps its old name). |
| **Unreachable** | Ragtime cannot reach the machine over SSH. Verify the target SSH port and account, confirm direct connectivity or that the outbound HTTPS tunnel service is running, and re-pair if the host key changed. |
| **Automatic update failed** (agent panel); **Agent update failed** badge on the tool card | The last update did not finish, and the previous agent was restored. Ragtime retries later; choose **Update agent** to try now. |

### Preview DNS Setup (Reverse Proxy Deployments)

This step configures the wildcard DNS and proxy routing required for workspace live previews (see [Workspaces](#workspaces) for conceptual details).

1. **Choose a preview base domain:** Ragtime defaults to prepending the workspace name to its public origin (e.g., `https://ragtime.example.com` -> `https://<workspace>.ragtime.example.com`). To use a separate wildcard domain, set `USERSPACE_PREVIEW_BASE_DOMAIN=example-userspaces.com`.
2. **Add a wildcard DNS record** for the chosen domain pointing to your Ragtime entrypoint.
3. **Configure your reverse proxy** to route these wildcard requests to Ragtime and ensure TLS certificates cover them.
4. **Update `.env`** (only if needed):

```bash
EXTERNAL_BASE_URL=https://ragtime.example.com
USERSPACE_PREVIEW_BASE_DOMAIN=example-userspaces.com
```

**Notes:**
- Set `EXTERNAL_BASE_URL` only if Ragtime sees a different origin than users do (e.g., behind TLS termination), or to pin public URLs to a canonical host.
- Keep `SESSION_COOKIE_SECURE=true` when traffic is HTTPS at the edge.
- Forward `Host` and `X-Forwarded-Proto` headers through the proxy.
- In local development (`DEBUG_MODE=true`), previews automatically use `userspace-preview.lvh.me`.

## Concepts

Core concepts that affect how Ragtime is deployed and used.

### Workspaces

**Workspaces** combine files, conversations, selected infrastructure tools, and an isolated runtime preview session in one agentic sandbox. They are Replit-like, but wired into Ragtime's tools and indexed context so agents can work against live systems.

- Public sharing uses direct routes (`/{owner}/{slug}` and `/shared/{token}`) which launch shared previews.
- Password-protected shares are handled server-side with a full-page prompt.
- When the runtime lacks `CAP_SYS_ADMIN`, previews run in a `chroot` compatibility mode instead of full `pivot_root` isolation. Transitioning between `chroot` and `pivot_root` can cause loss of snapshot history! It is recommended to take a full backup before transitioning.

#### Agent Collaboration

Workspace owners and admins can open **Share Workspace > Agent Collaboration**, enable agent access, and copy the generated instructions into Claude Cowork, Codex, ChatGPT, or another compatible agent to collaborate on the workspace.

#### Use Your Own Coding Agent

Ragtime can provide the workspace control plane while an external agent harness (Claude Desktop, Codex, OpenCode, etc.) supplies reasoning.

For hosted clients such as Claude Cowork, connect through the shared OAuth-protected `/mcp` route and sign in with your Ragtime account. A configured default group gates general MCP tools; other signed-in users can still use workspace-development tools only in workspaces their existing roles authorize.

##### Connect an account agent before your first workspace

In **User Space**, select **Connect account agent**. The same control is available in the empty state before you create a workspace and in the toolbar when a workspace is active. Choose the client-specific OAuth tab: **Claude Cowork / Desktop**, **ChatGPT**, or **OpenCode V2**. Complete sign-in with your Ragtime account. Connecting an account agent does not create a workspace or disclose a workspace credential.

After OAuth sign-in, a verified user can call `workspace_development_workspaces` to list only the workspaces they already belong to. The response includes each workspace name, full ID, current role, and a ready-to-use `workspace_development_context` call. Search can match an authorized name or description, or an exact full ID; shortened IDs are not resolved.

For a read-only check, use this prompt with the connected agent:

> Call `workspace_development_workspaces` to list workspaces I can access. Report their names and full IDs. Do not create a workspace, change files, or run commands.

Create a workspace only after the user explicitly asks. `workspace_development_create` requires a `name` and an `idempotency_key`; use the same key when retrying the same request. For example, a user-requested sandbox can be created with:

```json
{
  "name": "Example sandbox",
  "description": "A user-requested workspace",
  "idempotency_key": "create-example-sandbox-001"
}
```

Its completed response contains the full workspace ID and the next `workspace_development_context` call. A replay with the same key and unchanged request returns the original result with `replayed: true`. If creation returns `pending` or `interrupted` with `outcome: "unconfirmed"`, retry that exact key rather than creating another workspace with a new key. A failed request replays its safe failure, and a completed workspace that is no longer available is not recreated.

Account discovery and creation require a verified user OAuth identity; workspace development credentials cannot list account workspaces or create one. Use a workspace credential only after selecting an authorized workspace. Credential scopes limit it to the selected workspace: choose **Read only** (`read`), **Read / Write** (`read`, `write`), or **Read / Write / Execute** (`read`, `write`, `exec`). The default is all three scopes. Credentials can have **No expiration** (the default), or expire after 7, 30, or 90 days, or one year. Rotate or revoke a workspace credential when needed, but rotation does not repair or replace an OAuth account grant.

Workspace credentials and native setup profiles remain supported for **OpenCode**, **Claude Code**, and **Codex**. The account OAuth flow is separate from those profiles and from legacy supported client configuration.

##### Guidance, environment metadata, and runtime observation

External agents can read seven canonical guidance topics: **Workspace workflow**, **Workspace runtime**, **Live data**, **Persistence**, **Identity**, **User Space UI**, and **Storage**. Read **Workspace workflow** for safe file work and **Workspace runtime** before runtime, preview, or application architecture work. The native profiles package the same canonical guidance; clients without native skill support can retrieve it through bounded MCP readers.

Account OAuth users can download the optional skills-only ZIP from **Connect your account agent > Ragtime skills for CLI agents**. Select OpenCode, Claude Code, or Codex and follow the install instructions for that client. The ZIP contains no MCP configuration or credentials. Workspace credential profiles still install project-level skills. Check the effective installed skill revision against `skills_revision` in workspace context, especially if project-level skills override a user-level copy.

For a smaller context response, call `workspace_development_context` with `compact: true`. Its operation index links you to the same contract reader; the `workspace_development` description also shows short argument signatures. Use `workspace_development_contract` for nested fields, required values, and limits.

Environment guidance and facts intentionally omit values. `has_value` only reports whether an environment variable is set or missing; it never reveals the value.

BYOH context and runtime status use a non-recovering runtime observation. Treat `observation` as current provider-read evidence: it can be `observed`, `not_found`, `unavailable`, or `not_applicable`, with nullable liveness and a warning where applicable. `recorded_last_heartbeat_at`, `recorded_idle_expires_at`, and `recorded_ttl_expires_at` are recorded session metadata, not current liveness proof. Observation does not start, stop, restart, or preview-probe a runtime, and it does not update session or heartbeat records. The runtime manager can still perform its existing lease renewal and expiry maintenance during its own GET handling. `context` is observational and unpinned: it does not fence the file operations that follow, so use `files_manifest` for write base hashes.

If a file operation returns `runtime_session_stale`, the recorded runtime no longer resolves. Ragtime does not switch to the saved tree, which may lack recent worker edits. An editor with `exec` scope can explicitly call `runtime_start`; after recovery, refresh context and re-read the files you intend to change. Do not automatically replay an unconfirmed mutation or command.

Other recovery codes are additive to the existing responses. `file_authority_changed` (HTTP 409) means a file operation pinned to a workspace authority saw its runtime row or mount set change; refresh with `files_manifest` (MCP `next_operation`) before writing again. `exec_job_not_found` (404) means the runtime does not know the job ID; it is not a reason to restart the runtime. `workspace_busy` (503) means a saved-tree lock was not acquired within about ten seconds; retry later. `already_exists` (409) means a create-only write found an existing file; re-read it before choosing another path or base hash. `path_alias` and `path_overlap` reject only the affected changes, not the whole batch: a change that names one file through two spellings, or places a file and one of its descendants in the same batch, is rejected; resubmit it with one spelling per path and no overlap. `https_required` (403) is explained in [Transport, transfer, and coordination limits](#transport-transfer-and-coordination-limits).

**Chat** and **User Space AI generation** are independently controlled:

- **Settings > Chat > Enable chat**: Default for Chat UI generation (titles, responses, background inference). Default: on. Administrators can set each user's Chat policy in **Users > User policies** to use the default, enable it, or disable it. An enabled user override works even when the global default is off.
- **Settings > User Space > Enable User Space AI generation**: Default for workspace generation and build tasks. Default: on. Administrators can set each user's User Space policy in **Users > User policies** to use the default, enable it, or disable it. An enabled user override works even when the global default is off.
- **Administrator self-management**: Administrators can manage their own Chat and User Space generation overrides through **Users > User policies**. Existing enabled overrides become active immediately after this behavior is deployed, including when the corresponding global default is off.
- **External API** (`/v1/chat/completions`): Always available independently of both switches. All existing auth, content-protection policies, and credential restrictions remain in place.
- **External harness scope**: When User Space AI generation is off, Ragtime does not generate workspace content or handle build tasks; however, file access, runtime execution, index retrieval, and provider-backed embeddings for indexing remain available to the harness and external tools.

##### Connect a coding agent

1. Enable MCP in **Settings** when using the MCP connection.
2. After selecting a workspace, as a workspace owner or admin, open **Share Workspace > Coding Agent Setup**, name and create a development credential, then click **Copy Instructions**. Rotate an existing credential if its original token is no longer available.
3. Paste the instructions into your trusted external agent. It authenticates to the bootstrap API, selects its client profile, downloads and verifies the required files, and merges the local configuration while preserving user rules and provider settings.
4. Start a new client session if requested. The agent verifies its MCP connection and retrieves the workspace context before working.

Profiles are provided for **OpenCode**, **Claude Code**, and **Codex**. The manifest supplies exact destinations, checksums, merge instructions, and the workspace-specific credential environment variable. Credentials belong in a private launch environment or secret store, outside project files and version control.

A short rules file stays in the client's instruction context. Native skills carry the detailed platform guidance, while MCP provides fresh workspace facts and authorized tool contracts. Clients without native skill support can retrieve that guidance through bounded MCP readers.

Refresh live context as workspace state changes. Reinstall downloaded assets when their manifest revision changes. Paged readers use each target document's SHA-256 and returned byte offset; the overall `context_revision` is a change indicator, not a document hash.

##### Development API

The copied setup instructions point to `GET /indexes/userspace/development/workspaces/{workspace_id}/bootstrap`. Its authenticated manifest advertises the asset download URLs and client profiles. Tokens are supplied through an `Authorization: Bearer` header and are never embedded in downloaded configuration files.

The `/mcp` connection exposes compact context, resource discovery, paged instructions/contracts, and development operations. The existing full HTTP `/context` and `/operations` endpoints under the same workspace prefix remain available for downloads and programmatic clients. Credential creation, rotation, and revocation require an owner/admin session; development credentials authorize only their scoped workspace-development HTTP and MCP access.

File writes and patches require the current content hash. Exec jobs have bounded concurrency and output retention. Selected SSH connections are available only through the `workspace_development` wrapper: `ssh_execute` requires both `exec` and `write` credential scopes, while an exec-only credential can download a permitted SSH file with `ssh_transfer` but cannot mutate remote or workspace destinations. Transfer contracts bind `workspace:/` paths to the enclosing workspace; workspace destinations use `expected_content_hash` for create-only or compare-and-swap replacement and never take an inner `workspace_id`. Inline SSH results are capped at 24 KiB serialized UTF-8 JSON without silent truncation; use workspace files for larger text and SSH-to-SSH for larger binary transfers. The `execute_component` operation runs selected SQL and HTTP API tools read-only. Selected Odoo shell tools run server-side through the same operation only for callers with the `exec` scope and workspace editor role, the same requirement as runtime exec jobs; writes additionally need the tool's write setting, the workspace write opt-in, Read/Write tool access for both the workspace owner and the caller, and the `write` scope on development credentials. Odoo read access relies on best-effort code validation, not a sandbox, and each call is limited by the HTTP proxy-safe timeout. The hidden workspace code index is available by default; other indexes require an owner grant and retain backing-tool access checks. Development credentials are rejected from Chat generation, User Space generation, built-in API key management, and other credential-surface operations; they are exclusively scoped to workspace development access.

##### Edit several workspace files

Use `file_read` with `exact: true` to preserve line endings and retain the file's SHA-256. Use `file_patch` for a small change, or `files_manifest` and `files_apply` for a batch of UTF-8 writes, patches, moves, or deletes. Supply each path's base hash; `null` on a write means create only. Batch application stops on failure and reports which paths applied, failed, or were not attempted. If a result requires a fresh manifest, re-read the workspace before trying again.

For local editing, the OpenCode, Claude Code, and Codex skill packs include `ragtime-workspace/scripts/ragtime_mirror.py`. This workflow runs over `/mcp` and requires an MCP OAuth grant or a workspace development credential, plus access to the Ragtime origin from your shell:

1. Call `files_export`, then download the returned relative path from the same Ragtime origin using the returned `X-Ragtime-Transfer-Grant` header. Use the helper's `unpack` command with an empty directory and its canonical local path.
2. Edit locally. Run `ragtime_mirror.py diff --dir <mirror> --out <changeset.json>` to produce the payload and print its SHA-256 and byte count. For a complete export, pass `--add <relative-path>` for each reviewed new file you want to include.
3. Pass the hash and byte count to `transfer_stage_create`. Upload the exact JSON bytes to the returned path with `Content-Type: application/json; charset=utf-8` and the returned header. The grant is single-use and expires within five minutes. It only stages the payload.
4. Call `files_apply` with `staged_id`, save the result and run `ragtime_mirror.py reconcile --dir <mirror> <result.json>`. After a partial or uncertain apply, refresh the authoritative baseline and preserve local edits. Do not retry the same payload blindly.
5. Validate the workspace and run relevant tests there; `exec_start` and `exec_get` accept an optional `wait_seconds`. If a command is still running, use its original job ID to retrieve results.

Bulk file operations require a runtime manager that supports file-authority fencing. Transfer state requires a private storage root shared by the serving processes, and content-protection policy may lower the file or payload limits. Binary files are outside the mirror workflow.

##### Transport, transfer, and coordination limits

TLS is required for remote use. Serve remote clients over HTTPS; plaintext HTTP is for local or loopback development only. When the instance runs HTTPS (`ENABLE_HTTPS` or `SESSION_COOKIE_SECURE` is true), the transfer and skill-pack routes refuse any request whose scheme is not https, judged by the request scheme or the first `X-Forwarded-Proto` value, with 403 `https_required`. This is a misconfiguration guard, not proof of TLS, because a client can send the header. The check runs before any grant is parsed. On the transfer routes, a grant presented on a refused plaintext request is revoked, so it cannot be redeemed later over HTTPS; revocation is best-effort if the transfer store fails, and such a grant still expires within five minutes. Skill-pack refusals revoke nothing, so a development credential or bearer token sent over plaintext should be treated as exposed and rotated. Proxies that terminate TLS must overwrite `X-Forwarded-Proto` with the observed scheme, not append to or pass through a client-supplied value.

Clients must not follow redirects on transfer or skill-pack downloads, and must not send the `X-Ragtime-Transfer-Grant` header to any host other than the Ragtime origin that issued it.

Transfer operations are MCP-only. `files_export`, `transfer_stage_create`, and staged `files_apply` (`staged_id`) are advertised and accepted only on `/mcp`. The HTTP development adapter offers inline `files_apply` (`changes`) only and refuses the transfer operations with `operation_not_allowed`.

Transfer state and the saved-tree lock files must be shared by every serving process, on a single host or a shared POSIX volume. A grant expires after five minutes and a staged payload after fifteen. An expired or consumed grant or payload is refused. Re-stage with `transfer_stage_create` or re-export with `files_export`, and do not reuse the old identifiers.

Saved-tree writes from file tools, changesets, and `files_apply` are coordinated across server processes. Upsert, delete, and move take cross-process locks on the paths they touch, plus `dashboard/main.ts` when the write rewires the entrypoint. Lock files live under `$INDEX_DATA_PATH/_userspace/file-locks/`, outside the workspace tree. Lock files are never removed, including when a workspace is deleted, so each deleted workspace can leave up to 64 empty files behind. Gitignore maintenance, bootstrap, manager-side Git operations (such as reset, clean, or checkout), archive and SCM import, snapshot restore, and writers outside Ragtime are not coordinated across server processes. Do not run them while agents edit the same workspace. After one runs, refresh with `files_manifest` before writing.

A pinned file operation over a saved tree refuses with `file_authority_changed` when a mount becomes active after the pin's first resolution, and it writes nothing to the mount source. Single-file writes (`file_write`, `file_patch`, `file_delete`) into a mount that was already active keep working. `files_apply` rejects mounted paths with `mounted_path` instead. `context` is unpinned, as described above.

`exec_start` and `exec_get` share one deadline for job creation and the optional wait, which is capped at 55 seconds. A job that was acknowledged but can no longer be observed returns its job ID with `observation_code: observation_unavailable`; retrieve it with `exec_get`. A start request that timed out is never replayed. If `exec_start` returns 504 with an unknown outcome, do not resubmit: call `exec_list` first to see whether the job exists.

### Vector Store Abstraction

The [search mode](#creating-indexes) determines whether Ragtime generates vectors. For hybrid search, **FAISS** loads file-backed indexes into memory, while **pgvector** keeps vectors in PostgreSQL. The built-in model uses 384 dimensions and has separate pgvector storage, so adopting it doesn't resize the shared columns used by older indexes.

FAISS indexes can have independent dimensions. **Filesystem** indexes use a separate check from [Upload and Git](#upgrading-or-recovering-an-index). Before reusing a FAISS folder snapshot for an incremental refresh, Ragtime verifies the folder tool, embedding model and file inventory. Restore the original settings to use a matching snapshot. If the identifying information is missing, run a full re-index from the folder.

If an existing pgvector column has rows, migrate or rebuild the affected indexes before changing its dimension. Back up the database and FAISS files together before an upgrade. Older versions may not recognize the `processing_failed` warning on saved jobs, so rolling back the image alone may not restore a readable job history.

### OCR indexing

Image OCR can use Ollama, llama.cpp, LM Studio, oMLX, OpenAI, Anthropic API, OpenRouter, Claude Code subscription, or OpenAI Codex subscription. Configure API keys or subscription login in Settings; OCR provider and model settings are saved separately from embedding settings, and an index can inherit or override the saved OCR target. Ollama OCR uses the configured LLM endpoint first and falls back to the embedding endpoint when the LLM endpoint is left at its default.

Vision OCR fails closed: it does not silently switch to Tesseract or publish a clean replacement index after a vision extraction failure. PDFs remain on the separate AnyDoc extraction path. OCR preserves source-image and table structure where providers return it, but provider output and image limits can still constrain table precision or source-image fidelity. No live provider/model quality benchmark was performed for this change.

## Integrations

How to connect external clients and coding assistants to Ragtime.

### Model Context Protocol (MCP) Integration

Ragtime exposes its tools via the [Model Context Protocol](https://modelcontextprotocol.io), allowing AI coding assistants to interact with your databases, execute shell commands, and search your indexed codebases.

By default, MCP is disabled until you enable it in Settings. If disabled, `/mcp` responds with HTTP 503. For security and authentication rules, see [Network & Access](#network--access).

#### Available MCP Tools

Tools are dynamically exposed based on what you configure in the UI.
The schemas below list the primary fields; several tools also accept optional fields such as `timeout`.

| Tool Type | Input Schema |
|-----------|-------------|
| `postgres` | `{query, reason}` |
| `mssql` | `{query, reason}` |
| `mysql` | `{query, reason}` |
| `influxdb` | `{query, reason}` |
| `odoo_shell` | `{code, reason}` |
| `ssh_shell` | `{command, reason}` |
| `ssh_transfer` | `{source, destination, content?, encoding?, overwrite?, recursive?, reason?, timeout?, workspace_id?}`; copies between authorized SSH connections, inline content, and workspace text files. The MCP tool description lists visible SSH aliases and write permissions; refusals include a stable `code` and may list available endpoints. Windows PowerShell connections are not transfer endpoints. |
| `filesystem_indexer` | `{query, max_results}` |
| `solidworks_pdm` | `search_{tool}`: `{query, document_type}`; Chat also provides `lookup_{tool}` for exact indexed-snapshot lookup. Not listed to a caller who can also use a SolidWorks tool that links it, which offers the same index as `pdm.search` and `pdm.lookup`. |
| `solidworks` | `solidworks_{tool}`: `{operation, arguments?, timeout?}`; call `guide`, then `describe` for the operation list ([details](#agent-operations)). |
| `knowledge_search` | `{query, index_name}` |
| `schema_search` | `{prompt, limit}` |
| `git_history` | `{action, ...}` |
| `read_skill` | `{uri}`; listed when instruction skills are attached to the caller's tools or routes. |
| `propose_skill` | `{tool, name}` for a new skill or `{skill_uri}` for a revision, plus `{description, content, reason}`; listed when the request has a verified Ragtime user and the caller can use the general tools. Stores a proposal for an admin to review. |

#### Agent guidance and instruction skills

`/mcp` sends a built-in guide to every client as the MCP server `instructions`. The guide explains how Ragtime's tools, skills and workspace tools work. Workspace development starts at `workspace_development_context`. Claude Code and opencode add server instructions to the system prompt.

Admins attach instruction skills in three places:

- **A tool:** Settings → Tools, then **Skills** on the tool card.
- **A custom route:** Settings → MCP Configuration → **Manage Custom Routes**, then **Skills** on the route card.
- **The default `/mcp` route:** the same dialog, then **Skills** on the **Default route** card at the top of the **Custom Routes** tab.

How agents receive them:

- **Custom route:** always-applied skills are included in full in the server instructions.
- **Default `/mcp` route:** always-applied skills are included in full, unless content protection applies to the caller. Then they are listed with an instruction to load them first, so their text passes the same check as `read_skill`.
- **Tool:** an always-applied tool skill is included in the tool description while the tool's admin always-applied skills total 1,500 characters or less. Otherwise the description tells the agent to load them first. Built-in always-applied skills, such as SolidWorks essentials, are always included.
- **Other skills** are listed and loaded with `read_skill` or `resources/read` when relevant.

Default-route skills reach only callers that can use the general tool catalog. Workspace-only development credentials (`rtdev_`) do not receive them, and neither do sign-ins outside the default route's allowed group. They are served only on the HTTP `/mcp` endpoint, not on the stdio server.

An agent that acts for a verified Ragtime user can propose skills with `propose_skill`, over MCP or in the in-app chat. Over MCP, the caller must also be able to use the general tools, whichever sign-in gave that access. Workspace-only development credentials and anonymous callers do not get the tool, and neither does a shared chat visitor who is not signed in. The tool proposes a new skill for a tool, or a revision of one of that tool's admin skills. Nothing is active until an admin publishes the proposal. Until then, no caller receives the proposed text as a skill. The proposed text does appear in the tool activity of the conversation that proposed it, as with any tool call, so other members of a shared conversation can see it there. Admins review proposals in the tool's **Skills** dialog under **Proposed**, opened from the tool card's menu or its **N proposed** badge. They can publish a proposal as written, edit it first, or reject it. Built-in skills and route skills cannot be targeted. Each tool holds at most 20 proposals waiting for review, each user can send 10 proposals in 24 hours, and text identical to a pending or rejected proposal for the same tool is refused.

#### MCP Server Setup

##### HTTP Transport (Recommended)

Ragtime exposes an MCP endpoint at `/mcp` that supports the Streamable HTTP transport. Add this to your MCP client configuration:

On upgrade, previously open default routes switch to OAuth2 and their dormant
password, client ID, and allowed group are cleared. Previously anonymous clients
must authenticate; configure any desired credentials or group again.

```json
{
	"servers": {
		"ragtime": {
			"url": "http://localhost:8000/mcp",
			"type": "http",
      // /mcp requires sign-in. In OAuth mode, OAuth-capable clients need no headers.
      // Password mode supports either `MCP-Password` or `Authorization: Bearer <password>`:
			// "headers": {
      //   "MCP-Password": "your-mcp-password-here"
      //   // or: "Authorization": "Bearer your-mcp-password-here"
			// }
		}
	},
	"inputs": []
}
```

> **NOTE:** For remote access, replace `localhost:8000` with your server URL.

##### Stdio Transport (Alternative)

For local development or environments where HTTP isn't preferred, use stdio transport via Docker:

```json
{
  "mcpServers": {
    "ragtime": {
      "command": "docker",
      "args": ["exec", "-i", "ragtime", "python", "-m", "ragtime.mcp"]
    }
  }
}
```

Replace `ragtime` with your container name if different (find it with `docker ps`).

**Configuration file locations:**
- **[Claude Desktop](https://claude.ai/download)**: `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) or `%APPDATA%\Claude\claude_desktop_config.json` (Windows)
- **[VS Code / Copilot](https://code.visualstudio.com/docs/copilot/chat/mcp-servers)**: User or workspace MCP settings
- **[Cursor](https://docs.cursor.com/context/model-context-protocol)**: `.cursor/mcp.json`
- **[Windsurf](https://docs.codeium.com/windsurf/mcp)**: `~/.codeium/windsurf/mcp_config.json`

### Connecting to OpenWebUI

1. In OpenWebUI, go to **Settings** > **Connections** > **OpenAI API**
2. Add a new connection:
   - **API Base URL**: `http://ragtime:8000/v1` (or `http://localhost:8000/v1` if running locally)
   - **API Key**: Your configured `API_KEY` (see [Network & Access](#network--access)) (or any value if not set)
3. Select your server's model name (default: "ragtime", configurable in Settings > Server Branding)

## Operations

Security, maintenance, and troubleshooting guidance for self-hosted deployments.

### Security

Ragtime is designed for self-hosted deployment on trusted networks. Review these recommendations before exposing it beyond localhost:

Pushes to the `beta` and `main` branches trigger packaging workflows that build, sign, and
publish images. The `main`-branch images are Cosign-signed and ship with an SPDX SBOM
artifact (linked from the badges above and workflow runs) so you can verify what you pull
from the registry. Pull requests run validation only and do not publish images.

#### Network & Access
- **Run behind a reverse proxy or firewall.** Avoid exposing port 8000 directly to the public internet.
- **Set `API_KEY`** to protect the `/v1/chat/completions` endpoint. When unset (the default), anyone with network access can call the chat API and invoke your configured tools.
- **Restrict `ALLOWED_ORIGINS`** to trusted domains. The application default is loopback-only when unset; avoid using `*` in network-accessible deployments because it is permissive with `allow_credentials=True`.
- **Configure MCP sign-in** under Settings > MCP Configuration. The default `/mcp` route always requires sign-in; custom routes have their own authentication setting and can be open. MCP is disabled by default.
- MCP authentication supports password-based headers (including `MCP-Password` and bearer form) and OAuth2/client_credentials route modes.
- **Trust forwarded headers narrowly.** If a reverse proxy forwards client details, configure `FORWARDED_ALLOW_IPS` with only that proxy's peer IPs. The proxy must remove client-supplied forwarded headers before adding its own; never use `*`.
- **Protect workspace external-agent URLs.** These URLs contain revocable bearer tokens. Use them only in private sessions with trusted agents, keep them out of generated files and public issue trackers, and rotate or disable a URL when access is no longer needed.
- Set a strong `LOCAL_ADMIN_PASSWORD` when deploying.
- **Review trusted external redirects carefully.** OAuth callbacks and other external redirect allowlists should only include destinations you control. Redirecting users to third-party domains can expose authorization codes, tokens, or sensitive workflow context if those destinations are compromised or misconfigured.

#### Authentication Security
- **Encryption key is managed automatically** on first startup and stored in the data volume as `.encryption_key` so sessions and encrypted settings survive restarts. Plain backups do not carry that file. If you need a backup that can restore encrypted API keys and connection passwords, create an encrypted backup with `--include-secret` so the managed key stays inside ciphertext, or otherwise preserve the `.encryption_key` file separately.
- **Rate limiting** protects the login endpoint (5 attempts/minute per IP) to prevent brute-force attacks. In `DEBUG_MODE=true`, rate limiting is disabled for local testing.

#### Debug Mode Warning
**Do not use `DEBUG_MODE=true` outside local development.** When enabled, the `/auth/status` endpoint exposes your admin username and password in plaintext (including unauthenticated callers). This is intentional for self-hosted debugging but dangerous if the server is accessible to untrusted users.

#### SSH Connections
Quick-paired SSH connections pin the target's enrolled host keys before authentication. A changed key requires verifying the host and re-pairing. Legacy manual connections without configured host-key pins retain Paramiko's `AutoAddPolicy`, which accepts unknown host keys; verify those hosts out-of-band and use trusted networks.

#### Tool Read-Only Mode
Tool read-only mode is a guardrail, not complete isolation. Validators reduce common write paths, but they cannot make broad database, SSH, shell, or Odoo credentials safe against every bypass or misconfiguration. Use least-privileged credentials, read-only database roles and transactions, OS/container sandboxing, restricted SSH users, timeouts, audit logs, and network/firewall boundaries for any tool reachable by agents.

#### SolidWorks Agent
The SolidWorks agent runs as the Windows account Ragtime connects to, in that account's desktop session, and starts at logon with least privilege. Its local pipe accepts only that account. Approved vault folders protect against mistakes by the AI, not against other programs running as the same Windows user, which can call the agent directly. Scripts are not sandboxed (see [Scripts](#scripts)). Use a dedicated PDM user with only the rights the tool needs.

#### Docker & Mounts
- The default compose files include mounts for `docker.sock` and optional privileged flags to support advanced tool features (container exec, SSH tunnels, NFS/SMB mounts).
- If you do not need these features, remove or comment out the corresponding lines in your compose file.
- For NFS/SMB filesystem indexing, the container may require elevated privileges. Consider the security implications before enabling `privileged: true` or `SYS_ADMIN` capabilities.
- Filesystem sources attached to User Space workspaces only need to be mounted into the `runtime` container (the ragtime container does not need to see the source). The `runtime` container also needs mount authority (`privileged: true` or `cap_add: [SYS_ADMIN]`) so it can bind-mount the source into the workspace sandbox without copying or changing source permissions. Filesystem sources used purely for indexing only need to be mounted into the `ragtime` container; mount them in both services if the same source is used for both indexing and User Space workspaces.
- If a source is a host-mounted SMB/NFS share, bind its **parent directory** with `rslave` propagation instead of the share mountpoint itself, for example `/mnt/shares:/mnt/shares:rslave` with the share mounted on the host at `/mnt/shares/Accounting`. Docker refuses to create a container whose bind source is a failed mount (`error mounting ... no such device`) and does not retry, so binding the share directly can keep Ragtime or Runtime down after a reboot. With a parent bind, the containers start even when a share is down, and the share appears inside them as soon as the host mounts it again.
  - Mount shares on the host with `x-systemd.automount` (plus `_netdev,nofail`) in `/etc/fstab`. Ragtime checks host shares every minute; accessing an idle or failed automount retriggers the host mount, so many outages recover automatically. Because of these checks, automount idle timeouts no longer unmount shares that Ragtime can see.
  - When a share stays unavailable or stops responding, admins see a **Host Mount Unavailable** banner (with a **Check again** action) and other users see a generic storage notice. Restore the share on the Docker host (for example `sudo systemctl start mnt-shares-Accounting.mount`), then select **Check again**. Restart any User Space workspace that still cannot see the share.
  - The parent bind exposes everything under that directory, so use a dedicated parent for shares rather than `/mnt` when other mounts live there. Propagation requires a Linux Docker host with shared mount propagation on `/` (the systemd default); Docker Desktop does not support it.

#### Third-Party Data Relay
Queries and tool calls may forward your data to external services you configure (OpenAI, Anthropic, Ollama, llama.cpp, LM Studio, PostgreSQL, MSSQL, SSH hosts). Only connect to services you trust with your data.

### Updating

To update to the latest version:

```bash
docker compose pull
docker compose up -d
```

#### Release channels

The default Compose images follow the stable `main` channel. Stable aliases
`main` and `latest` remain moving tags; development aliases are `beta` and
`latest-beta`. For a repeatable deployment, pin the Ragtime, runtime, and
storage images to the same release tag, `vX.Y.Z`. The older-CPU Ragtime image
uses the matching `vX.Y.Z-legacy` tag. Image digests identify the exact bytes
when a deployment requires stronger pinning than a tag.

Stable release PRs are prepared automatically each Tuesday at 09:17 UTC and
are merged manually. See the [release promotion procedure in
CONTRIBUTING.md](CONTRIBUTING.md#release-promotion) for maintainer operations,
including retries and version selection.

### Troubleshooting

#### SSH Tools Fail from Colima on macOS but Hosts Are Reachable

SSH checks run from inside the Colima VM, so macOS-reachable hosts may still fail if Colima's user-mode networking is stale. To confirm, test TCP connectivity from each layer:

```bash
nc -vz -w 3 <HOST_IP> 22                                                                      # macOS
colima ssh -- bash -lc 'timeout 4 bash -lc "</dev/tcp/<HOST_IP>/22" && echo open || echo failed'  # Colima VM
docker exec ragtime-dev bash -lc 'timeout 4 bash -lc "</dev/tcp/<HOST_IP>/22" && echo open || echo failed'  # container
```

If only macOS can connect, restart Colima and the stack:

```bash
colima stop && colima start
bash scripts/dev-stack.sh start
```

If the problem persists, kill stale Lima usernet helpers: `ps ax | grep 'limactl usernet'` and keep only the PID in `~/.colima/_lima/_networks/user-v2/usernet_user-v2.pid`.

#### NumPy CPU Compatibility Error

If you see an error like:
```
RuntimeError: NumPy was built with baseline optimizations (X86_V2) but your machine doesn't support (X86_V2)
```

Your CPU lacks the X86_V2 instruction set required by modern NumPy binaries. Use the legacy image instead:

```yaml
image: hub.docker.visnovsky.us/library/ragtime:legacy
```

This image pins CPU-sensitive native dependencies, including NumPy and FAISS, to versions compatible with older virtual CPU profiles.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, making changes, and CI/CD details.

## License

MIT: see [LICENSE](LICENSE).
