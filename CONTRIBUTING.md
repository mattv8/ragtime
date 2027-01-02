# Contributing to Ragtime

## Quick Start

To get started with contributing, follow these bare-minimum steps:
1. **Fork the repository** to your personal GitHub account.
2. **Clone your fork** and configure the environment:
   ```bash
   git clone https://github.com/YOUR_USERNAME/ragtime.git
   cd ragtime
   cp .env.example .env
   # macOS Colima users: echo 'DOCKER_SOCKET_PATH=$HOME/.colima/default/docker.sock' >> .env
   ```
3. **Start the development stack** from the checkout you want to serve. Use Bash, Git, Python 3, curl, and a local Docker engine with Compose 2.24.4 or newer:
   - **OpenChamber:** `Start Dev Server Here`
   - **VS Code:** Press `Ctrl+Shift+P` → `Tasks: Run Task` → `Start Development Stack`
   - **Command line:** `bash scripts/dev-stack.sh start`
4. **Access the services:**
   - **UI (Vite hot reload) and API:** http://localhost:8000
   - **API Docs:** http://localhost:8000/docs
   - Browser navigation to `localhost` redirects to `app.lvh.me` on the same port for workspace preview support. Set `PORT` in the shell or `.env` file used by Compose to publish a different host port.
   - If you access the live UI on a custom hostname, set `EXTERNAL_BASE_URL` to that origin. Update local OAuth callback registrations that still use port `8001`.
5. **Make your changes** on a new branch.
6. **Open a Pull Request** against the **`beta`** branch. All PRs must target `beta` (not `main`).

### Manage the local development stack

All worktrees share the primary checkout's `.env`, `.data`, and Docker volumes. Run the launcher from your selected checkout. It starts the dependencies, builds the selected code, checks migrations, and prints the published URL after the UI and `/health` respond. The containers keep running after the command exits.

OpenChamber loads shared actions from the primary checkout. If the new actions only exist on a linked branch, use the command line there. Older personal actions that invoke Compose directly can still start the primary checkout.

- `bash scripts/dev-stack.sh restart` restarts just the app on the active checkout. Use `start` to apply new migrations or configuration.
- `bash scripts/dev-stack.sh rebuild` rebuilds the app and runtime images without the build cache.
- `bash scripts/dev-stack.sh stop` stops the stack and keeps its containers. `bash scripts/dev-stack.sh down` removes the containers and keeps the named volumes.
- `bash scripts/switch-dev-worktree.sh --list` shows which checkout is mounted. If switching requires reversing migrations, inspect `bash scripts/switch-dev-worktree.sh --dry-run "$PWD"` first. Reversals can discard branch-specific data. Back up anything you need before explicitly switching with `bash scripts/switch-dev-worktree.sh "$PWD"`.

PostgreSQL listens on `127.0.0.1:15434` by default. If another service owns that port, choose a free `RAGTIME_DEV_DB_PORT` in the primary `.env`. Use `PORT` for a web port conflict. Stop the stack before changing database ports, then start it again. Containers always use `ragtime-db:5432`.

The launcher records the database volume's identity under the primary checkout's `.data/worktree-switch/`. If only a volume remains and its identity cannot be verified, startup stops before mounting it. Check which clone created the volume and back up the data before attempting recovery.

For editor type checking, run **Bootstrap Python Dev Environment** or `bash scripts/bootstrap-dev-python.sh` in each checkout that needs it. This installs the Python 3.12 environment separately from the Docker startup.

To pair Desktop with this stack, check that **Authentication Method** is **OAuth2** in the server's MCP settings. In Desktop, enter the local development URL `http://app.lvh.me:8000` under **Settings > Ragtime servers**. Desktop opens OAuth sign-in at `127.0.0.1` on the same port, in a browser session separate from the `app.lvh.me` page.

## Build Ragtime Desktop

Build on the target OS with Git, Python 3.12, Node.js 22 and npm, Rust, the Tauri 2 CLI and `uv`. The builder downloads pinned inputs, so allow network access during the build. See the [native build workflow](.github/workflows/desktop-ci.yml) for tool versions and platform packages.

- **Windows x64:** Use an x64 Visual Studio developer prompt with MSVC, `nmake`, the .NET 8 SDK and .NET Framework 4.8 targeting pack.
- **Apple silicon (macOS 15+):** Install Xcode Command Line Tools.
- **Linux x64:** Use the Debian 12 build dependencies in the workflow, including WebKitGTK 4.1. Run `export NO_STRIP=1 APPIMAGE_EXTRACT_AND_RUN=1` before packaging to match CI.

From the repository root, choose a new output directory (the builder detects the native target):

```sh
cd ragtime/frontend
npm ci --no-audit --no-fund
npm run build
cd ../..
cargo test --locked --manifest-path desktop/src-tauri/Cargo.toml
python desktop/packaging/build.py --output ../ragtime-desktop-build
```

Test the unsigned build in `../ragtime-desktop-build/packages/` with a disposable, non-admin account. On each OS, check offline folder search, chat cancellation, history after restart, backup restore and clean shutdown. Test CAD and PDM separately on a licensed Windows workstation with a test vault.

## UX Style Guide

When contributing to the frontend and user experience, follow these design principles:
- **Clean and Lean:** Keep the interface minimal and uncluttered. If an element doesn't serve a clear purpose, remove it.
- **Discoverability:** Rely on standard, intuitive UX patterns. Users should be able to figure out the system naturally.
- **Guided Setup (Wizards):** Use paginated multi-step wizards for complex workflows or setup steps to guide users sequentially and reduce cognitive load.
- **Tabbed Modals & Grouping:** Categorically group related UI elements. Use tabbed modals, panels, and distinct contextual groups rather than overwhelming users with long, scrolling forms.
- **Consistency:** Reuse existing components from `ragtime/frontend/src/components` and stick to the established design language. Use ubiquitous elements like `lucide-react` for icons to prevent disjointed designs. Avoid introducing new patterns for one-off features.

## Codebase Overview

Ragtime is built to be easily navigated and understood, especially with the help of AI coding agents. The core components are:
- **Core API & Auth:** A FastAPI backend providing OpenAI-compatible endpoints, user authentication, and Model Context Protocol (MCP) server integration.
- **User Space:** Agentic sandboxes/workspaces backed by project files, access roles, and isolated runtime execution.
- **Persistence & Retrieval:** Data is managed via PostgreSQL and Prisma, utilizing pgvector and FAISS for embeddings and retrieval.

## Testing

When contributing new features or modifying existing logic, follow the project's testing principles in `tests/`:
- **Framework:** The project uses Python's `unittest` (`unittest.IsolatedAsyncioTestCase` for async) and runs them using `pytest`.
- **Integration over Isolation:** Prefer testing the actual flow with real infrastructure (like the database) over heavily-mocked unit tests. Mock only external boundaries like LLM providers or third-party APIs.
- **FastAPI Routes:** Test routes using raw `starlette.requests.Request` objects instead of a full ASGI `TestClient` where possible.
- **Run Tests:** Execute `pytest` or target specific files with `pytest tests/test_file.py`. A bare `pytest` runs serially. On a machine with ample RAM, `pytest -n 2 --dist loadfile` (pytest-xdist from the `test` extra) is optional.
- **CI resources:** CI runs pytest serially in a container capped at 5 GiB, because the 6 GiB build servers that check releases cannot hold multiple xdist workers. Tests must not share fixed paths or ports, since optional parallel runs depend on isolation. Each test has a 300-second timeout via pytest-timeout.

## Pull Request Workflow

**Standard PRs** target the **`beta`** branch. Promotion PRs into `main` must originate from the repository's `beta` branch and include the current `main` commit.

The `CI Gate` check runs the full validation suite:

- Backend quality checks and complete pytest suite
- Frontend format, lint, Vitest, and production build
- Storage Maven tests
- SolidWorks agent .NET build and tests
- Manifest, README sync, and workflow validation

The [CI](.github/workflows/ci.yml) and [Desktop validation](.github/workflows/desktop-ci.yml) workflows run automatically for PRs into `beta` or `main`. A stacked PR targeting another feature branch won't start either workflow. Run the local checks on the combined source, then verify the checks on the current revision once the PR targets a supported branch. Passing checks on the parent don't cover the child.

### Local Checks

To validate changes locally before opening a PR, run the equivalent checks:

```bash
# Full backend quality gate and complete pytest suite
docker build --target python-test -f docker/Dockerfile .

# Frontend format, lint, Vitest, and production build
docker build --target frontend-format-check -f docker/Dockerfile .
docker build --target frontend-lint -f docker/Dockerfile .
docker build --target frontend-test -f docker/Dockerfile .
docker build --target frontend-builder -f docker/Dockerfile .

# Run Maven tests once in storage-test, skipping the preceding package-stage test run
docker build --target storage-test -f docker/Dockerfile.storage --build-arg MAVEN_SKIP_TESTS=1 .

# SolidWorks agent .NET build and tests
docker build --target solidworks-host-test -f docker/Dockerfile .

# Or run all checks via the combined local test suite
bash tests/run_all_tests.sh
```

Vitest also runs with `npm test` in `ragtime/frontend/` for local iteration.

### Checking native search

From the project root, use a Python 3.12 environment with the app and test dependencies and a generated Prisma client. Run the focused tests with `python -m pytest tests/native_search tests/benchmarks/native_search`. Use a disposable database for opt-in database cases. For Desktop, also check offline folder search in the [packaged app](#build-ragtime-desktop), since a source checkout can hide missing modules or model files.

The [benchmark](scripts/benchmark_native_search.py) uses synthetic documents. Start with the text baseline, which uses SQLite FTS5 and doesn't need a model:

```bash
python -m scripts.benchmark_native_search --size 10000 --batch-size 32 --queries 100
```

For the embedding run, append `--mode embedding --asset-dir "$MODEL_DIR"` with `MODEL_DIR` set to the directory containing the pinned `model.onnx` and `tokenizer.json` (see [model inputs](desktop/packaging/sources.json)). Keep the document count, batch size and query count the same when comparing machines.

`mixed_elapsed_seconds` includes cold model startup, document and query encoding, and any accelerator calibration that overlaps that work. It excludes ranking and shutdown. `final_device`, `final_provider`, `threads` and `fallback_reason` describe one snapshot after encoding, so they don't tell you which device ran each batch. Text mode reports `null` for both device and provider.

Compare queue wait and query latency separately from retrieval time. Peak RSS measures process memory on Linux and macOS, not device memory. Neither mode measures end-to-end hybrid search or database performance.

#### CPU and optional CUDA builds

The standard build uses CPU inference. On Windows x64, install the current **Microsoft Visual C++ x64 Redistributable**. Both ONNX Runtime builds need `MSVCP140.dll`, `MSVCP140_1.dll`, `VCRUNTIME140.dll`, `VCRUNTIME140_1.dll` and Windows DXGI, even for CPU fallback.

To test CUDA, use the `production-cuda` Docker target on Linux/amd64 or pass `--target linux-x64-cuda` or `--target windows-x64-cuda` to the Desktop builder on the matching OS. Supply a compatible NVIDIA driver, CUDA 13 runtime libraries (including cuBLAS, cuRAND and NVRTC) and cuDNN 9. These aren't bundled or downloaded on first use. In Docker, make the libraries visible to the loader **inside the container**. Exposing the GPU alone isn't enough.

The [scheduler](ragtime/search/scheduler.py) starts on CPU with at most two threads. It can try an accelerator when resources permit, either on a new request after 512 rows in 60 seconds or after two batches of a request known to exceed 512 rows. The [runtime](ragtime/search/inference/__init__.py) checks that the device actually ran graph operations, that cosine similarity to CPU results is at least 0.999 and that measured time falls by more than 10%. On Apple silicon, the bundled BGE model with ONNX Runtime 1.28.0 stays on CPU because Core ML graph setup blocked the event loop (`coreml_session_blocks_event_loop`).

Check **Settings → Search & Embeddings** after indexing. Opening the section doesn't warm up the model. If the runtime advertises CUDA but can't start it (`cuda_unavailable`), **Ready on CPU** includes a reminder to check the driver and libraries. Use **Retry** if the model itself is unavailable. A listed provider or a successful CPU fallback doesn't verify GPU execution.

### Request timing diagnostics

All three Python HTTP surfaces (Ragtime, runtime manager, and runtime worker)
track response-start and final-body completion with method, route template,
elapsed time, TTFB (response-start latency), status, outcome, and bounded
operation totals. Logs omit request payloads and query strings.
Thresholds are source constants in `ragtime/core/performance.py`: 1 second for
requests and operations, and 0.5 seconds for event-loop delay.
Failures and cancellations are still logged. Fast request completion and SSE
completion are debug-only. Request IDs correlate records within each process.

Database spans cover the managed Prisma client's operations and transaction
copies; batch commits and separately constructed clients need their own spans.
Model discovery, conversation reads, and content classification also have named
spans. Import `track_operation` or `timed_operation` from
`ragtime.core.performance` to instrument another shared boundary:

```python
with track_operation("catalog.load"):
    result = await load_catalog()
```

Use static operation names without user input or credentials. Aggregate operation
times can overlap and do not sum to request wall time. Up to 32 distinct operation
names are retained per request; individual slow operations still emit warnings.

### Pull Request Checklist

- Keep the PR focused on one bug fix, feature, or cleanup.
- Explain the behavior change in plain language.
- Add or update tests when behavior changes.
- Mention any database, auth, runtime, or configuration impact.
- For UI changes, include a screenshot or short note about what you checked.

## Release Promotion

Each Tuesday at 09:17 UTC, the release workflow opens one `beta` -> `main`
promotion PR. It opens no PR when `beta` has no commits ahead of `main` or
both branches have identical content.

CI reuses an open PR across skipped weeks and includes subsequent `beta`
commits.

A maintainer merges the promotion PR with a **merge commit**. Before the next
promotion, merge the generated `main` -> `beta` reconciliation PR with a merge
commit.

Releases use SemVer tags in `vMAJOR.MINOR.PATCH` format. The workflow selects a
major bump for `!`, `BREAKING CHANGE:`, or `BREAKING-CHANGE:`; a `feat` selects
minor; `fix` and other changes select patch. The highest applicable bump wins.

On the promotion PR, a maintainer may apply exactly one override label:
`release:patch`, `release:minor`, or `release:major`.

## Adding Tools

Tools are auto-discovered from `ragtime/tools/`. Create a new file and implement a `StructuredTool` export:

```python
# ragtime/tools/my_tool.py
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field


class MyToolInput(BaseModel):
    query: str = Field(description="What to search or process")


async def execute_my_tool(query: str) -> str:
    return f"Processed: {query}"


my_tool_tool = StructuredTool.from_function(
    coroutine=execute_my_tool,
    name="my_tool",
    description="Describe when this tool should be used.",
    args_schema=MyToolInput,
)
```

The module name and export should follow the discovery convention (`my_tool.py` -> `my_tool_tool`). Enable via the Tools tab in the UI.

### Tool Write Access (User Space)

Whether a User Space app can *write* through a tool is decided by two flags together:

- `ToolConfig.allowWrite` (global, admin-set) — the hard ceiling. If false, nothing can write with this tool.
- Workspace write opt-in (`workspace_tool_options.write_access_enabled`) — set per workspace by the workspace owner or an admin in Workspace Tools. Missing = read-only.

Even when both are enabled, write access applies only to the **server lane**: workspace backend code (e.g. an Express server) reads its per-workspace bridge credential from `RAGTIME_BRIDGE_TOKEN_FILE` and calls the runtime bridge. The **browser lane** — `context.components[componentId].execute()` in previews and shared previews — is always read-only, because its request payload is client-supplied and there is no server-side binding of a component ID to a registered query. Granting it write access would let anyone with a share URL execute arbitrary mutations with `curl`.

Anonymous shared-preview users can still use apps that persist data: the app's own server routes perform the writes via the bridge, and the app decides who may call those routes. Do not change this split without adding execution-time component-to-query binding (see `.github/instructions/userspace-spec.instructions.md`, "Tool Write Access Model").

## Database

### Prisma Migrations

After schema changes in `prisma/schema.prisma`:

```bash
docker exec ragtime-dev python -m prisma generate
docker exec ragtime-dev python -m prisma migrate dev --name describe_the_change

# Production-like validation path
docker exec ragtime-dev python -m prisma migrate deploy
```

Do not rely on `db push` for release-bound changes. Committed migrations are the source of truth.

### Backup & Restore

```bash
# Backup (streams to stdout)
docker exec ragtime-dev backup > backup.tar.gz
docker exec ragtime-dev backup --include-secret > backup.tar.gz  # Include encryption key
docker exec ragtime-dev backup --db-only > db-only.tar.gz
docker exec ragtime-dev backup --files-only > data-only.tar.gz

# Restore (copy file into container first)
docker cp backup.tar.gz ragtime-dev:/tmp/backup.tar.gz
docker exec ragtime-dev restore /tmp/backup.tar.gz
docker exec ragtime-dev restore --include-secret /tmp/backup.tar.gz  # Restore encryption key
docker exec ragtime-dev restore --db-only /tmp/backup.tar.gz
docker exec ragtime-dev restore --mirror-local-admin-from some_user /tmp/backup.tar.gz # Local admin will impersonate
docker exec ragtime-dev restore --files-only --replace-existing-data /tmp/backup.tar.gz
```

> **Important:** Database backups contain encrypted secrets (API keys, passwords), while the encryption key lives in the Ragtime data directory at `.encryption_key`. Use `--include-secret` to include the key file in your backup. Without the key, you will need to re-enter all passwords after restore. `--files-only` backs up the whole Ragtime data directory, including indexes and userspace workspaces.

> **Recovery note:** Plain backups do not include `.encryption_key`. If you need a backup that can restore encrypted secrets on its own, make an encrypted backup with `--include-secret` so the managed key is only present inside ciphertext, or preserve `.encryption_key` separately alongside your restore materials.

### Import and Export Individual Fixtures

The app containers provide `export <type>` and `import <type>` commands. Currently
`chat` is implemented. These commands transfer individual records; use the
existing `backup`/`restore` commands above for whole-server recovery.

```bash
# Export by full/partial ID or a unique title fragment. JSON goes to stdout.
umask 077
docker exec ragtime export chat 'Plan Infoscan Odoo PRs' > chat.json

# Import into the dev database via stdin; specify an existing destination owner.
docker exec -i ragtime-dev import chat --owner 'local:admin' < chat.json

# Or copy the file into the destination container and import by path.
docker cp chat.json ragtime-dev:/tmp/chat.json
docker exec ragtime-dev import chat /tmp/chat.json \
  --owner 'local:admin' --title 'Imported chat for debugging'

docker exec ragtime-dev export chat --help
docker exec ragtime-dev import chat --help
```

Run the commands directly through `docker exec`; `sh -c 'export ...'` invokes the
shell's environment-variable builtin. Use `-i` for stdin imports and avoid `-t`
when piping fixtures. Each command uses the selected app container's
`DATABASE_URL`. Rebuild an older image to install the PATH commands; the equivalent
entry point with current mounted source is `python -m ragtime.fixtures.cli`.

**Chat selection:** case-insensitive exact ID takes precedence over exact title,
then a literal partial match against either field. Ambiguous matches produce a
bounded candidate list on stderr and a nonzero exit status. No match is selected
automatically. Errors leave stdout empty, so keep stderr separate from exported
JSON and check exit status before importing.

**Chat import:** the source is a UTF-8 JSON file or stdin (`-`, also the default).
The importer validates the fixture and creates a clone in one database transaction.
It assigns fresh conversation, branch and completed-task IDs, remaps branch parent
and active pointers, and preserves messages, events, saved prefixes/suffixes and
completed task responses. The required `--owner` is an exact existing username.
The default title is `[Imported] <source title>`; `--title` overrides it. Successful
imports print a JSON summary containing `conversation_id`, `title`, `message_count`,
`branch_count` and `completed_task_count`.

The clone has no active task, workspace binding, shares, tool grants or imported
accounts/sessions. Completed tasks remain completed and are not queued. Version-1
chat exports from the earlier helper remain accepted. Legacy missing branch
prefixes remain missing; import does not repair history that was already lost.
Fixtures can contain sensitive chat/tool output and should stay out of source
control.

### Reset Database

```bash
# Quick reset
docker exec ragtime-db-dev bash -c \
  'PGPASSWORD="${POSTGRES_PASSWORD}" psql -U "${POSTGRES_USER}" -d postgres \
  -c "DROP DATABASE IF EXISTS ${POSTGRES_DB}; CREATE DATABASE ${POSTGRES_DB};"'


# Full reset (destroys volume)
docker compose -f docker/docker-compose.dev.yml down -v
bash scripts/dev-stack.sh start
```

## Runtime Auth Token

Ragtime and the runtime service authenticate to each other with one shared bearer token: `RUNTIME_AUTH_TOKEN`. Split-service deployments use the same shared token on every container - there are no per-route tokens.

Legacy migration: older compose templates set `RUNTIME_MANAGER_AUTH_TOKEN` / `RUNTIME_WORKER_AUTH_TOKEN` instead. When `RUNTIME_AUTH_TOKEN` is unset, both sides fall back to `RUNTIME_MANAGER_AUTH_TOKEN` (the worker variable is ignored) so old deployments keep working after upgrade, and admins see a security banner directing them to migrate. The bridge lives in `ragtime/config/settings.py` and `runtime/auth.py`; remove it once legacy deployments have migrated.

## Troubleshooting

### Database Connection

```bash
docker exec -it ragtime-db-dev bash -c \
  'PGPASSWORD="${POSTGRES_PASSWORD}" psql -U "${POSTGRES_USER}" -d "${POSTGRES_DB}"'
```

### API Auth Testing

```bash
# Get session token
TOKEN=$(docker exec ragtime-dev bash -c 'curl -s -c - -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d "{\"username\":\"$LOCAL_ADMIN_USER\",\"password\":\"$LOCAL_ADMIN_PASSWORD\"}" \
  | grep ragtime_session | awk "{print \$NF}"')

# Make authenticated request
curl -s http://localhost:8000/indexes/conversations \
  -H "Cookie: ragtime_session=$TOKEN" | jq .
```
