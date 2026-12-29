# CI, release, and cache domain notes

- `/docs/` is local, ignored reference material. Keep verified codebase
  maintenance guidance for agents in `.agents/`; do not add tracked docs, force
  add ignored docs, or link to local `docs/` files. Route implementations remain
  the authoritative endpoint signatures, rather than duplicated static route dumps.
- `CI Gate` validates pull requests to `beta` and `main`; it requires successful
  dependency-image resolution plus backend, frontend, and storage quality jobs.
  The local equivalent is `bash tests/run_all_tests.sh`, which checks README
  sync and runs Docker targets for Python, frontend format/lint/test/build, and
  storage tests.
- Pull request jobs run on GitHub's machines, because the build servers also sign
  releases. Release builds stay on the build servers (`self-hosted`). A contract
  test checks both.
- `Build and Push Container` runs on trusted pushes to `beta` and `main`. It
  builds immutable candidate digests, promotes moving branch tags only after
  candidates succeed, and signs promoted digests. Do not use a tag as proof of
  the bytes without its digest.
- Promotion into `main` is repository-`beta` only and requires current `main`
  ancestry (`Main Promotion Guard`). Reconcile direct `main` fixes back to
  `beta`; do not bypass the guard in ordinary work.
- Registry caches are branch-scoped and only for release builds. PRs read
  GitHub's cache from `beta` instead. Managed Buildx cleanup is
  ownership- and completed-run-attempt-scoped; do not add global Docker prune
  automation for CI recovery.
- `mypy-cache.yml` saves the mypy cache on `beta` pushes, and the image layers
  that pull requests build the backend checks from. Pull requests and
  `main` release runs can restore only caches of their own ref, base or default
  branch, so no other run can provide one. Keep its image target, command and
  cache key equal to backend analysis in `quality.yml`; a contract test compares
  them. It is separate from `build-container.yml`, so it cannot block a
  promotion. A changed `prisma/schema.prisma` still costs one slow type check,
  because it regenerates about 50 MB of client types. Build servers need `zstd`
  to read the mypy cache; without it release type checks take 20 to 40 minutes more.
- The merge serializer is metadata-only, never executes PR code, and rebases at
  most one eligible, same-repository, auto-merge-enabled `beta` PR per run. It
  reads everything with the workflow token; only the update-branch mutation uses
  `PR_AUTOMATION_TOKEN`. The file is generated from the shared homelab-ops
  `ci-templates/merge-serializer` template: do not edit it by hand. Hold/skip:
  a PR with unknown merge state (after bounded retries) holds the queue; a
  behind PR is the candidate unless it has conflicts; an up-to-date PR is held
  while `CI Gate` (GitHub App 15368 only) is in flight or missing and skipped
  when it failed. Revalidation refuses dirty or unknown PRs before any update.
  Fork, conflicted, and `main` reconciliation PRs require manual handling.
  ragtime is public, so GitHub blocks the `pull_request_target` trigger unless
  a repository Actions event policy allows it. The policy's source of truth is
  homelab-ops `ci-templates/merge-serializer/policies/ragtime.json`; keep it
  in sync with the template's triggers. A `startup_failure` run with no jobs
  usually means that policy is missing or wrong.
- `docker/scripts/install_restic.py` is the pinned version, checksum, and download
  timeout source for both runtime and test packaging. Keep its use aligned in
  `docker/Dockerfile` and `docker/Dockerfile.runtime`; do not duplicate an
  unpinned installer. Update `docker/Dockerfile.runtime`'s literal Restic version
  assertion when changing the pinned version.
- `runtime-history-test` is a manual additional target, not invoked by CI Gate,
  `bash tests/run_all_tests.sh`, or the final runtime build. Its `COPY tests/...`
  input list and `pytest` list in `docker/Dockerfile.runtime` must remain
  explicit and synchronized when history coverage changes. Retain real Linux
  Restic, Landlock, and minimal-import coverage rather than replacing it with
  host-only simulations.
  Run it with `docker build --target runtime-history-test -f docker/Dockerfile.runtime .`.
- The test/runtime-manager setting is literally `RUNTIME_MANAGER_URL` (not
  `USERSPACE_RUNTIME_MANAGER_URL`): `userspace_runtime_manager_url` aliases it
  and defaults to `http://runtime:8090`. Tests may patch the settings attribute or
  set the environment empty for an intentionally absent manager. After the
  controller activation marker, a disabled manager returns 503 rather than
  falling back. Keep CI references portable: no personal absolute Docker paths or
  local image tags.
