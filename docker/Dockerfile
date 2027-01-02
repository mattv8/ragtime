# syntax=docker/dockerfile:1.7

# Dependency-image arguments deliberately default to local stages. This keeps
# ordinary and legacy local builds self-contained; CI can replace them with
# immutable Harbor digest references.
ARG FRONTEND_DEPS_IMAGE=frontend-deps
ARG PYTHON_CI_DEPS_IMAGE=python-ci-deps
ARG PRODUCTION_DEPS_IMAGE=production-deps

# =============================================================================
# Exportable dependency stages. These contain manifests, dependencies and
# generated Prisma schema only--never application, test, workflow or helper
# source. They are published by base-images.yml for linux/amd64 CI builds.
# =============================================================================
FROM node:24-alpine3.22 AS frontend-deps
WORKDIR /frontend
COPY ragtime/frontend/package.json ragtime/frontend/package-lock.json ./
RUN --mount=type=cache,id=ragtime-npm-cache,target=/root/.npm,sharing=locked \
    npm ci --loglevel=error

FROM python:3.12-slim-trixie AS python-builder
ARG DEBIAN_FRONTEND=noninteractive
ARG LEGACY_CPU=0
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" ORT_DISABLE_TELEMETRY=1
COPY pyproject.toml /tmp/pyproject.toml
COPY docker/scripts/install_deps_from_pyproject.py /tmp/install_deps_from_pyproject.py
RUN --mount=type=cache,id=ragtime-pip-cache,target=/root/.cache/pip,sharing=locked \
    python /tmp/install_deps_from_pyproject.py /tmp/pyproject.toml app /tmp/requirements.app.txt && \
    if [ "$LEGACY_CPU" = "1" ]; then \
        python /tmp/install_deps_from_pyproject.py /tmp/pyproject.toml legacy /tmp/requirements.legacy.txt && \
        python /tmp/install_deps_from_pyproject.py /tmp/pyproject.toml legacy-constraints /tmp/constraints.legacy.txt && \
        pip install -c /tmp/constraints.legacy.txt -r /tmp/requirements.app.txt && \
        pip install --force-reinstall --no-deps -r /tmp/requirements.legacy.txt && \
        python -c "from importlib.metadata import version; assert version('faiss-cpu') == '1.13.0', version('faiss-cpu'); import faiss; print('legacy faiss-cpu import ok', version('faiss-cpu'))"; \
    else \
        pip install -r /tmp/requirements.app.txt; \
    fi && \
    python -c "import anydoc, chonkie; assert callable(anydoc.to_markdown_bytes); assert anydoc.format_from_extension('csv') is not None"

FROM python-builder AS python-ci-deps
ENV PYTHONPATH=/ragtime \
    INDEX_DATA_PATH=/tmp/ragtime-data \
    PYTHONPYCACHEPREFIX=/tmp/pycache \
    PATH="/opt/venv/bin:$PATH"
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    jq \
    nodejs \
    npm \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,id=ragtime-pip-cache,target=/root/.cache/pip,sharing=locked \
    python /tmp/install_deps_from_pyproject.py /tmp/pyproject.toml test /tmp/requirements.test.txt && \
    pip install -r /tmp/requirements.test.txt
RUN --mount=type=cache,id=ragtime-npm-cache,target=/root/.npm,sharing=locked \
    npm install --global jscpd@4.0.5
RUN command -v ruff >/dev/null && python -m ruff --version && \
    python -m mypy --version && python -m pyright --version && jq --version && jscpd --version
WORKDIR /ragtime
RUN ln -s /opt/venv /ragtime/.venv
COPY prisma/schema.prisma /ragtime/prisma/schema.prisma
RUN --mount=type=cache,id=ragtime-prisma-cache,target=/root/.cache/prisma-python,sharing=locked \
    python -m prisma generate

FROM python:3.12-slim-trixie AS production-deps
ARG LEGACY_CPU=0
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/ragtime \
    PATH="/opt/venv/bin:$PATH"
COPY --from=python-builder /opt/venv /opt/venv
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends \
    curl tini dos2unix git gnupg docker.io libmagic1t64 openssl openssh-client rsync \
    nfs-common cifs-utils smbclient libnfs14 libnfs-utils libnfs-dev \
    tesseract-ocr libraw-dev \
    && curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc | gpg --dearmor -o /usr/share/keyrings/postgresql.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/postgresql.gpg] http://apt.postgresql.org/pub/repos/apt $(. /etc/os-release && echo \"$VERSION_CODENAME\")-pgdg main" > /etc/apt/sources.list.d/pgdg.list \
    && apt-get update && apt-get install -y --no-install-recommends postgresql-client-18 \
    && rm -rf /var/lib/apt/lists/* && apt-get clean
# Node runtime for the frontend npm ci and the Claude Code CLI. Normal images need
# Node >=22 (NodeSource 22.x, matching docker/Dockerfile.dev); LEGACY_CPU=1 keeps the
# distro Node 20 that the legacy 2.1.112 CLI was validated against.
RUN if [ "$LEGACY_CPU" = "1" ]; then \
        apt-get update && apt-get install -y --no-install-recommends nodejs npm && \
        rm -rf /var/lib/apt/lists/*; \
    else \
        curl -fsSL https://deb.nodesource.com/setup_22.x | bash - && \
        apt-get install -y --no-install-recommends nodejs && \
        rm -rf /var/lib/apt/lists/* && \
        node -e "if (Number(process.versions.node.split('.')[0]) < 22) process.exit(1)"; \
    fi && node --version && npm --version
RUN groupadd -r ragtime && useradd -r -g ragtime ragtime && \
    mkdir -p /ragtime/data/faiss_index /ragtime/ragtime/frontend && \
    chown -R ragtime:ragtime /ragtime
COPY --chown=ragtime:ragtime ragtime/frontend/package.json ragtime/frontend/package-lock.json /ragtime/ragtime/frontend/
RUN --mount=type=cache,id=ragtime-npm-cache,target=/root/.npm,sharing=locked \
    cd /ragtime/ragtime/frontend && npm ci --loglevel=error && npx playwright install --with-deps chromium && \
    chown -R ragtime:ragtime /ragtime/ragtime/frontend
# Claude Code pin: 2.1.290 is the minimum version supporting the structured-output
# transport. LEGACY_CPU=1 deliberately keeps 2.1.112 for CPU-only compatibility;
# do not replace it with the modern binary without validating that hardware.
RUN --mount=type=cache,id=ragtime-npm-cache,target=/root/.npm,sharing=locked \
    if [ "$LEGACY_CPU" = "1" ]; then npm install -g @anthropic-ai/claude-code@2.1.112; \
    else npm install -g @anthropic-ai/claude-code@2.1.290; fi && claude --version

# =============================================================================
# Source assembly and CI gates. A selected external CI base already contains a
# generated client for the same schema hash, so this path never regenerates it.
# =============================================================================
FROM python:3.12-slim-trixie AS local-search-assets
WORKDIR /build
COPY desktop/packaging/inputs.py desktop/packaging/sources.json desktop/packaging/
COPY docker/scripts/install_local_search.py docker/scripts/
RUN python -B -m docker.scripts.install_local_search install

# Separate x86-64 build input: the GPU wheel provides both CUDA and CPU.
FROM local-search-assets AS cuda-wheels
COPY docker/scripts/build_cuda_magika.py docker/scripts/
COPY desktop/packaging/locks/cuda/linux-x64.txt /build/cuda.txt
COPY desktop/packaging/license_texts/7bc733829f16663593865344541c6dcc433beb6b6b555c8f86a43e9b399993cf.txt \
     desktop/packaging/license_texts/72252f605ac294801478d64458b0e260a39c956ff1223e1c97f7512220ff6443.txt \
     desktop/packaging/license_texts/cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30.txt /build/licenses/
RUN test "$(uname -m)" = x86_64 && \
    python -B -m docker.scripts.build_cuda_magika && \
    echo 'magika==0.6.3+ragtime.cuda --hash=sha256:60d22cb0e85ba7f2c0c39b83941f6f2dc3b672f94dd5c5c64ab777b17af3d3a6' > /build/magika.txt && \
    pip download --no-deps --only-binary=:all: --require-hashes -r cuda.txt -d /wheelhouse && \
    cd /build/licenses && for file in *.txt; do echo "${file%.txt}  $file" | sha256sum -c -; done

FROM mcr.microsoft.com/dotnet/sdk:8.0 AS solidworks-host-build
WORKDIR /dotnet
COPY dotnet/ ./
RUN --mount=type=cache,id=ragtime-sw-nuget,target=/root/.nuget/packages,sharing=locked \
    dotnet restore RagtimeSolidWorks.sln --locked-mode && \
    dotnet build RagtimeSolidWorks.sln -c Release --no-restore && \
    bash build-host-zip.sh /solidworks-artifacts

FROM solidworks-host-build AS solidworks-host-test
RUN --mount=type=cache,id=ragtime-sw-nuget,target=/root/.nuget/packages,sharing=locked \
    dotnet restore RagtimeSolidWorks.sln --locked-mode && \
    dotnet test RagtimeSolidWorks.sln -c Release --no-restore

FROM ${FRONTEND_DEPS_IMAGE} AS frontend-base
COPY ragtime/frontend/ ./

FROM frontend-base AS frontend-builder
ARG ENVIRONMENT=main
ARG APP_VERSION=dev
ENV VITE_RAGTIME_ENVIRONMENT=${ENVIRONMENT} VITE_RAGTIME_VERSION=${APP_VERSION}
RUN npm run build

FROM frontend-base AS frontend-format-check
RUN npm run format:check

FROM frontend-base AS frontend-lint
ARG ESLINT_SCOPE=all
RUN set -eu; case "$ESLINT_SCOPE" in \
    all) npm run lint -- --max-warnings 0 ;; \
    none) echo "Skipping ESLint: no changed frontend files matched selector." ;; \
    files:*) node -e "const { spawnSync } = require('node:child_process'); const prefix = 'ragtime/frontend/'; const scope = process.env.ESLINT_SCOPE || 'all'; const paths = Buffer.from(scope.slice('files:'.length), 'base64').toString('utf8').split('\\0').filter(Boolean); if (!paths.length) process.exit(0); const frontendPaths = paths.map((path) => { if (!path.startsWith(prefix)) { console.error('Unsupported ESLINT_SCOPE path: ' + path); process.exit(1); } return path.slice(prefix.length); }); const result = spawnSync('./node_modules/.bin/eslint', [...frontendPaths, '--max-warnings', '0'], { stdio: 'inherit' }); process.exit(result.status ?? 1);" ;; \
    *) echo "Unsupported ESLINT_SCOPE: $ESLINT_SCOPE" >&2; exit 1 ;; esac

FROM frontend-base AS frontend-test
RUN npm run test

FROM ${PYTHON_CI_DEPS_IMAGE} AS python-ci-base
ARG TARGETARCH
# Code language detection loads ONNX Runtime, which reports to Microsoft by default.
ENV ORT_DISABLE_TELEMETRY=1
WORKDIR /ragtime
COPY docker/scripts/install_restic.py /tmp/install_restic.py
RUN python /tmp/install_restic.py --arch "${TARGETARCH}"
COPY docker/scripts/install_tree_sitter_grammars.py /tmp/install_tree_sitter_grammars.py
RUN python /tmp/install_tree_sitter_grammars.py
COPY docker/licenses/tree-sitter-grammars.txt /opt/ragtime/tree-sitter-language-pack/LICENSES.txt
ENV TIKTOKEN_CACHE_DIR=/opt/ragtime/tiktoken
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"
COPY --from=local-search-assets /build/ /ragtime/
COPY --from=local-search-assets /opt/ragtime/models/ /opt/ragtime/models/
RUN --network=none python -m docker.scripts.install_local_search verify
COPY pyproject.toml .jscpd.json /ragtime/
COPY docker/Dockerfile docker/Dockerfile.dev docker/Dockerfile.runtime docker/Dockerfile.storage /ragtime/docker/
COPY docker/entrypoint.sh docker/entrypoint.runtime.sh /ragtime/docker/
COPY .openchamber/project.json /ragtime/.openchamber/project.json
COPY .vscode/tasks.json /ragtime/.vscode/tasks.json
COPY docker/scripts/ /ragtime/docker/scripts/
COPY docker/buildkitd.ci.toml /ragtime/docker/buildkitd.ci.toml
COPY docker/licenses/ /ragtime/docker/licenses/
COPY scripts/ /ragtime/scripts/
COPY prisma/ /ragtime/prisma/
COPY typings/ /ragtime/typings/
COPY ragtime/ /ragtime/ragtime/
COPY runtime/ /ragtime/runtime/
COPY tests/ /ragtime/tests/
# The desktop startup contract checks the shell and service stop budgets together.
COPY desktop/src-tauri/src/supervisor.rs /ragtime/desktop/src-tauri/src/
COPY dotnet/tests/Ragtime.SolidWorks.Core.Tests/CopyFileIdentityTests.cs \
    dotnet/tests/Ragtime.SolidWorks.Core.Tests/DocumentCopyTests.cs \
    dotnet/tests/Ragtime.SolidWorks.Core.Tests/PendingFileTests.cs \
    /ragtime/dotnet/tests/Ragtime.SolidWorks.Core.Tests/
COPY desktop/packaging/tests/net48/Ragtime.SolidWorks.Core.Tests.csproj /ragtime/desktop/packaging/tests/net48/
# tests/test_solidworks_protocol.py checks the host's request limit against Ragtime's.
COPY dotnet/src/Ragtime.SolidWorks.Core/Wire/CallRequestArgument.cs /ragtime/dotnet/src/Ragtime.SolidWorks.Core/Wire/
# tests/test_solidworks_guidance.py checks guidance operation names and script members against the agent.
COPY dotnet/src/Ragtime.SolidWorks.Core/Operations/OperationCatalog.cs /ragtime/dotnet/src/Ragtime.SolidWorks.Core/Operations/
COPY dotnet/src/Ragtime.SolidWorks.Scripting/ScriptContext.cs /ragtime/dotnet/src/Ragtime.SolidWorks.Scripting/
COPY .github/actions/ /ragtime/.github/actions/
COPY .github/workflows/ /ragtime/.github/workflows/

FROM python-ci-base AS python-compile-check
RUN mkdir -p "$INDEX_DATA_PATH" && python -m compileall ragtime/userspace/runtime_service.py runtime/manager runtime/main.py
FROM python-ci-base AS python-ruff-check
RUN python -m ruff check --select E9,F821,F822,F823 ragtime runtime tests scripts/benchmark_native_search.py desktop/packaging/inputs.py
FROM python-ci-base AS python-ruff-style-check
RUN python -m ruff format --check docker/scripts ragtime runtime tests scripts/benchmark_native_search.py desktop/packaging/inputs.py && \
    python -m ruff check --select I docker/scripts ragtime runtime tests scripts/benchmark_native_search.py desktop/packaging/inputs.py && \
    python docker/scripts/fix_inline_imports.py docker --check && python docker/scripts/fix_inline_imports.py ragtime --check && \
    python docker/scripts/fix_inline_imports.py runtime --check && python docker/scripts/fix_inline_imports.py tests --check

# Fast style checks intentionally remain independent of the heavyweight CI
# dependency image so they do not pull application/test dependencies.
FROM python:3.12-slim-trixie AS python-quality-base
ENV INDEX_DATA_PATH=/tmp/ragtime-data PYTHONPYCACHEPREFIX=/tmp/pycache
WORKDIR /ragtime
COPY pyproject.toml /ragtime/pyproject.toml
RUN RUFF_REQUIREMENT="$(python -c 'import tomllib; from pathlib import Path; dependencies = tomllib.loads(Path("pyproject.toml").read_text())["project"]["optional-dependencies"]["test"]; print(next(dependency for dependency in dependencies if dependency.lower().startswith("ruff")))')" && \
    python -m pip install --no-cache-dir "$RUFF_REQUIREMENT"
COPY docker/scripts/ /ragtime/docker/scripts/
COPY ragtime/ /ragtime/ragtime/
COPY runtime/ /ragtime/runtime/
COPY tests/ /ragtime/tests/
COPY scripts/desktop_ci.py scripts/desktop_ci_window.py scripts/benchmark_native_search.py /ragtime/scripts/
COPY desktop/packaging/inputs.py /ragtime/desktop/packaging/
FROM python-quality-base AS python-quality-check
ARG RUFF_SCOPE=all
RUN python docker/scripts/run_scoped_ruff.py && mkdir -p "$INDEX_DATA_PATH" && \
    python -m compileall ragtime/userspace/runtime_service.py runtime/manager runtime/main.py && \
    python docker/scripts/fix_inline_imports.py docker --check && python docker/scripts/fix_inline_imports.py ragtime --check && \
    python docker/scripts/fix_inline_imports.py runtime --check && python docker/scripts/fix_inline_imports.py tests --check
FROM python-ci-base AS python-duplicate-check
RUN jscpd --config .jscpd.json ragtime runtime tests
FROM python-ci-base AS python-mypy-check
ARG MYPY_SCOPE=all
RUN --mount=type=cache,id=ragtime-mypy-cache,target=/ragtime/.mypy_cache/3.12,sharing=locked python docker/scripts/run_scoped_mypy.py
FROM python-ci-base AS python-pyright-check
RUN python -m pyright --pythonpath .venv/bin/python
# Serial pytest: xdist workers each re-collect the suite and re-import heavy modules,
# which exhausts 6 GiB CI runners. Keep -n for ample-memory local hosts only.
FROM python-ci-base AS python-pytest
RUN mkdir -p "$INDEX_DATA_PATH" && python -m pytest tests
FROM python-ci-base AS python-test
ARG MYPY_SCOPE=all
RUN mkdir -p "$INDEX_DATA_PATH" && python -m compileall ragtime/userspace/runtime_service.py runtime/manager runtime/main.py && \
    python -m ruff check --select E9,F821,F822,F823 ragtime runtime tests scripts/benchmark_native_search.py desktop/packaging/inputs.py && \
    python -m ruff format --check docker/scripts ragtime runtime tests scripts/benchmark_native_search.py desktop/packaging/inputs.py && \
    python -m ruff check --select I docker/scripts ragtime runtime tests scripts/benchmark_native_search.py desktop/packaging/inputs.py && \
    python docker/scripts/fix_inline_imports.py docker --check && \
    python docker/scripts/fix_inline_imports.py ragtime --check && python docker/scripts/fix_inline_imports.py runtime --check && \
    python docker/scripts/fix_inline_imports.py tests --check && jscpd --config .jscpd.json ragtime runtime tests
RUN --mount=type=cache,id=ragtime-mypy-cache,target=/ragtime/.mypy_cache/3.12,sharing=locked python docker/scripts/run_scoped_mypy.py
# Serial, for the same memory reason as python-pytest above.
RUN python -m pyright --pythonpath .venv/bin/python && python -m pytest tests

# The production assembly intentionally regenerates Prisma after copying the
# current schema and migrations; production-deps contains no application source.
FROM ${PRODUCTION_DEPS_IMAGE} AS production
ARG LEGACY_CPU=0
WORKDIR /ragtime
ENV ORT_DISABLE_TELEMETRY=1
COPY --from=local-search-assets /opt/ragtime/models/ /opt/ragtime/models/
RUN --network=none --mount=type=bind,from=local-search-assets,source=/build,target=/build \
    cd /build && python -B -m docker.scripts.install_local_search verify
# Code indexing must not download grammars or the token vocabulary at run time.
COPY docker/scripts/install_tree_sitter_grammars.py /tmp/install_tree_sitter_grammars.py
RUN python /tmp/install_tree_sitter_grammars.py
COPY docker/licenses/tree-sitter-grammars.txt /opt/ragtime/tree-sitter-language-pack/LICENSES.txt
ENV TIKTOKEN_CACHE_DIR=/opt/ragtime/tiktoken
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"
COPY --chown=ragtime:ragtime prisma/ /ragtime/prisma/
RUN python -m prisma generate && chown -R ragtime:ragtime /ragtime/prisma
COPY --chown=ragtime:ragtime ragtime/ /ragtime/ragtime/
COPY --chown=ragtime:ragtime runtime/ /ragtime/runtime/
COPY --chown=ragtime:ragtime scripts/chat_branch_fixture.py /ragtime/scripts/chat_branch_fixture.py
COPY --from=frontend-builder --chown=ragtime:ragtime /frontend/dist /ragtime/ragtime/frontend/dist/
COPY --from=solidworks-host-build --chown=ragtime:ragtime /solidworks-artifacts/ /opt/ragtime/solidworks-host/
COPY docker/entrypoint.sh /entrypoint.sh
COPY docker/scripts/backup-restore.sh /docker-scripts/backup-restore.sh
COPY docker/scripts/init-pgvector.sh /docker-scripts/init-pgvector.sh
COPY docker/scripts/functions.sh /docker-scripts/functions.sh
COPY docker/scripts/export.sh /docker-scripts/export.sh
COPY docker/scripts/import.sh /docker-scripts/import.sh
RUN dos2unix /entrypoint.sh /docker-scripts/backup-restore.sh /docker-scripts/init-pgvector.sh /docker-scripts/functions.sh /docker-scripts/export.sh /docker-scripts/import.sh && \
    chmod +x /entrypoint.sh /docker-scripts/backup-restore.sh /docker-scripts/init-pgvector.sh /docker-scripts/functions.sh /docker-scripts/export.sh /docker-scripts/import.sh && \
    ln -sf /docker-scripts/backup-restore.sh /usr/local/bin/backup && ln -sf /docker-scripts/backup-restore.sh /usr/local/bin/restore && \
    ln -sf /docker-scripts/export.sh /usr/local/bin/export && ln -sf /docker-scripts/import.sh /usr/local/bin/import && \
    mkdir -p /run/ragtime-keystore && chown ragtime:ragtime /run/ragtime-keystore
ARG APP_VERSION=dev
LABEL maintainer="elastropy.com" description="Ragtime - OpenAI-compatible RAG server with tool calling and indexer" version="${APP_VERSION}"
# Claude Code CLI login lives on the persisted /data volume so container recreation keeps it.
ENV RAGTIME_VERSION=${APP_VERSION} RAGTIME_LEGACY_CPU=${LEGACY_CPU} \
    OBJECT_STORAGE_KEY_EXPORT_PATH=/run/ragtime-keystore/.encryption_key \
    CLAUDE_CONFIG_DIR=/data/_claude_code
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 CMD ["curl", "-f", "http://localhost:8000/health"]
ENTRYPOINT ["tini", "--", "/entrypoint.sh"]
CMD ["uvicorn", "ragtime.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Optional Linux/amd64 image. Hosts supply the NVIDIA driver, CUDA 13 and cuDNN 9;
# the network-isolated build must still embed using CPU without any of them.
FROM production AS production-cuda
COPY --from=cuda-wheels /build/licenses/ /opt/ragtime/licenses/
COPY --from=cuda-wheels /build/cuda.txt /build/magika.txt /opt/ragtime/licenses/
RUN --network=none --mount=type=bind,from=cuda-wheels,source=/wheelhouse,target=/wheelhouse \
    --mount=type=bind,from=local-search-assets,source=/build,target=/build \
    test "$RAGTIME_LEGACY_CPU" = 0 && cd /build && \
    pip uninstall -y onnxruntime magika && \
    pip install --no-index --no-deps --find-links=/wheelhouse --require-hashes \
        -r /opt/ragtime/licenses/cuda.txt -r /opt/ragtime/licenses/magika.txt && \
    pip check && \
    python -B -c "import onnxruntime as ort; ort.disable_telemetry_events(); assert 'CUDAExecutionProvider' in ort.get_available_providers(); from magika import Magika; assert Magika().identify_bytes(b'print(42)\n' * 128).output.label" && \
    python -B -m docker.scripts.install_local_search verify

# Keep an unqualified build on the standard CPU image.
FROM production AS default
