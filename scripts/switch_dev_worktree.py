#!/usr/bin/env python3
"""Switch the local development Compose code mounts between registered worktrees.

This deliberately owns only host orchestration. Migration reconciliation is
performed by worktree_migrations.py in an ephemeral target application image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

CODE_SERVICES = ("ragtime", "runtime", "runtime-s3")
DEPENDENCIES = ("ragtime-db", "searxng")
CONTAINERS = {service: f"{service}-dev" for service in (*CODE_SERVICES, *DEPENDENCIES)}
DEV_DATABASE = re.compile(r"postgresql(?:\+[^:]+)?://[^@]+@ragtime-db:5432/ragtime(?:\?[^\s]*)?")
READY_TIMEOUT = 300


class SwitchRefusal(RuntimeError):
    """A safe precondition refusal (rather than a failed mutation)."""


class Runner:
    def run(self, args: Sequence[str], *, capture: bool = False, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(list(args), text=True, capture_output=capture, check=check)


@dataclass(frozen=True)
class Worktree:
    path: Path
    head: str
    branch: str
    dirty: bool
    active: bool


def worktree_labels(item: Worktree) -> tuple[str, str]:
    return "dirty" if item.dirty else "clean", "active" if item.active else "inactive"


def code_label(item: Worktree | None) -> str:
    if item is None:
        return "unknown"
    if item.branch == "detached":
        return f"detached@{item.head[:12]}"
    return item.branch


def listener_port(value: object, variable: str) -> int:
    text = str(value)
    if not re.fullmatch(r"[1-9][0-9]{0,4}", text) or int(text) > 65535:
        raise SwitchRefusal(f"set {variable} to one port between 1 and 65535 without leading zeros in the primary .env")
    return int(text)


def print_error(message: str) -> None:
    """Print a host-side error with terminal-only emphasis."""
    color_enabled = sys.stderr.isatty() and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"
    if color_enabled:
        message = f"\033[1;31m{message}\033[0m"
    print(message, file=sys.stderr)


def git(runner: Runner, root: Path, *args: str) -> str:
    return runner.run(["git", "-C", str(root), *args], capture=True).stdout.strip()


def repository_root(runner: Runner, script: Path) -> Path:
    """Return the primary checkout, even when this launcher lives in a linked tree."""
    common = Path(git(runner, script.parent, "rev-parse", "--path-format=absolute", "--git-common-dir"))
    if common.name != ".git":
        raise SwitchRefusal(f"unexpected Git common directory: {common}")
    return common.parent.resolve()


def is_compose_worktree(path: Path) -> bool:
    return (path / "docker/docker-compose.dev.yml").is_file() and (path / "prisma/schema.prisma").is_file()


def worktrees(
    runner: Runner,
    root: Path,
    active_source: str = "",
    *,
    eligible: Callable[[Path], bool] | None = None,
    is_active: Callable[[Path], bool] | None = None,
) -> list[Worktree]:
    is_eligible = eligible or is_compose_worktree
    raw = git(runner, root, "worktree", "list", "--porcelain")
    records: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for line in raw.splitlines() + [""]:
        if not line:
            if current:
                records.append(current)
            current = {}
        elif " " in line:
            key, value = line.split(" ", 1)
            current[key] = value
        else:
            current[line] = ""
    result = []
    for record in records:
        path = Path(record["worktree"]).resolve()
        if not is_eligible(path):
            continue
        branch = record.get("branch", "detached")
        if branch.startswith("refs/heads/"):
            branch = branch.removeprefix("refs/heads/")
        dirty = bool(git(runner, path, "status", "--porcelain"))
        active = is_active(path) if is_active else active_source == str(path / "ragtime")
        result.append(Worktree(path, record.get("HEAD", "unknown"), branch, dirty, active))
    return result


def fingerprint_target(target: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((target / "prisma").rglob("*")):
        if path.is_file() and path.name in {"schema.prisma", "migration.sql", "down.sql", "migration_lock.toml"}:
            digest.update(str(path.relative_to(target)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def yaml_quote(value: str) -> str:
    return json.dumps(value)


def storage_mounts(config: dict[str, Any]) -> dict[str, tuple[str, str, bool]] | None:
    """Return the one named credential volume shared by ragtime and runtime-s3."""
    services = config.get("services")
    if not isinstance(services, dict):
        raise SwitchRefusal("target Compose model has no services")
    runtime_s3 = services.get("runtime-s3")
    if runtime_s3 is None:
        return None
    if not isinstance(runtime_s3, dict) or not isinstance(services.get("ragtime"), dict):
        raise SwitchRefusal("target Compose has invalid ragtime or runtime-s3 service metadata")

    def named_volumes(service: dict[str, Any], name: str) -> dict[str, list[tuple[str, bool]]]:
        volumes = service.get("volumes", [])
        if not isinstance(volumes, list):
            raise SwitchRefusal(f"target Compose {name} volumes are invalid")
        result: dict[str, list[tuple[str, bool]]] = {}
        for mount in volumes:
            if not isinstance(mount, dict) or mount.get("type") != "volume":
                continue
            source, destination, read_only = mount.get("source"), mount.get("target"), mount.get("read_only", False)
            if not isinstance(source, str) or not source or not isinstance(destination, str) or not destination or not isinstance(read_only, bool):
                raise SwitchRefusal(f"target Compose {name} named volume metadata is invalid")
            result.setdefault(source, []).append((destination, read_only))
        return result

    ragtime = named_volumes(services["ragtime"], "ragtime")
    runtime_s3_volumes = named_volumes(runtime_s3, "runtime-s3")
    shared = set(ragtime) & set(runtime_s3_volumes)
    if len(shared) != 1:
        raise SwitchRefusal("target Compose runtime-s3 must share exactly one named credential volume with ragtime")
    source = shared.pop()
    if len(ragtime[source]) != 1 or len(runtime_s3_volumes[source]) != 1:
        raise SwitchRefusal("target Compose shared credential volume mounts are ambiguous")
    return {
        "ragtime": (source, *ragtime[source][0]),
        "runtime-s3": (source, *runtime_s3_volumes[source][0]),
    }


def write_override(path: Path, primary: Path, target: Path, *, storage: dict[str, tuple[str, str, bool]] | None) -> None:
    """Replace only bind lists that must stay primary-anchored.

    Target Compose remains the project directory so all code/build relative paths
    resolve from the selected checkout. Named volumes are preserved verbatim.

    The ragtime volume list must mirror docker/docker-compose.dev.yml; verify()
    re-checks only the code and /data mounts afterwards.
    """
    data = primary / ".data"
    env = primary / ".env"
    storage_key_mount = ""
    if storage:
        source, destination, read_only = storage["ragtime"]
        storage_key_mount = f"      - {source}:{destination}{':ro' if read_only else ''}\n"
    content = (
        "services:\n"
        "  ragtime:\n"
        "    env_file: !override\n      - " + yaml_quote(str(env)) + "\n"
        "    volumes: !override\n"
        f"      - {yaml_quote(str(target / 'ragtime') + ':/ragtime/ragtime')}\n"
        f"      - {yaml_quote(str(target / 'tests') + ':/ragtime/tests:ro')}\n"
        f"      - {yaml_quote(str(target / 'scripts') + ':/ragtime/scripts:ro')}\n"
        "      - ragtime-node-modules:/ragtime/ragtime/frontend/node_modules\n"
        f"      - {yaml_quote(str(target / 'prisma') + ':/ragtime/prisma:ro')}\n"
        f"      - {yaml_quote(str(target / 'dotnet' / 'artifacts') + ':/opt/ragtime/solidworks-host:ro')}\n"
        f"      - {yaml_quote(str(target / 'runtime') + ':/ragtime/runtime')}\n"
        f"      - {yaml_quote(str(data) + ':/data')}\n"
        f"{storage_key_mount}"
        "      - ${DOCKER_SOCKET_PATH:-/var/run/docker.sock}:/var/run/docker.sock\n"
        "      - ~/.ssh:/root/.ssh:ro\n"
        "      - ./scripts:/docker-scripts:ro\n"
        "  runtime:\n    volumes: !override\n"
        f"      - {yaml_quote(str(target / 'runtime') + ':/runtime/runtime')}\n"
        f"      - {yaml_quote(str(data) + ':/data')}\n"
    )
    if storage:
        source, destination, read_only = storage["runtime-s3"]
        content += (
            f"  runtime-s3:\n    volumes: !override\n      - {yaml_quote(str(data) + ':/data')}\n      - {source}:{destination}{':ro' if read_only else ''}\n"
        )
    path.write_text(content, encoding="utf-8")


class Switcher:
    def __init__(self, runner: Runner, primary: Path, target: Worktree, dry_run: bool, *, outgoing: Worktree | None = None) -> None:
        self.runner, self.primary, self.target, self.dry_run = runner, primary, target, dry_run
        self.outgoing = outgoing
        self.state_root = primary / ".data/worktree-switch"
        self.run_root = self.state_root / "runs" / str(uuid.uuid4())
        self.override = self.run_root / "compose.override.yml"
        self.lock = self.state_root / "switch.lock"
        self.stopped: list[tuple[str, str]] = []
        self.apply_started = False
        self.project = ""
        self.services: list[str] = []
        self.stop_services: list[str] = []
        self.sources: list[Path] = []
        self.initial_fingerprint = ""
        self.helper_name = f"worktree-switch-{self.run_root.name}"
        self.helper_started = False
        self.db_volume = ""
        self.target_config: dict[str, Any] = {}
        self.existing: dict[str, dict[str, Any]] = {}
        self.image_ids: dict[str, str] = {}
        self.api_url = "http://localhost:8000"
        self.vite_url = "http://localhost:8001"
        self.app_url = "unavailable"

    def compose(self, *, override: bool = True) -> list[str]:
        root = self.target.path
        compose_file = root / "docker/docker-compose.dev.yml"
        command = [
            "docker",
            "compose",
            *(["--project-name", self.project] if self.project else []),
            "--project-directory",
            str(root / "docker"),
            "--env-file",
            str(self.primary / ".env"),
            "--file",
            str(compose_file),
        ]
        if override:
            command += ["--file", str(self.override)]
        return command

    def output(self, args: Sequence[str]) -> str:
        return self.runner.run(args, capture=True).stdout.strip()

    def inspect(self, container: str) -> dict[str, Any]:
        payload = json.loads(self.output(["docker", "inspect", container]))
        if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
            raise SwitchRefusal(f"invalid Docker inspect payload for {container}")
        return payload[0]

    def require_local_docker(self) -> None:
        host = os.environ.get("DOCKER_HOST", "")
        if host and not host.startswith("unix://"):
            raise SwitchRefusal("refusing remote DOCKER_HOST; switcher is local-development only")
        context = self.output(["docker", "context", "show"])
        if context not in {"default", "colima", "desktop-linux"}:
            raise SwitchRefusal(f"refusing non-local Docker context: {context}")
        endpoint = self.output(["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}", context])
        if not endpoint.startswith("unix://"):
            raise SwitchRefusal("development stack requires a local Docker socket")

    def validate(self, action: str = "switch") -> None:
        self.require_local_docker()
        if not (self.primary / ".env").is_file():
            raise SwitchRefusal(f"configure {self.primary / '.env'} from .env.example before starting")
        common = git(self.runner, self.primary, "rev-parse", "--path-format=absolute", "--git-common-dir")
        target_common = git(self.runner, self.target.path, "rev-parse", "--path-format=absolute", "--git-common-dir")
        if common != target_common:
            raise SwitchRefusal("target is not a registered worktree of this repository")
        registered = {item.path for item in worktrees(self.runner, self.primary)}
        if self.target.path not in registered:
            raise SwitchRefusal("target is not currently registered as a Git worktree")
        self.sources = sorted(registered - {self.primary, self.target.path})
        self.run_root.mkdir(parents=True)
        try:
            base_config = json.loads(self.output([*self.compose(override=False), "config", "--no-interpolate", "--format", "json"]))
            if not isinstance(base_config, dict):
                raise SwitchRefusal("target Compose model is invalid")
            self.project = base_config["name"]
            storage = storage_mounts(base_config)
            write_override(self.override, self.primary, self.target.path, storage=storage)
            config = json.loads(self.output([*self.compose(), "config", "--format", "json"]))
        except (subprocess.CalledProcessError, json.JSONDecodeError, KeyError) as error:
            raise SwitchRefusal("target Compose file is invalid; check PORT, API_PORT and RAGTIME_DEV_DB_PORT in the primary .env") from error
        available = config.get("services", {})
        if not {"ragtime", "runtime", *DEPENDENCIES}.issubset(available):
            raise SwitchRefusal("target Compose is missing a required development service")
        for service, name in CONTAINERS.items():
            if service in available and available[service].get("container_name") != name:
                raise SwitchRefusal(f"unexpected container name for {service}")
        self.db_volume = f"{self.project}_ragtime-db-data"
        db_mounts = available["ragtime-db"].get("volumes", [])
        if config.get("volumes", {}).get("ragtime-db-data", {}).get("name") != self.db_volume or not any(
            mount.get("type") == "volume" and mount.get("source") == "ragtime-db-data" and mount.get("target") == "/var/lib/postgresql" for mount in db_mounts
        ):
            raise SwitchRefusal("target Compose does not use the development database volume")
        target_environment = available["ragtime"].get("environment", [])
        if isinstance(target_environment, list):
            target_environment = dict(item.split("=", 1) for item in target_environment if "=" in item)
        if not DEV_DATABASE.fullmatch(str(target_environment.get("DATABASE_URL", ""))):
            raise SwitchRefusal("target Compose DATABASE_URL does not point at the existing development database")
        if action not in ("stop", "down"):
            backend = listener_port(target_environment.get("PORT", "8000"), "PORT")
            frontend = listener_port(target_environment.get("API_PORT", "8001"), "API_PORT")
            if frontend == backend:
                raise SwitchRefusal(f"API_PORT must differ from the internal backend port {backend}")
        self.services = [name for name in CODE_SERVICES if name in available]
        self.target_config = config
        self.initial_fingerprint = fingerprint_target(self.target.path)

    def inspect_stack(self, action: str) -> None:
        present = set(self.output(["docker", "ps", "--all", "--format", "{{.Names}}"]).splitlines())
        roots = {str(path / "docker") for path in (self.primary, self.target.path, *self.sources)}
        for service, name in CONTAINERS.items():
            if name not in present:
                continue
            details = self.inspect(name)
            labels = details["Config"]["Labels"]
            if (
                labels.get("com.docker.compose.project") != self.project
                or labels.get("com.docker.compose.service") != service
                or labels.get("com.docker.compose.project.working_dir") not in roots
            ):
                raise SwitchRefusal(f"{name} belongs to another Compose stack")
            if details["State"]["Running"] and f"{self.project}_default" not in details["NetworkSettings"]["Networks"]:
                raise SwitchRefusal(f"{name} is not on the expected development network")
            mounts = {mount["Destination"]: mount for mount in details.get("Mounts", [])}
            if service == "ragtime-db" and mounts.get("/var/lib/postgresql", {}).get("Name") != self.db_volume:
                raise SwitchRefusal("refusing non-development DB volume")
            if service == "ragtime" and not any(
                DEV_DATABASE.fullmatch(value.removeprefix("DATABASE_URL=")) for value in details["Config"]["Env"] if value.startswith("DATABASE_URL=")
            ):
                raise SwitchRefusal("ragtime-dev DATABASE_URL does not point at the development database")
            if service in ("ragtime", "runtime"):
                if mounts.get("/data", {}).get("Source") != str(self.primary / ".data"):
                    raise SwitchRefusal(f"{name} uses another checkout's data directory")
                mounted = mounts.get(f"/{service}/{service}", {}).get("Source")
                if action in ("restart", "stop", "down") and mounted != str(self.target.path / service):
                    raise SwitchRefusal(f"{name} belongs to a different worktree: {mounted}")
            self.existing[service] = details
        self.stop_services = [service for service in CODE_SERVICES if service in self.services or service in self.existing]

    def check_ports(self, action: str) -> None:
        # Docker can reserve ports inside a VM even when a host bind succeeds.
        owners: dict[int, str] = {}
        for line in self.output(["docker", "ps", "--format", "{{.Names}}\t{{.Ports}}"]).splitlines():
            name, _, bindings = line.partition("\t")
            for port in re.findall(r":(\d+)->\d+/tcp", bindings):
                owners[int(port)] = name
        requested: set[int] = set()
        for service, variable in (("ragtime-db", "RAGTIME_DEV_DB_PORT"), ("ragtime", "PORT")):
            current = next((port for port, owner in owners.items() if owner == CONTAINERS[service]), None)
            if service == "ragtime-db" and action == "switch" and current is not None:
                # Older worktrees still declare 5434. A code-only switch keeps
                # the existing database container and its published port.
                continue
            for binding in self.target_config["services"][service].get("ports", []):
                port = listener_port(binding.get("published"), variable)
                if port in requested:
                    raise SwitchRefusal(f"duplicate host port {port}; check {variable} in the primary .env")
                requested.add(port)
                owner = owners.get(port)
                if owner == CONTAINERS[service] and service in self.existing:
                    continue
                hint = f"set {variable} to a free port in {self.primary / '.env'}"
                if owner:
                    raise SwitchRefusal(f"port {port} is already published by {owner}; {hint}")
                if service == "ragtime-db" and current is not None:
                    raise SwitchRefusal(f"database is running on port {current}; stop the active dev stack before changing {variable}")
                try:
                    with socket.socket() as probe:
                        # Colima can retain closing browser connections after
                        # the forwarding listener itself has gone away.
                        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                        probe.bind((binding.get("host_ip") or "0.0.0.0", port))
                except OSError as error:
                    raise SwitchRefusal(f"port {port} is unavailable ({error}); {hint}") from error

    def database_identity(self) -> dict[str, str]:
        created = self.output(["docker", "volume", "inspect", "--format", "{{.CreatedAt}}", self.db_volume])
        if not created or created == "<no value>":
            raise SwitchRefusal(f"cannot identify development volume {self.db_volume}")
        return {"primary": str(self.primary), "volume": self.db_volume, "created": created}

    def record_database(self) -> None:
        temporary = self.run_root / "database.json"
        temporary.write_text(json.dumps(self.database_identity()) + "\n", encoding="utf-8")
        temporary.replace(self.state_root / "database.json")

    def check_retained_database(self) -> None:
        # Compose names the project after docker/, so unrelated clones can
        # share the same volume name even after all containers were removed.
        if "ragtime-db" in self.existing or self.db_volume not in self.output(["docker", "volume", "ls", "--format", "{{.Name}}"]).splitlines():
            return
        try:
            recorded = json.loads((self.state_root / "database.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            recorded = None
        if recorded != self.database_identity():
            raise SwitchRefusal(f"cannot verify retained database volume {self.db_volume} for {self.primary}; check its original checkout before starting")

    def ensure_dependencies(self, action: str) -> None:
        if self.dry_run:
            if not self.existing.get("ragtime-db", {}).get("State", {}).get("Running"):
                raise SwitchRefusal("development database is not running; run bash scripts/dev-stack.sh start first")
            return
        self.check_retained_database()
        self.check_ports(action)
        pending = []
        for service in DEPENDENCIES:
            state = self.existing.get(service, {}).get("State", {})
            if not state.get("Running"):
                pending.append(service)
                continue
            health = state.get("Health", {}).get("Status", "unknown")
            if health != "healthy":
                raise SwitchRefusal(f"{service} is running but health is {health}; check docker logs {CONTAINERS[service]} and retry when healthy")
        if pending:
            self.runner.run([*self.compose(), "up", "-d", "--no-deps", "--wait", "--wait-timeout", "120", *pending])
        db = self.inspect("ragtime-db-dev")
        if not any(m.get("Name") == self.db_volume and m.get("Destination") == "/var/lib/postgresql" for m in db["Mounts"]):
            raise SwitchRefusal("development DB volume changed during startup")
        self.record_database()

    def _lock_owner_alive(self, pid_text: str) -> bool:
        if not pid_text.isdigit():
            return True  # An unknown owner is treated as alive; refuse conservatively.
        try:
            os.kill(int(pid_text), 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        return True

    def acquire_lock(self) -> None:
        for reclaim_attempted in (False, True):
            try:
                self.lock.mkdir()
                (self.lock / "pid").write_text(str(os.getpid()), encoding="ascii")
                return
            except FileExistsError as error:
                try:
                    owner = (self.lock / "pid").read_text().strip()
                except OSError:
                    owner = ""
                if not reclaim_attempted and owner and not self._lock_owner_alive(owner):
                    print(f"Reclaiming stale switch lock left by exited pid {owner}.", file=sys.stderr)
                    try:
                        # Atomic rename: exactly one concurrent reclaimer wins;
                        # the loser retries mkdir and refuses if beaten to it.
                        self.lock.rename(self.run_root / "reclaimed-switch.lock")
                    except OSError:
                        pass
                    continue
                raise SwitchRefusal(f"another switch owns {self.lock} (pid {owner or 'unknown'})") from error

    def release_lock(self) -> None:
        try:
            owner = (self.lock / "pid").read_text().strip()
        except OSError:
            return
        if owner == str(os.getpid()):
            (self.lock / "pid").unlink(missing_ok=True)
            self.lock.rmdir()

    def helper(self, command: str, plan: Path) -> str:
        mounts = [
            "-v",
            f"{Path(__file__).resolve().parent}:/switch-tools:ro",
            "-v",
            f"{self.target.path}:/switch-target:ro",
            "-v",
            f"{self.primary}:/switch-primary:ro",
            "-v",
            f"{self.state_root}:/switch-state",
        ]
        for index, source in enumerate(self.sources):
            mounts += ["-v", f"{source / 'prisma'}:/switch-sources/{index}:ro"]
        args = [
            *self.compose(),
            "run",
            "-T",
            "--rm",
            "--name",
            self.helper_name,
            "--no-deps",
            "--entrypoint",
            "python",
            *mounts,
            "ragtime",
            "/switch-tools/worktree_migrations.py",
            command,
            "--plan",
            f"/switch-state/runs/{self.run_root.name}/plan.json",
        ]
        if command == "check":
            args += [
                "--target",
                "/switch-target/prisma",
                "--primary",
                "/switch-primary/prisma",
                "--state-root",
                "/switch-state",
                "--registry",
                "/switch-primary/scripts/worktree_down_migrations.json",
            ]
            for index in range(len(self.sources)):
                args += ["--source", f"/switch-sources/{index}"]
        try:
            self.helper_started = True
            result = self.output(args)
            self.helper_started = False
            return result
        except subprocess.CalledProcessError as error:
            # `check` deliberately uses exit 2 for a safe migration refusal,
            # while still returning its machine-readable diagnostics on stdout.
            if error.stderr:
                print(error.stderr.strip(), file=sys.stderr)
            if command == "check" and error.stdout:
                return error.stdout.strip()
            raise

    def assert_unchanged(self) -> None:
        if fingerprint_target(self.target.path) != self.initial_fingerprint:
            raise SwitchRefusal("target Prisma files changed during switch; rerun the full command")

    def build(self, action: str = "switch") -> None:
        options = ["--no-cache"] if action == "rebuild" else []
        self.runner.run([*self.compose(), "build", *options, *self.services])
        image_ids: dict[str, str] = {}
        for service in self.services:
            # Compose's `images` command describes existing containers, which
            # still use the outgoing image until activation recreates them.
            references = {line.strip() for line in self.output([*self.compose(), "config", "--images", service]).splitlines() if line.strip()}
            # `config --images SERVICE` includes dependencies. Select this
            # service's explicit ref or Compose default, never the first line.
            # Compatibility mode uses underscores for implicit image names.
            explicit_image = self.target_config["services"][service].get("image")
            candidates = {str(explicit_image)} if explicit_image else {f"{self.project}-{service}", f"{self.project}_{service}"}
            matching = references & candidates
            if len(matching) != 1:
                raise SwitchRefusal(f"unable to uniquely resolve built image for {service} from {sorted(references)!r}")
            image_id = self.output(["docker", "image", "inspect", "--format", "{{.Id}}", matching.pop()])
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
                raise SwitchRefusal(f"unable to resolve canonical image ID for {service}: {image_id!r}")
            image_ids[service] = image_id
        self.image_ids = image_ids

    def stop_writers(self) -> None:
        for service in self.stop_services:
            container = self.existing.get(service)
            if container and container["State"]["Running"]:
                self.stopped.append((service, container["Id"]))
        if self.stopped:
            self.runner.run(["docker", "stop", *[container_id for _, container_id in self.stopped]])

    def activate(self) -> None:
        self.runner.run([*self.compose(), "up", "-d", "--force-recreate", "--no-deps", *self.services])

    def verify(self, plan: Path) -> None:
        self.helper("verify", plan)
        for service in self.services:
            container = CONTAINERS[service]
            inspected = self.inspect(container)
            if not inspected.get("State", {}).get("Running"):
                raise RuntimeError(f"{service} is not running after activation")
            mounts = {item.get("Destination"): item for item in inspected.get("Mounts", [])}
            data_mount = mounts.get("/data")
            if not data_mount or data_mount.get("Source") != str(self.primary / ".data") or not data_mount.get("RW"):
                raise RuntimeError(f"{service} does not have the expected writable primary /data mount")
            if service in {"ragtime", "runtime"}:
                destination = "/ragtime/ragtime" if service == "ragtime" else "/runtime/runtime"
                source = self.target.path / ("ragtime" if service == "ragtime" else "runtime")
                code_mount = mounts.get(destination)
                if not code_mount or code_mount.get("Source") != str(source) or code_mount.get("RW") is not True:
                    raise RuntimeError(f"{service} does not have the expected writable target code mount")
            else:
                image = inspected.get("Image")
                if image != self.image_ids.get(service):
                    raise RuntimeError("runtime-s3 image differs from resolved target image")
        db = self.inspect("ragtime-db-dev")
        if not any(item.get("Name") == self.db_volume and item.get("Destination") == "/var/lib/postgresql" for item in db.get("Mounts", [])):
            raise RuntimeError("development DB volume changed during activation")
        self.wait_ready()

    def wait_ready(self) -> None:
        deadline = time.monotonic() + READY_TIMEOUT
        while time.monotonic() < deadline:
            if self._services_ready():
                return
            time.sleep(1)
        raise RuntimeError("Ragtime API/Vite readiness timed out; check docker logs ragtime-dev and docker logs runtime-dev")

    def _services_ready(self) -> bool:
        try:
            ragtime = self.inspect("ragtime-dev")
            runtime = self.inspect("runtime-dev")
            required = [ragtime, runtime]
            if "runtime-s3" in self.services:
                required.append(self.inspect("runtime-s3-dev"))
            if any(item.get("State", {}).get("Health", {}).get("Status") != "healthy" for item in required):
                return False
            env = dict(value.split("=", 1) for value in ragtime.get("Config", {}).get("Env", []) if "=" in value)
            scheme = "https" if env.get("ENABLE_HTTPS", "").lower() in {"1", "true", "yes"} else "http"
            self.api_url = f"{scheme}://localhost:{env.get('PORT', '8000')}"
            vite_port = env.get("API_PORT", "8001")
            self.vite_url = f"{scheme}://localhost:{vite_port}"
            ports = (ragtime.get("NetworkSettings") or {}).get("Ports") or {}
            bindings = ports.get(f"{vite_port}/tcp") or []
            host_port = next((binding.get("HostPort") for binding in bindings if isinstance(binding, dict) and binding.get("HostPort")), None)
            if not host_port:
                return False
            self.app_url = f"{scheme}://localhost:{host_port}"
            probe = ["curl", "--noproxy", "*", "-kfsS", "--max-time", "3"]
            if json.loads(self.output([*probe, self.app_url + "/health"])).get("status") != "healthy":
                return False
            self.output([*probe, "-o", os.devnull, self.app_url + "/"])
            # Dev HTTPS uses a self-signed localhost certificate.
            tls = ",context=ssl._create_unverified_context()" if scheme == "https" else ""
            health = json.loads(
                self.output(
                    [
                        "docker",
                        "exec",
                        "ragtime-dev",
                        "python",
                        "-c",
                        f"import ssl, urllib.request; print(urllib.request.urlopen('{self.api_url}/health',timeout=2{tls}).read().decode())",
                    ]
                )
            )
            if health.get("status") != "healthy":
                return False
            self.runner.run(
                [
                    "docker",
                    "exec",
                    "ragtime-dev",
                    "python",
                    "-c",
                    f"import ssl, urllib.request; urllib.request.urlopen('{self.vite_url}',timeout=2{tls})",
                ],
                capture=True,
            )
            return True
        except (subprocess.CalledProcessError, json.JSONDecodeError):
            return False

    def record_state(self) -> None:
        state = self.state_root / "state.json"
        temporary = state.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "version": 1,
                    "target": str(self.target.path),
                    "branch": self.target.branch,
                    "project": self.project,
                    "compose": str(self.target.path / "docker/docker-compose.dev.yml"),
                    "override": str(self.override),
                },
                indent=2,
            )
            + "\n"
        )
        temporary.replace(state)

    def run(self, *, action: str = "switch") -> None:
        self.validate(action)
        self.acquire_lock()
        try:
            self.inspect_stack(action)
            if action in ("stop", "down"):
                if action == "down" and "ragtime-db" in self.existing:
                    self.record_database()
                if self.existing:
                    self.runner.run([*self.compose(), action, *self.existing])
                return
            if action == "restart":
                if any(not self.existing.get(service, {}).get("State", {}).get("Running") for service in (*self.services, *DEPENDENCIES)):
                    raise SwitchRefusal("stack is not running; run bash scripts/dev-stack.sh start")
            else:
                self.ensure_dependencies(action)
                if not self.dry_run:
                    self.build(action)
            plan = self.run_root / "plan.json"
            check = json.loads(self.helper("check", plan))
            for key in ("reverse", "forward", "warnings"):
                values = check.get(key, [])
                if values:
                    print(f"Migration {key} ({len(values)}): {', '.join(values)}", file=sys.stderr)
            if check.get("status") != "ready":
                raise SwitchRefusal(
                    f"migration check refused (active code: {code_label(self.outgoing)}; "
                    f"target code: {code_label(self.target)}): " + "; ".join(check.get("reasons", []))
                )
            if action != "switch" and check.get("reverse"):
                raise SwitchRefusal("reversing migrations requires an explicit switch; inspect bash scripts/switch-dev-worktree.sh --dry-run first")
            self.assert_unchanged()
            if action == "restart":
                if check.get("forward"):
                    raise SwitchRefusal("pending migrations; run bash scripts/dev-stack.sh start")
                self.runner.run(["docker", "restart", self.existing["ragtime"]["Id"]])
                self.wait_ready()
                print(f"Restarted {self.target.branch}; App {self.app_url}")
                return
            if self.dry_run:
                print(
                    json.dumps(
                        {"target": str(self.target.path), "branch": self.target.branch, "project": self.project, "plan": check.get("plan"), "dry_run": True}
                    )
                )
                return
            self.stop_writers()
            self.assert_unchanged()
            self.apply_started = True
            self.helper("apply", plan)
            self.assert_unchanged()
            self.activate()
            self.verify(plan)
            self.record_state()
            self.stopped.clear()
            print(f"Switched to {self.target.branch} ({self.target.path}); App {self.app_url}")
        except BaseException:
            if self.helper_started or self.apply_started:
                self.runner.run(["docker", "rm", "-f", self.helper_name], check=False)
            if self.apply_started:
                try:
                    self.runner.run(["docker", "stop", *[CONTAINERS[service] for service in self.stop_services]], check=False)
                except Exception:
                    pass
                print_error("Switch crossed migration boundary; code writers remain stopped. Retry the full switch command.")
            elif self.stopped:
                self.runner.run(["docker", "start", *[container_id for _, container_id in self.stopped]], check=False)
            raise
        finally:
            self.release_lock()


def choose(
    items: list[Worktree],
    *,
    default_index: int | None = None,
    active_label: str = "active",
    inactive_label: str = "inactive",
    eof_cancels: bool = True,
) -> Worktree | None:
    if default_index is not None and not 1 <= default_index <= len(items):
        raise SwitchRefusal(f"invalid default index: {default_index}")
    number_width = len(str(len(items)))
    branch_width = max((len(item.branch) for item in items), default=0)
    state_width = max(8, len(active_label), len(inactive_label))
    for number, item in enumerate(items, 1):
        dirty = "dirty" if item.dirty else "clean"
        state = active_label if item.active else inactive_label
        print(f"{number:>{number_width}}) {item.branch:<{branch_width}} | {dirty:<5} | {state:<{state_width}} | {item.path}")
    if default_index is None:
        prompt = "Selection (0/q/Esc to cancel): "
    else:
        prompt = f"Selection [default {default_index}] (Enter for default, 0/q/Esc to cancel): "
    try:
        answer = input(prompt).strip()
    except EOFError:
        if eof_cancels:
            return None
        raise SwitchRefusal("interactive selection requires a terminal") from None
    except KeyboardInterrupt:
        if eof_cancels:
            return None
        raise
    if answer == "" and default_index is not None:
        return items[default_index - 1]
    if answer in {"", "0", "q", "Q", "\x1b"}:
        return None
    if not answer.isdigit() or not 1 <= int(answer) <= len(items):
        raise SwitchRefusal(f"invalid selection: {answer}")
    return items[int(answer) - 1]


def select_worktree(candidates: list[Worktree], selection: str) -> Worktree:
    """Match a branch name or absolute worktree path, tolerating ~ and trailing slashes."""
    expanded = os.path.expanduser(selection)
    resolved = str(Path(expanded).resolve()) if os.path.isabs(expanded) else ""
    matches = [item for item in candidates if selection in {item.branch, str(item.path)} or (resolved and resolved == str(item.path))]
    if not matches:
        raise SwitchRefusal(f"unknown selection: {selection}")
    if len(matches) > 1:
        raise SwitchRefusal(f"ambiguous selection: {selection}")
    return matches[0]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Switch the local Ragtime dev stack to a registered Git worktree.")
    parser.add_argument("selection", nargs="?", help="branch name or absolute registered worktree path")
    parser.add_argument("--list", action="store_true", help="list registered eligible worktrees")
    parser.add_argument("--dry-run", action="store_true", help="check and render a non-disruptive switch")
    parser.add_argument("--action", choices=("start", "restart", "rebuild", "stop", "down"), help="manage the selected worktree's development stack")
    args = parser.parse_args(argv)
    if args.action and (not args.selection or args.list or args.dry_run):
        parser.error("--action requires a target and cannot be combined with --list or --dry-run")
    runner = Runner()
    primary = repository_root(runner, Path(__file__).resolve())
    active = ""
    try:
        active = runner.run(
            ["docker", "inspect", "--format", '{{range .Mounts}}{{if eq .Destination "/ragtime/ragtime"}}{{.Source}}{{end}}{{end}}', "ragtime-dev"],
            capture=True,
            check=False,
        ).stdout.strip()
    except Exception:
        pass
    candidates = worktrees(runner, primary, active)
    recorded_target = ""
    state_path = primary / ".data/worktree-switch/state.json"
    try:
        recorded_target = str(json.loads(state_path.read_text(encoding="utf-8")).get("target", ""))
    except (OSError, ValueError, json.JSONDecodeError):
        pass
    if args.list:
        for item in candidates:
            state = "state-match" if recorded_target == str(item.path) and item.active else "state-mismatch" if recorded_target == str(item.path) else ""
            dirty, active = worktree_labels(item)
            print(f"{item.branch}\t{item.head[:12]}\t{dirty}\t{active}\t{state}\t{item.path}")
        return 0
    target = None
    if args.selection:
        target = select_worktree(candidates, args.selection)
    else:
        target = choose(candidates)
        if target is None:
            print("Cancelled.")
            return 0
    if recorded_target and not any(str(item.path) == recorded_target and item.active for item in candidates):
        print(f"Warning: state.json records {recorded_target}, but observed Ragtime mounts do not match it.", file=sys.stderr)
    outgoing = next((item for item in candidates if item.active), None)
    switcher = Switcher(runner, primary, target, args.dry_run, outgoing=outgoing)
    if args.action:
        switcher.run(action=args.action)
    else:
        switcher.run()
    return 0


def _raise_keyboard_interrupt(*_: object) -> None:
    raise KeyboardInterrupt


if __name__ == "__main__":
    try:
        signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
        signal.signal(signal.SIGHUP, _raise_keyboard_interrupt)
        raise SystemExit(main())
    except SwitchRefusal as error:
        print_error(f"Refused: {error}")
        raise SystemExit(2)
    except KeyboardInterrupt:
        print_error("Interrupted.")
        raise SystemExit(130)
    except Exception as error:
        print_error(f"Switch failed: {error}")
        raise SystemExit(1)
