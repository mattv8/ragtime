"""Private, supervised PostgreSQL for the desktop executable."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import ntpath
import os
import secrets
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, ContextManager, Literal, ParamSpec, TypeVar
from urllib.parse import quote, urlencode

import psutil
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from ragtime.desktop_generations import (
    _inspect,
    activate_running_upgrade,
    begin_first_install,
    check_data_mount,
    finish_unactivated,
    initializing,
    pending_source,
    prepare_startup,
    prepare_upgrade,
    record_first_install,
    requires_upgrade,
    staged_upgrade,
)
from ragtime.desktop_generations import _load as _generation
from ragtime.desktop_migrations import DesktopMigrationError, apply_desktop_migrations
from ragtime.desktop_recovery import carry_interrupted_transfer, check_transfer_workspace, recover_transfer

if TYPE_CHECKING:
    import psycopg

PG_MAJOR = "18"
# Readiness only. A late copy still gets a launch; shell EOF overrides this floor.
_START_TIMEOUT = 55 * 60
_MIN_READY = 2 * 60
# Service quit: 60 s including 1 s margin. The shell reserves another 5 s for exit.
# Windows helper time is charged to the corresponding signal's budget.
REQUEST_DRAIN = 5
WEB_TEARDOWN = 10
_FAST_STOP = 35
_IMMEDIATE_STOP = 7
_REAP_TIMEOUT = 2
_EXIT_MARGIN = 1
_FAILURE_MARGIN = 5
_CLOSING = "Ragtime's database is still closing. Wait a moment, then select Try again."
_LEFTOVER_TIMEOUT = 30
_HELPER_TIMEOUT = 1
_POLL = 0.05
_Mode = Literal["first", "ordinary", "upgrade"]
_ADMIN = "ragtime_bootstrap"
_OWNER = "ragtime_schema"
_RUNTIME = "ragtime_app"
_HBA = """\
hostssl postgres ragtime_bootstrap 127.0.0.1/32 scram-sha-256
hostssl ragtime ragtime_bootstrap,ragtime_schema,ragtime_app 127.0.0.1/32 scram-sha-256
host all all 0.0.0.0/0 reject
host all all ::0/0 reject
"""


class ParentStopped(Exception):
    """The shell closed the control stream during storage startup."""


def _check_parent(stop: asyncio.Event | None) -> None:
    if stop and stop.is_set():
        raise ParentStopped


async def _wait_exit(process: subprocess.Popen[bytes], deadline: float) -> int:
    while (code := process.poll()) is None:
        if time.monotonic() >= deadline:
            raise TimeoutError
        await asyncio.sleep(_POLL)
    return code


def verify_ledger(known: dict[str, str], rows: list[tuple[str, str, bool]]) -> tuple[str, ...]:
    names = tuple(known)
    if len(rows) > len(names):
        raise DesktopMigrationError("Desktop database is newer than this application")
    for expected, (name, checksum, finished) in zip(names, rows):
        if not finished or name != expected or not secrets.compare_digest(checksum, known[expected]):
            raise DesktopMigrationError("The migration ledger is incomplete or has changed")
    return names[len(rows) :]


def _migration_checksums(payload: Path) -> dict[str, str]:
    migrations = payload / "prisma" / "migrations"
    files = sorted(migrations.glob("*/migration.sql"))
    if not files or not (migrations / "migration_lock.toml").is_file():
        raise DesktopMigrationError("No migration history in this package")
    return {path.parent.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def ensure_folder_schema(db: psycopg.Connection) -> None:
    """Upgrade only the private folder index, retaining legacy vectors and citations."""
    db.execute(
        """CREATE TABLE IF NOT EXISTS desktop_folder_chunks (
            grant_id text NOT NULL, path text NOT NULL, ordinal integer NOT NULL,
            fingerprint text NOT NULL, source_hash text NOT NULL,
            content text NOT NULL, embedding vector(384),
            PRIMARY KEY (grant_id, path, ordinal)
        )"""
    )
    db.execute(
        """ALTER TABLE desktop_folder_chunks
           ALTER COLUMN embedding DROP NOT NULL,
           ADD COLUMN IF NOT EXISTS metadata jsonb NOT NULL DEFAULT '{}'::jsonb"""
    )
    db.execute(
        """CREATE TABLE IF NOT EXISTS desktop_folder_indexes (
            grant_id text PRIMARY KEY, fingerprint text NOT NULL
        )"""
    )
    db.execute("ALTER TABLE desktop_folder_indexes ADD COLUMN IF NOT EXISTS last_indexed_at timestamptz")
    db.execute("ALTER TABLE desktop_folder_indexes ADD COLUMN IF NOT EXISTS source_revision text")


def _certificate(directory: Path) -> Path:
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Ragtime ephemeral PostgreSQL CA")])
    now = datetime.now(timezone.utc)
    ca = (
        x509.CertificateBuilder()
        .subject_name(issuer)
        .issuer_name(issuer)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=366))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
        .add_extension(x509.KeyUsage(False, False, False, False, False, True, True, False, False), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    # The project's legacy cryptography stubs describe these runtime enum
    # attributes as strings. Resolve the actual native constants, not values.
    pem: serialization.Encoding = getattr(serialization.Encoding, "PEM")
    key_format: serialization.PrivateFormat = getattr(serialization.PrivateFormat, "PKCS8")
    (directory / "root.crt").write_bytes(ca.public_bytes(pem))
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    cert_path = directory / "server.crt"
    cert_path.write_bytes(cert.public_bytes(pem))
    key_path = directory / "server.key"
    key_path.write_bytes(key.private_bytes(pem, key_format, serialization.NoEncryption()))
    key_path.chmod(0o600)
    return cert_path


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


_T = TypeVar("_T")
_P = ParamSpec("_P")


async def _worker(on_failure: Callable[[Exception], None] | None, fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
    def run() -> _T:
        try:
            return fn(*args, **kwargs)
        except Exception as error:
            if on_failure and not isinstance(error, ParentStopped):
                on_failure(error)
            raise

    return await asyncio.to_thread(run)


async def _scan(fn: Callable[[], _T], deadline: float, stop: asyncio.Event | None = None) -> _T | None:
    # A stuck OS process query must not join the runner's executor at exit.
    done = threading.Event()
    result = None

    def run() -> None:
        nonlocal result
        try:
            result = fn()
        except (psutil.Error, OSError):
            pass
        finally:
            done.set()

    _check_parent(stop)
    if time.monotonic() >= deadline:
        return None
    threading.Thread(target=run, daemon=True).start()
    while not done.is_set():
        _check_parent(stop)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        await asyncio.sleep(min(0.005, remaining))
    _check_parent(stop)
    return result


def _wait_backends(children: list[psutil.Process], deadline: float) -> bool:
    while any(child.is_running() for child in children):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(remaining, _POLL))
    return True


def _profile_clusters(profile: Path) -> set[tuple[int, int]]:
    identities = set()

    def directory(path: Path) -> os.stat_result | None:
        try:
            info = path.lstat()
        except FileNotFoundError:
            return None
        if stat.S_ISDIR(info.st_mode) and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            return info
        return None

    if directory(profile):
        paths = [profile / "postgres"]
        paths.extend(entry for entry in profile.iterdir() if entry.name.startswith(".bootstrap-"))
        generations = profile / "generations"
        if directory(generations):
            with suppress(FileNotFoundError):
                paths.extend(entry / "postgres" for entry in generations.iterdir() if directory(entry))
        for path in paths:
            if info := directory(path):
                identities.add((info.st_dev, info.st_ino))
    return identities


_STARTUP_STDERR_LIMIT = 4096
_POSTGRES_FAILURE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("exec_lookup", ("could not locate matching postgres executable", "could not find own program executable", "invalid binary")),
    ("admin_refused", ("administrative permissions is not permitted",)),
    ("pkglib_missing", ("could not find share directory", "could not find lib directory")),
    (
        "tls",
        (
            "could not load server certificate",
            "could not load private key",
            "private key file",
            "root certificate file",
            "ssl context",
            "ssl is not supported",
        ),
    ),
    ("listen_socket", ("could not create any tcp/ip sockets", "could not bind ipv4 address", "could not create listen socket")),
    ("shared_memory", ("shared memory",)),
    ("hba", ("pg_hba.conf",)),
    ("lock_file", ("postmaster.pid", "lock file")),
    ("data_dir", ("data directory",)),
    ("timezone", ("time zone", 'parameter "timezone"', 'parameter "log_timezone"')),
    ("locale", ("invalid locale", 'parameter "lc_', "lc_messages", "lc_ctype", "lc_collate")),
    ("config", ("unrecognized configuration parameter", "invalid value for parameter")),
)


def _postgres_environment(scratch: Path) -> dict[str, str] | None:
    if sys.platform != "win32":
        return None
    # Windows PostgreSQL binaries call UCRT _popen(), which requires COMSPEC even
    # when the native supervisor cleared the service environment to SystemRoot.
    env = dict(os.environ)
    system_root = next((value.strip() for key, value in env.items() if key.upper() == "SYSTEMROOT" and value.strip()), "")
    if system_root:
        for key in [key for key in env if key.upper() == "COMSPEC"]:
            del env[key]
        env["COMSPEC"] = ntpath.join(system_root, "System32", "cmd.exe")
    for name in ("TEMP", "TMP"):
        if not any(key.upper() == name and value.strip() for key, value in env.items()):
            for key in [key for key in env if key.upper() == name]:
                del env[key]
            env[name] = str(scratch)
    return env


def _drain_startup_stderr(fd: int, sink: bytearray) -> None:
    with suppress(OSError), os.fdopen(fd, "rb", buffering=0) as stream:
        while chunk := stream.read(4096):
            remaining = _STARTUP_STDERR_LIMIT - len(sink)
            if remaining > 0:
                sink.extend(chunk[:remaining])


def _classify_postgres_failure(stderr: bytes, returncode: int | None) -> str:
    lowered = stderr.decode("latin-1", errors="ignore").lower()
    category = "unclassified_stderr" if lowered.strip() else "no_stderr"
    for token, markers in _POSTGRES_FAILURE_PATTERNS:
        if any(marker in lowered for marker in markers):
            category = token
            break
    code = f"exit {returncode}" if isinstance(returncode, int) and not isinstance(returncode, bool) else "exit unknown"
    return f"{category}, {code}"


@dataclass
class _Cluster:
    directory: Path
    payload: Path
    secret: str
    on_failure: Callable[[Exception], None] | None = None
    on_started: Callable[[], None] | None = None
    exit_confirmed: bool = field(default=True, init=False)
    _wait_used: float = field(default=0, init=False)
    _identity: os.stat_result | None = field(default=None, init=False, repr=False)
    _unreaped: list[subprocess.Popen[bytes]] = field(default_factory=list, init=False, repr=False)

    def binary(self, name: str) -> str:
        suffix = ".exe" if sys.platform == "win32" else ""
        return str(self.payload / "pg" / "bin" / f"{name}{suffix}")

    def password(self, role: str) -> str:
        return hashlib.blake2b(role.encode(), key=self.secret.encode()[:64], digest_size=32).hexdigest()

    def url(self, port: int, role: str, database: str = "ragtime") -> str:
        options = urlencode(
            {"sslmode": "verify-full", "sslrootcert": str(self.directory / "root.crt"), "connect_timeout": 5},
            quote_via=quote,
        )
        return f"postgresql://{role}:{self.password(role)}@127.0.0.1:{port}/{database}?{options}"

    async def initialize(self) -> None:
        if self.directory.exists():
            version = self.directory / "PG_VERSION"
            if self.directory.is_symlink() or not version.is_file() or version.read_text().strip() != PG_MAJOR:
                raise DesktopMigrationError("Unrecognized desktop database directory")
            return
        with tempfile.TemporaryDirectory(dir=self.directory.parent) as private:
            password_file = Path(private) / "bootstrap"
            with password_file.open("x", encoding="ascii") as stream:
                password_file.chmod(0o600)
                stream.write(self.password(_ADMIN) + "\n")
            process = await asyncio.create_subprocess_exec(
                self.binary("initdb"),
                "--pgdata",
                str(self.directory),
                "--username",
                _ADMIN,
                "--auth=scram-sha-256",
                f"--pwfile={password_file}",
                "--encoding=UTF8",
                "--locale=C",
                env=_postgres_environment(Path(private)),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await process.wait()
        if process.returncode:
            raise DesktopMigrationError("Could not initialize desktop storage")

    def _marker(self) -> list[bytes]:
        path = self.directory / "postmaster.pid"
        info = _inspect(path)
        if not info:
            return []
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 16384:
            raise DesktopMigrationError("Could not verify the database process identity")
        try:
            return path.read_bytes().splitlines()
        except FileNotFoundError:
            return []

    async def wait_leftovers(self, stop: asyncio.Event | None, identities: set[tuple[int, int]] | None = None) -> set[tuple[int, int]] | None:
        started = time.monotonic()
        deadline = started + _LEFTOVER_TIMEOUT - self._wait_used
        try:
            if identities is None:
                identities = await _scan(lambda: _profile_clusters(self.directory), deadline, stop)
                if identities is None:
                    return None
            found = await _scan(lambda: self._remaining_backends(identities), deadline, stop)
            if found is None:
                return None
            matches, unknown = found
            if matches and not await _scan(lambda: _wait_backends(matches, deadline), deadline, stop):
                raise DesktopMigrationError(_CLOSING)
            return None if unknown else identities
        finally:
            self._wait_used += time.monotonic() - started

    def started(self) -> None:
        self.exit_confirmed = False
        if self.on_started:
            self.on_started()

    async def start(self, stop: asyncio.Event | None = None, deadline: float | None = None) -> tuple[subprocess.Popen[bytes], int]:
        _check_parent(stop)
        self._identity = self.directory.stat()
        identities = {(self._identity.st_dev, self._identity.st_ino)}
        await self.wait_leftovers(stop, identities)
        (self.directory / "pg_hba.conf").write_text(_HBA, encoding="ascii")
        await _worker(self.on_failure, _certificate, self.directory)
        now = time.monotonic()
        deadline = now + _START_TIMEOUT if deadline is None else max(deadline, now + _MIN_READY)
        env = _postgres_environment(self.directory.parent)
        captured = bytearray()
        reader: threading.Thread | None = None
        last_code: int | None = None
        for attempt in range(3):
            _check_parent(stop)
            if attempt and time.monotonic() >= deadline:
                break
            port = _free_port()
            if not os.path.samestat(self._identity, self.directory.stat()):
                raise DesktopMigrationError("Unrecognized desktop database directory")
            # No asyncio child watcher: only this event loop polls/reaps the
            # postmaster. No suspension between spawn and taking responsibility.
            stderr: int = asyncio.subprocess.DEVNULL
            write_fd: int | None = None
            if attempt == 2:
                captured.clear()
                read_fd, write_fd = os.pipe()
                stderr = write_fd
                reader = threading.Thread(
                    target=_drain_startup_stderr,
                    args=(read_fd, captured),
                    name="ragtime-postgres-stderr",
                    daemon=True,
                )
                try:
                    reader.start()
                except BaseException:
                    reader = None
                    with suppress(OSError):
                        os.close(read_fd)
                    with suppress(OSError):
                        os.close(write_fd)
                    raise
            try:
                process = subprocess.Popen(
                    [
                        self.binary("postgres"),
                        "-D",
                        str(self.directory),
                        "-h",
                        "127.0.0.1",
                        "-p",
                        str(port),
                        "-k",
                        "",
                        "-c",
                        "ssl=on",
                        "-c",
                        "shared_buffers=32MB",
                        "-c",
                        "max_connections=24",
                        "-c",
                        "jit=off",
                        "-c",
                        "log_statement=none",
                        "-c",
                        "log_min_error_statement=panic",
                    ],
                    env=env,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=stderr,
                )
            finally:
                if write_fd is not None:
                    with suppress(OSError):
                        os.close(write_fd)
            self.started()
            try:
                while process.poll() is None:
                    _check_parent(stop)
                    if time.monotonic() >= deadline:
                        raise DesktopMigrationError("The database did not become ready")
                    lines = self._marker()
                    if len(lines) >= 8 and lines[0] == str(process.pid).encode() and lines[3] == str(port).encode() and lines[7].strip() == b"ready":
                        # Deliver any cancellation queued during synchronous spawn
                        # before handing ownership to the session.
                        await asyncio.sleep(0)
                        _check_parent(stop)
                        if process.poll() is None:
                            return process, port
                        break
                    await asyncio.sleep(_POLL)
            except BaseException as error:
                if self.on_failure and isinstance(error, Exception) and not isinstance(error, ParentStopped):
                    self.on_failure(error)
                with nullcontext() if isinstance(error, ParentStopped) else suppress(Exception, asyncio.CancelledError):
                    await self.stop(process)
                raise
            last_code = process.poll()
            self.exit_confirmed = await self.wait_leftovers(stop, identities) is not None
        _check_parent(stop)
        if reader is not None:
            reader.join(timeout=0.5)
        detail = _classify_postgres_failure(bytes(captured), last_code)
        raise DesktopMigrationError(f"Could not start the private PostgreSQL service - {detail}")

    async def _signal(self, process: subprocess.Popen[bytes], name: Literal["INT", "QUIT"], deadline: float) -> bool:
        if sys.platform != "win32":
            process.send_signal(signal.SIGINT if name == "INT" else signal.SIGQUIT)
            return True
        # Windows terminate() is a hard kill. Ask pg_ctl to signal
        # our child directly, never to a PID it re-reads from the directory.
        if self._marker()[:1] != [str(process.pid).encode()]:
            return False
        helper = subprocess.Popen(
            [self.binary("pg_ctl"), "kill", name, str(process.pid)],
            env=_postgres_environment(self.directory.parent),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            return await _wait_exit(helper, min(deadline, time.monotonic() + _HELPER_TIMEOUT)) == 0
        except TimeoutError:
            # Delivery is unknown. Do not cut short a checkpoint already in progress.
            with suppress(OSError):
                helper.kill()
            try:
                await _wait_exit(helper, deadline)
            except TimeoutError:
                # Do not lose the handle or report success if the helper outlives its phase.
                self._unreaped.append(helper)
            return True

    def _remaining_backends(self, identities: set[tuple[int, int]]) -> tuple[list[psutil.Process], list[psutil.Process]]:
        # An already-dead postmaster has no child list. Match orphans only for
        # waiting; never signal a process discovered by enumeration.
        binary = Path(self.binary("postgres"))
        owner = psutil.Process().username()
        backends = []
        unknown = []
        for candidate in psutil.process_iter(["name"]):
            try:
                if candidate.info["name"] != binary.name or candidate.username() != owner:
                    continue
                if not binary.samefile(candidate.exe()):
                    continue
            except (psutil.Error, OSError):
                continue
            try:
                cwd = os.stat(candidate.cwd())
            except psutil.NoSuchProcess:
                continue
            except (psutil.Error, OSError):
                if candidate.is_running():
                    unknown.append(candidate)
                continue
            if (cwd.st_dev, cwd.st_ino) in identities and candidate.is_running():
                backends.append(candidate)
        return backends, unknown

    async def stop(self, process: subprocess.Popen[bytes]) -> None:
        self.exit_confirmed = False
        cleanup = asyncio.create_task(self._shutdown(process))
        cancelled = None
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError as error:
                cancelled = cancelled or error
            except Exception:
                break
        if cancelled:
            with suppress(Exception):
                cleanup.result()
            raise cancelled
        cleanup.result()

    async def _shutdown(self, process: subprocess.Popen[bytes]) -> None:
        if process.poll() is None:
            deadline = time.monotonic() + _FAST_STOP
            with suppress(TimeoutError, OSError, DesktopMigrationError):
                if await self._signal(process, "INT", deadline):
                    await _wait_exit(process, deadline)
        if process.poll() == 0:
            if any(helper.poll() is None for helper in self._unreaped):
                raise DesktopMigrationError("Desktop database processes did not exit")
            self.exit_confirmed = True
            return
        descendants: list[psutil.Process] | None = []
        if process.returncode is None:
            # Each backend has its own group. Observe identities before the
            # postmaster can orphan them; never signal any of those PIDs.
            deadline = time.monotonic() + _IMMEDIATE_STOP
            descendants = await _scan(lambda: psutil.Process(process.pid).children(recursive=True), min(deadline, time.monotonic() + 1))
            with suppress(TimeoutError, OSError, DesktopMigrationError):
                if await self._signal(process, "QUIT", deadline):
                    await _wait_exit(process, deadline)
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    process.kill()
        deadline = time.monotonic() + _REAP_TIMEOUT
        try:
            await _wait_exit(process, deadline)
            for helper in self._unreaped:
                await _wait_exit(helper, deadline)
            if descendants is None:
                raise TimeoutError
            identity = self._identity or self.directory.stat()

            def cleared() -> bool:
                matches, unknown = self._remaining_backends({(identity.st_dev, identity.st_ino)})
                return _wait_backends(descendants + matches + unknown, deadline)

            if not await _scan(cleared, deadline):
                raise TimeoutError
        except (TimeoutError, OSError, psutil.Error) as error:
            raise DesktopMigrationError("Desktop database processes did not exit") from error
        self.exit_confirmed = True
        raise DesktopMigrationError("Desktop database did not shut down cleanly")

    def bootstrap(self, port: int) -> None:
        import psycopg
        from psycopg import sql

        with psycopg.connect(self.url(port, _ADMIN, "postgres"), autocommit=True) as db:
            for role in (_OWNER, _RUNTIME):
                if not db.execute("SELECT 1 FROM pg_roles WHERE rolname=%s", (role,)).fetchone():
                    db.execute(
                        sql.SQL("CREATE ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT PASSWORD {}").format(
                            sql.Identifier(role), sql.Literal(self.password(role))
                        )
                    )
            if not db.execute("SELECT 1 FROM pg_database WHERE datname='ragtime'").fetchone():
                db.execute("CREATE DATABASE ragtime OWNER ragtime_schema")
        with psycopg.connect(self.url(port, _ADMIN), autocommit=True) as db:
            db.execute("CREATE EXTENSION IF NOT EXISTS vector")
            db.execute("REVOKE ALL ON DATABASE ragtime FROM PUBLIC")
            db.execute("GRANT CONNECT ON DATABASE ragtime TO ragtime_app")
            db.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
            db.execute("ALTER ROLE ragtime_app SET statement_timeout = '30s'")
            db.execute("ALTER ROLE ragtime_app SET idle_in_transaction_session_timeout = '30s'")

    def ledger(self, port: int) -> tuple[str, ...]:
        import psycopg

        known = _migration_checksums(self.payload)
        with psycopg.connect(self.url(port, _OWNER)) as db:
            if db.execute("SELECT to_regclass('public._prisma_migrations') IS NOT NULL").fetchone() != (True,):
                return tuple(known)
            rows = db.execute(
                "SELECT migration_name, checksum, finished_at IS NOT NULL AND rolled_back_at IS NULL FROM _prisma_migrations ORDER BY migration_name"
            ).fetchall()
        return verify_ledger(known, rows)

    def set_unfinished_setup_aside(self, port: int) -> None:
        """Rename a first database that was cut off inside a migration, then create a new one.

        The engine cannot resume such a migration. Only for a profile whose owner was never
        confirmed, so no chat can exist yet. The old database is kept in the same cluster.
        """
        import psycopg
        from psycopg import sql

        with psycopg.connect(self.url(port, _OWNER)) as db:
            if db.execute("SELECT to_regclass('public._prisma_migrations') IS NOT NULL").fetchone() != (True,):
                return
            if db.execute("SELECT EXISTS (SELECT 1 FROM _prisma_migrations WHERE finished_at IS NULL)").fetchone() != (True,):
                return
        with psycopg.connect(self.url(port, _ADMIN, "postgres"), autocommit=True) as db:
            db.execute(sql.SQL("ALTER DATABASE ragtime RENAME TO {}").format(sql.Identifier(f"ragtime_unfinished_{secrets.token_hex(8)}")))
        self.bootstrap(port)

    def verify_legacy(self, port: int) -> None:
        """Authenticate and prove an existing desktop database before any provisioning."""
        import psycopg

        if len(self.ledger(port)) == len(_migration_checksums(self.payload)):
            raise DesktopMigrationError("Unrecognized legacy desktop database")
        with psycopg.connect(self.url(port, _RUNTIME)) as db:
            row = db.execute(
                """SELECT EXISTS (SELECT 1 FROM users WHERE username='local:desktop-owner'
                                  AND auth_provider='local' AND role='user' AND password_hash IS NULL),
                          EXISTS (SELECT 1 FROM app_settings WHERE id='default'),
                          NOT pg_is_in_recovery()"""
            ).fetchone()
            if row != (True, True, True):
                raise DesktopMigrationError("Legacy desktop owner or settings are missing")

    async def migrate(self, port: int, mode: _Mode) -> None:
        import psycopg

        if mode == "first":
            await _worker(self.on_failure, self.set_unfinished_setup_aside, port)
        pending = await _worker(self.on_failure, self.ledger, port)
        if pending and mode == "ordinary":
            raise DesktopMigrationError("Unexpected missing desktop migrations")
        if pending:
            engine = self.payload / "engine" / ("schema-engine.exe" if sys.platform == "win32" else "schema-engine")
            cert = quote(str(self.directory / "root.crt"), safe="")
            url = self.url(port, _OWNER).split("?", 1)[0] + f"?sslmode=require&sslaccept=strict&sslcert={cert}"
            applied = await apply_desktop_migrations(engine, self.payload / "prisma" / "schema.prisma", url)
            remaining = await _worker(self.on_failure, self.ledger, port)
            if applied != pending or remaining:
                raise DesktopMigrationError("The installed database failed migration verification")

        with psycopg.connect(self.url(port, _OWNER)) as db:
            ensure_folder_schema(db)
            db.execute("CREATE TABLE IF NOT EXISTS desktop_transfer_commits (id text PRIMARY KEY)")
            db.execute("ALTER TABLE desktop_transfer_commits ADD COLUMN IF NOT EXISTS finalized boolean NOT NULL DEFAULT false")
            db.execute("GRANT USAGE ON SCHEMA public TO ragtime_app")
            db.execute("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM ragtime_app")
            db.execute("REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM ragtime_app")
            db.execute(
                """GRANT SELECT, INSERT, UPDATE, DELETE ON
                   app_settings, conversations, conversation_branches, conversation_visualization_branches,
                   conversation_message_snapshot_links, chat_queued_messages, chat_tasks, desktop_folder_chunks, desktop_folder_indexes,
                   conversation_tool_selections, conversation_tool_group_selections, conversation_tool_options,
                   tool_configs, tool_groups, tool_access_policies, instruction_skills
                   TO ragtime_app"""
            )
            db.execute("GRANT SELECT, INSERT, UPDATE ON users, user_usage_attempts, desktop_verified_models TO ragtime_app")
            db.execute("GRANT SELECT, INSERT ON content_protection_decisions TO ragtime_app")
            db.execute("GRANT SELECT, INSERT, DELETE ON provider_prompt_debug_records TO ragtime_app")
            db.execute("GRANT SELECT, INSERT, DELETE ON desktop_transfer_commits TO ragtime_app")
            db.execute("GRANT UPDATE(finalized) ON desktop_transfer_commits TO ragtime_app")
            db.execute(
                "GRANT SELECT ON content_protection_config, conversation_members, auth_group_memberships, index_metadata, native_search_scopes TO ragtime_app"
            )
            db.execute("GRANT USAGE ON SEQUENCE chat_queued_messages_seq_seq TO ragtime_app")

    def verify(self, port: int) -> None:
        import psycopg

        with psycopg.connect(self.url(port, _RUNTIME)) as db:
            row = db.execute(
                """SELECT current_user, current_setting('server_version_num')::integer / 10000,
                          to_regoperator('<->(vector,vector)') IS NOT NULL,
                          has_database_privilege(current_user, current_database(), 'CREATE'),
                          has_schema_privilege(current_user, 'public', 'CREATE'),
                          pg_is_in_recovery()"""
            ).fetchone()
            if row != (_RUNTIME, int(PG_MAJOR), True, False, False, False):
                raise DesktopMigrationError("Desktop storage verification failed")
            db.execute("SELECT id FROM conversations LIMIT 1")
            db.execute("SELECT id FROM users LIMIT 1")
            db.execute("SELECT id FROM app_settings LIMIT 1")
            db.execute("SELECT id FROM tool_configs LIMIT 1")
            db.execute("SELECT id FROM tool_groups LIMIT 1")
            db.execute("SELECT metadata, embedding IS NULL FROM desktop_folder_chunks LIMIT 1")
            db.execute("SELECT fingerprint, last_indexed_at, source_revision FROM desktop_folder_indexes LIMIT 1")
            db.execute("SELECT id, catalog FROM desktop_verified_models WHERE id = 1 FOR SHARE")


@dataclass
class DesktopSession:
    url: str = field(repr=False)
    mode: _Mode
    profile_root: Path
    _original: Path
    _process: subprocess.Popen[bytes]
    _schema: str
    _version: str
    activation_guard: Callable[[], ContextManager[None]] = field(default=nullcontext, repr=False)
    _activated: bool = field(default=False, init=False)
    _closed: bool = field(default=False, init=False)

    async def confirm_owner_ready(self) -> None:
        """Acknowledge first provisioning only after the application verified its owner and key."""
        if self._closed or self._process.poll() is not None:
            raise DesktopMigrationError("Desktop storage session is closed")
        if self.mode == "first" and not self._activated:
            record_first_install(self._original, self._version, self._schema)
            self._activated = True

    async def activate(self) -> None:
        """Called once service validation and the trusted UI handshake succeed."""
        if self._closed or self._process.poll() is not None:
            raise DesktopMigrationError("Desktop storage session is closed")
        if self.mode != "upgrade" or self._activated:
            return
        # Keep the small pointer replacement and state change together: no
        # cancellation or other ASGI callback can interleave a second promotion.
        activate_running_upgrade(self._original, self.profile_root / "postgres", self._process.pid, self._schema, guard=self.activation_guard)
        self._activated = True


def _boot_target(profile: Path, payload: Path, version: str, inspected: set[tuple[int, int]] | None = None) -> tuple[Path, _Mode, str]:
    if inspected is None:
        check_data_mount(profile)
        inspected = asyncio.run(_Cluster(profile, payload, "").wait_leftovers(None)) or set()
    if not version.strip() or len(version) > 256:
        raise DesktopMigrationError("Invalid desktop version")
    schema = hashlib.sha256()
    for name, digest in _migration_checksums(payload).items():
        schema.update(f"{name}:{digest}\n".encode())
    fingerprint = schema.hexdigest()
    # Reconciliation can abandon a pending generation before the copy decision.
    record = _generation(profile)
    data = record.selected_data(profile) if record and record.state != "initializing" else profile
    check_transfer_workspace(data)
    staged = record and record.state == "staged" and record.version == version
    if not staged and not initializing(profile, fingerprint) and requires_upgrade(profile, version, fingerprint):
        source = record.selected(profile) if record else profile / "postgres"
        info = source.lstat()
        if (info.st_dev, info.st_ino) not in inspected:
            raise DesktopMigrationError(_CLOSING)
    selected = prepare_startup(profile, version)
    if not selected.exists() or initializing(profile, fingerprint):
        return selected, "first", fingerprint
    candidate = staged_upgrade(profile, version)
    if candidate is not None:
        return candidate, "upgrade", fingerprint
    if requires_upgrade(profile, version, fingerprint):
        return prepare_upgrade(profile, version), "upgrade", fingerprint
    return selected, "ordinary", fingerprint


@asynccontextmanager
async def open_desktop_session(
    profile_root: Path,
    payload_root: Path,
    database_secret: str,
    *,
    encryption_key: str | None = None,
    stop: asyncio.Event | None = None,
    on_failure: Callable[[Exception], None] | None = None,
    on_started: Callable[[], None] | None = None,
    on_stopped: Callable[[], None] | None = None,
) -> AsyncIterator[DesktopSession]:
    """Hold storage under the caller's exclusive profile lock, including UI startup."""
    if not profile_root.is_absolute() or not payload_root.is_absolute() or len(database_secret) < 32:
        raise DesktopMigrationError("Missing private storage configuration")
    if os.name == "posix" and os.geteuid() == 0:
        raise DesktopMigrationError("Desktop storage cannot run as root")
    cluster = _Cluster(profile_root, payload_root, database_secret, on_failure, on_started)
    upgrade: Path | None = None
    process = None
    session = None
    legacy = False
    completed = False
    try:
        check_data_mount(profile_root)
        profile_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        inspected = await cluster.wait_leftovers(stop)
        deadline = time.monotonic() + _START_TIMEOUT
        version = os.environ.get("RAGTIME_DESKTOP_VERSION", "development")
        directory, mode, schema = await _worker(on_failure, _boot_target, profile_root, payload_root, version, inspected or set())
        cluster.directory = directory
        if mode == "upgrade":
            upgrade = directory
        _check_parent(stop)
        if mode == "first" and not directory.exists():
            token = secrets.token_hex(16)
            staging = _Cluster(profile_root / f".bootstrap-{token}", payload_root, database_secret)
            await staging.initialize()
            await _worker(on_failure, begin_first_install, profile_root, token, version, schema)
        if mode == "upgrade":
            source, legacy = pending_source(profile_root, directory)
            await _worker(on_failure, carry_interrupted_transfer, source, directory.parent)
        check_transfer_workspace(directory.parent)
        process, port = await cluster.start(stop, deadline)
        if cluster.exit_confirmed:
            cluster.started()
        _check_parent(stop)
        if legacy:
            await _worker(on_failure, cluster.verify_legacy, port)
            _check_parent(stop)
        await _worker(on_failure, cluster.bootstrap, port)
        _check_parent(stop)
        await cluster.migrate(port, mode)
        _check_parent(stop)
        await _worker(on_failure, cluster.verify, port)
        _check_parent(stop)
        await _worker(on_failure, recover_transfer, directory.parent, cluster.url(port, _RUNTIME), encryption_key=encryption_key)
        _check_parent(stop)
        session = DesktopSession(cluster.url(port, _RUNTIME), mode, directory.parent, profile_root, process, schema, version)
        yield session
        completed = True
    except ParentStopped:
        completed = True
        raise
    except Exception as error:
        if on_failure:
            on_failure(error)
        raise
    finally:
        if session is not None:
            session._closed = True
        with nullcontext() if completed else suppress(Exception, asyncio.CancelledError):
            try:
                if process is not None:
                    await cluster.stop(process)
            finally:
                if cluster.exit_confirmed:
                    if on_stopped:
                        on_stopped()
                    if upgrade is not None and (session is None or not session._activated):
                        await _worker(on_failure, finish_unactivated, profile_root, upgrade)


@asynccontextmanager
async def open_desktop_storage(profile_root: Path, payload_root: Path, database_secret: str, *, encryption_key: str | None = None) -> AsyncIterator[str]:
    """String API for standalone fixtures; successful fixture completion acknowledges the candidate."""
    async with open_desktop_session(profile_root, payload_root, database_secret, encryption_key=encryption_key) as session:
        yield session.url
        await session.confirm_owner_ready()
        await session.activate()
