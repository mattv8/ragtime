"""Shared linked-vault status probing and process-local login backoff."""

import asyncio
import time
import weakref
from collections.abc import Awaitable, Callable

from ragtime.solidworks.host_activity import host_key
from ragtime.solidworks.pdm_link import PdmLink
from ragtime.solidworks.transport import SolidworksTransportError

PDM_LOGIN_BACKOFF_SECONDS = 600


class LoginBackoff:
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self.entries: dict[tuple[str | None, str], tuple[float, str]] = {}

    def get(self, config: dict, vault: str) -> str | None:
        key = (host_key(config), vault.casefold())
        entry = self.entries.get(key)
        if entry and entry[0] > self.clock():
            return entry[1]
        self.entries.pop(key, None)
        return None

    def record(self, config: dict, vault: str, problem: str) -> None:
        if problem in ("login_failed", "timeout"):
            now = self.clock()
            self.entries = {key: value for key, value in self.entries.items() if value[0] > now}
            self.entries[(host_key(config), vault.casefold())] = (now + PDM_LOGIN_BACKOFF_SECONDS, problem)

    def clear(self, config: dict, vault: str) -> None:
        self.entries.pop((host_key(config), vault.casefold()), None)


login_backoff = LoginBackoff()
_probe_locks: weakref.WeakValueDictionary[tuple[str | None, str], asyncio.Lock] = weakref.WeakValueDictionary()


def vault_entry(config: dict, link: PdmLink, linked: dict | None = None, problem: str = "not_checked", backoff: bool = False) -> dict:
    linked = linked or {}
    logged_in = linked.get("logged_in") is True
    return {
        "pdm_tool_id": link.tool_id,
        "tool_name": link.tool_name,
        "vault": link.vault,
        "root": linked.get("root"),
        "logged_in": logged_in,
        "user": linked.get("user"),
        "writes_enabled": linked.get("writes_enabled", bool(config.get("allow_write") and link.allow_write and link.approved_folders)),
        "approved_folders": linked.get("approved_folders", list(link.approved_folders)),
        "problem": None if logged_in else linked.get("problem") or problem,
        "backoff": backoff,
    }


async def probe_vaults(
    config: dict,
    links: list[PdmLink],
    call: Callable[[PdmLink, float], Awaitable[dict]],
    deadline: float,
    logged_in: set[str] | None = None,
    *,
    clock: Callable[[], float] = time.monotonic,
    store: LoginBackoff = login_backoff,
    minimum_budget: float = 0,
) -> list[dict]:
    entries = [vault_entry(config, link) for link in links]
    known = {name.casefold() for name in logged_in or set()}
    order = sorted(range(len(links)), key=lambda i: links[i].vault.casefold() not in known)
    stopped = False
    for position, index in enumerate(order):
        link = links[index]
        problem = store.get(config, link.vault)
        if problem:
            entries[index] = vault_entry(config, link, problem=problem, backoff=True)
            continue
        if stopped:
            continue
        remaining = deadline - clock()
        if remaining <= 0:
            stopped = True
            continue
        key = (host_key(config), link.vault.casefold())
        lock = _probe_locks.setdefault(key, asyncio.Lock())
        try:
            await asyncio.wait_for(lock.acquire(), timeout=remaining)
        except TimeoutError:
            stopped = True
            continue
        try:
            problem = store.get(config, link.vault)
            if problem:
                entries[index] = vault_entry(config, link, problem=problem, backoff=True)
                continue
            remaining = deadline - clock()
            if remaining <= (1 if minimum_budget else 0):
                stopped = True
                continue
            pending = sum(store.get(config, links[i].vault) is None for i in order[position:])
            budget = min(remaining, max(minimum_budget, remaining / pending))
            entries[index] = await _probe_one(config, link, call, budget, store)
        finally:
            lock.release()
        if entries[index]["problem"] in ("busy", "timeout", "error"):
            stopped = True
    return entries


async def _probe_one(config, link, call, budget, store):
    try:
        response = await call(link, budget)
        if not isinstance(response, dict) or not response.get("ok"):
            error = response.get("error") or {} if isinstance(response, dict) else {}
            code = error.get("code")
            details = error.get("details")
            reason = details.get("reason") if isinstance(details, dict) else None
            if code in ("timeout", "operation_timeout"):
                problem = "timeout"
            elif code in ("busy", "host_busy"):
                problem = "busy"
            elif code == "pdm_unavailable" and reason in ("login_failed", "view_missing", "client_missing", "busy"):
                problem = reason
            else:
                problem = "error"
            linked = None
        else:
            result = response.get("result")
            linked = result.get("linked") if isinstance(result, dict) else None
            problem = "error" if not isinstance(linked, dict) else linked.get("problem") or (result or {}).get("problem") or "error"
            if problem not in ("login_failed", "view_missing", "client_missing", "busy", "timeout", "error"):
                problem = "error"
            if isinstance(linked, dict) and linked.get("logged_in") is not True:
                linked = {**linked, "problem": problem}
    except SolidworksTransportError as exc:
        linked = None
        problem = "timeout" if exc.kind == "timeout" else "error"
    except Exception:
        linked = None
        problem = "error"
    entry = vault_entry(config, link, linked, problem)
    problem = entry["problem"]
    if problem is None:
        store.clear(config, link.vault)
    else:
        store.record(config, link.vault, problem)
    return entry
