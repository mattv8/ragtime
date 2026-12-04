import asyncio
import unittest

from ragtime.solidworks.pdm_link import PdmLink
from ragtime.solidworks.pdm_vault_probe import LoginBackoff, probe_vaults


class ProbeTests(unittest.IsolatedAsyncioTestCase):
    async def test_overlapping_probes_recheck_backoff_after_waiting(self):
        store = LoginBackoff()
        config = {"connection_config": {"pairing_id": "shared"}}
        links = [PdmLink("1", "one", "idx", "One")]
        started, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def call(link, budget):
            calls.append(link.vault)
            started.set()
            await release.wait()
            return {"ok": True, "result": {"linked": {"logged_in": False, "problem": "login_failed"}}}

        loop = asyncio.get_running_loop()
        first = asyncio.create_task(probe_vaults(config, links, call, loop.time() + 10, store=store))
        await started.wait()
        second = asyncio.create_task(probe_vaults(config, links, call, loop.time() + 10, store=store))
        await asyncio.sleep(0)
        release.set()
        _, entries = await asyncio.gather(first, second)
        self.assertEqual(calls, ["One"])
        self.assertTrue(entries[0]["backoff"])

    async def test_waiting_for_probe_lock_respects_deadline(self):
        store = LoginBackoff()
        config = {"connection_config": {"pairing_id": "shared"}}
        links = [PdmLink("1", "one", "idx", "One")]
        started, release = asyncio.Event(), asyncio.Event()

        async def call(link, budget):
            started.set()
            await release.wait()
            return {"ok": True, "result": {"linked": {"logged_in": True}}}

        loop = asyncio.get_running_loop()
        first = asyncio.create_task(probe_vaults(config, links, call, loop.time() + 10, store=store))
        await started.wait()
        entries = await probe_vaults(config, links, call, loop.time() + 0.02, store=store)
        self.assertEqual(entries[0]["problem"], "not_checked")
        release.set()
        await first

    async def test_budget_ignores_backed_off_links(self):
        store = LoginBackoff(clock=lambda: 0)
        config = {"connection_config": {"pairing_id": "host"}}
        links = [PdmLink(str(i), str(i), "idx", str(i)) for i in range(3)]
        store.record(config, "2", "timeout")
        budgets = []

        async def call(link, budget):
            budgets.append(budget)
            return {"ok": True, "result": {"linked": {"logged_in": True}}}

        await probe_vaults(config, links, call, 20, clock=lambda: 0, store=store)
        self.assertEqual(budgets, [10, 20])

    def test_record_prunes_expired_entries(self):
        now = [0.0]
        store = LoginBackoff(clock=lambda: now[0])
        store.record({}, "old", "timeout")
        now[0] = 601
        store.record({}, "new", "login_failed")
        self.assertEqual(len(store.entries), 1)

    async def test_timeout_stops_and_backoff_skips_until_expiry(self):
        now = [0.0]
        store = LoginBackoff(clock=lambda: now[0])
        config = {"connection_config": {"pairing_id": "host"}}
        links = [PdmLink("1", "one", "idx", "One"), PdmLink("2", "two", "idx", "Two")]
        calls = []

        async def call(link, budget):
            calls.append(link.vault)
            return {"ok": False, "error": {"code": "operation_timeout"}}

        entries = await probe_vaults(config, links, call, 1000, clock=lambda: now[0], store=store)
        assert [entry["problem"] for entry in entries] == ["timeout", "not_checked"]
        entries = await probe_vaults(config, links, call, 1000, clock=lambda: now[0], store=store)
        assert entries[0]["backoff"] is True
        assert calls == ["One", "Two"]
        now[0] = 601
        assert store.get(config, "One") is None

    async def test_logged_in_first_keeps_link_order_and_busy_is_not_backed_off(self):
        store = LoginBackoff(clock=lambda: 0)
        config = {"connection_config": {"pairing_id": "host"}}
        links = [PdmLink("1", "one", "idx", "One"), PdmLink("2", "two", "idx", "Two")]
        calls = []

        async def call(link, budget):
            calls.append(link.vault)
            return {"ok": True, "result": {"linked": {"logged_in": link.vault == "Two", "problem": "busy"}}}

        entries = await probe_vaults(config, links, call, 100, {"tWo"}, clock=lambda: 0, store=store)
        assert calls == ["Two", "One"]
        assert [entry["vault"] for entry in entries] == ["One", "Two"]
        assert [entry["problem"] for entry in entries] == ["busy", None]
        assert store.get(config, "One") is None
