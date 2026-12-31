import unittest

import httpx
from fastapi import FastAPI

TOKEN = "X" * 43


class DesktopTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_after_restore_only_shutdown_and_native_status_are_available_until_restart(self) -> None:
        from ragtime.desktop_transport import DesktopTransport

        app = FastAPI()
        app.add_middleware(DesktopTransport, port=9876, token=TOKEN)
        app.state.restart_required = True
        headers = {"authorization": f"Bearer {TOKEN}"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://127.0.0.1:9876", headers=headers) as client:
            self.assertEqual((await client.get("/desktop/provider")).status_code, 409)
            self.assertEqual((await client.post("/indexes/conversations")).status_code, 409)
            self.assertNotEqual((await client.post("/desktop/quiesce")).status_code, 409)

    async def test_only_native_https_requests_with_the_current_credential_reach_the_service(self) -> None:
        from ragtime.desktop_transport import DesktopTransport

        app = FastAPI()
        calls = 0

        @app.get("/health")
        async def health() -> dict[str, int]:
            nonlocal calls
            calls += 1
            return {"calls": calls}

        transport = httpx.ASGITransport(app=DesktopTransport(app, 9876, TOKEN))
        async with httpx.AsyncClient(transport=transport, base_url="https://127.0.0.1:9876") as client:
            for headers, expected in (
                ({}, 401),
                ({"authorization": "Bearer outdated"}, 401),
                ({"authorization": f"Bearer {TOKEN}", "origin": "https://office.example"}, 403),
                ({"authorization": f"Bearer {TOKEN}", "forwarded": "for=127.0.0.1"}, 403),
                ({"authorization": f"Bearer {TOKEN}", "cookie": "ragtime_session=other"}, 403),
                ({"authorization": f"Bearer {TOKEN}", "host": "localhost:9876"}, 403),
            ):
                with self.subTest(headers=headers):
                    response = await client.get("/health", headers=headers)
                    self.assertEqual(response.status_code, expected)
            duplicate = [("authorization", f"Bearer {TOKEN}"), ("authorization", "Bearer outdated")]
            self.assertEqual((await client.get("/health", headers=duplicate)).status_code, 401)
            valid = {"authorization": f"Bearer {TOKEN}"}
            self.assertEqual((await client.get("http://127.0.0.1:9876/health", headers=valid)).status_code, 403)
            self.assertEqual((await client.options("/health", headers=valid)).status_code, 405)
            self.assertEqual((await client.get("/health?workspace_id=fixture", headers=valid)).status_code, 400)
            response = await client.get("/health", headers=valid)
            self.assertEqual(response.json(), {"calls": 1})
            self.assertEqual(response.headers["cache-control"], "no-store")
