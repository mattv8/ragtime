"""Shared rendering and security headers for OAuth callback pages."""

from __future__ import annotations

import html
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

OAuthCallbackTone = Literal["success", "cancelled", "error"]
_SLOTS = re.compile(r"__RAGTIME_OAUTH_(?:TONE|TITLE|STATUS|HEADING|MESSAGE|DETAIL|SCRIPT)__")


@lru_cache(maxsize=1)
def _template() -> str:
    return Path(__file__).with_name("oauth_callback.html").read_text(encoding="utf-8")


def render_oauth_callback_page(
    *, tone: OAuthCallbackTone, title: str, status_label: str, heading: str, message: str, detail: str = "", script: str = ""
) -> str:
    if tone not in ("success", "cancelled", "error"):
        raise ValueError("Invalid OAuth callback tone")
    values = {
        "__RAGTIME_OAUTH_TONE__": tone,
        "__RAGTIME_OAUTH_TITLE__": html.escape(title, quote=True),
        "__RAGTIME_OAUTH_STATUS__": html.escape(status_label, quote=True),
        "__RAGTIME_OAUTH_HEADING__": html.escape(heading, quote=True),
        "__RAGTIME_OAUTH_MESSAGE__": html.escape(message, quote=True),
        "__RAGTIME_OAUTH_DETAIL__": html.escape(detail, quote=True),
        "__RAGTIME_OAUTH_SCRIPT__": script,
    }
    return _SLOTS.sub(lambda match: values[match.group()], _template())


def oauth_callback_headers(*, script_nonce: str | None = None) -> dict[str, str]:
    script_src = f"'nonce-{script_nonce}'" if script_nonce is not None else "'none'"
    return {
        "Cache-Control": "no-store",
        "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": (
            f"default-src 'none'; style-src 'unsafe-inline'; img-src data:; script-src {script_src}; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        ),
    }


def safe_inline_json(data: dict[str, Any]) -> str:
    return json.dumps(data).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def build_http_callback_response(status_line: str, body_html: str) -> bytes:
    body = body_html.encode("utf-8")
    headers = {
        "Content-Type": "text/html; charset=utf-8",
        "Content-Length": str(len(body)),
        **oauth_callback_headers(),
        "Connection": "close",
    }
    head = f"HTTP/1.1 {status_line}\r\n" + "".join(f"{key}: {value}\r\n" for key, value in headers.items()) + "\r\n"
    return head.encode("ascii") + body
