import json
from typing import Any, cast

import pytest

from ragtime.oauth_callback_page import build_http_callback_response, oauth_callback_headers, render_oauth_callback_page, safe_inline_json


@pytest.mark.parametrize("tone", ["success", "cancelled", "error"])
def test_render_tones_and_escape(tone):
    hostile = "<>&\"'"
    page = render_oauth_callback_page(tone=tone, title=hostile, status_label=hostile, heading=hostile, message=hostile, detail=hostile)
    assert f'data-tone="{tone}"' in page
    assert page.count("&lt;&gt;&amp;&quot;&#x27;") == 5
    assert "__RAGTIME_OAUTH_" not in page


def test_single_pass_and_empty_detail():
    page = render_oauth_callback_page(
        tone="error", title="x", status_label="x", heading="x", message="x", detail="__RAGTIME_OAUTH_SCRIPT__", script="<script>ok</script>"
    )
    assert '<p id="oauth-callback-detail">__RAGTIME_OAUTH_SCRIPT__</p>' in page
    assert '<p id="oauth-callback-detail"></p>' in render_oauth_callback_page(tone="error", title="x", status_label="x", heading="x", message="x")
    with pytest.raises(ValueError):
        render_oauth_callback_page(tone=cast(Any, "bad"), title="x", status_label="x", heading="x", message="x")


def test_headers_json_and_byte_length():
    assert "script-src 'none'" in oauth_callback_headers()["Content-Security-Policy"]
    assert "script-src 'nonce-abc'" in oauth_callback_headers(script_nonce="abc")["Content-Security-Policy"]
    value = "</script>&\u2028\u2029"
    payload = safe_inline_json({"value": value})
    assert "</script>" not in payload
    assert json.loads(payload)["value"] == value
    response = build_http_callback_response("200 OK", "é")
    head, body = response.split(b"\r\n\r\n", 1)
    assert b"Content-Length: 2\r\n" in head
    assert body == "é".encode()
