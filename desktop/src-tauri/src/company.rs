use crate::{request_for_launch, Shared};
use reqwest::{Method, StatusCode, Url};
use serde_json::{json, Value};
use std::{future::Future, time::Duration};
use tauri::State;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
    sync::oneshot,
    time::timeout,
};

const ERROR: &str = "Could not verify the Ragtime sign-in";
const INVALID_URL: &str = "Enter an HTTPS server address such as https://ragtime.example.com. For a server on this computer, http://localhost also works.";
const CALLBACK_TEMPLATE: &str = include_str!("../../../ragtime/oauth_callback.html");
const CALLBACK_CSP: &str = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; script-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

enum CallbackOutcome {
    Authorized(Value),
    Denied { cancelled: bool },
}

fn escape_html(value: &str) -> String {
    value
        .chars()
        .map(|character| match character {
            '&' => "&amp;".to_owned(),
            '<' => "&lt;".to_owned(),
            '>' => "&gt;".to_owned(),
            '"' => "&quot;".to_owned(),
            '\'' => "&#x27;".to_owned(),
            other => other.to_string(),
        })
        .collect()
}

fn render_callback_page(
    tone: &str,
    title: &str,
    status: &str,
    heading: &str,
    message: &str,
) -> String {
    let slots = [
        ("__RAGTIME_OAUTH_TONE__", escape_html(tone)),
        ("__RAGTIME_OAUTH_TITLE__", escape_html(title)),
        ("__RAGTIME_OAUTH_STATUS__", escape_html(status)),
        ("__RAGTIME_OAUTH_HEADING__", escape_html(heading)),
        ("__RAGTIME_OAUTH_SCRIPT__", String::new()),
        ("__RAGTIME_OAUTH_MESSAGE__", escape_html(message)),
        ("__RAGTIME_OAUTH_DETAIL__", String::new()),
    ];
    let mut rendered = String::with_capacity(CALLBACK_TEMPLATE.len());
    let mut remaining = CALLBACK_TEMPLATE;
    while let Some(index) = remaining.find("__RAGTIME_OAUTH_") {
        rendered.push_str(&remaining[..index]);
        remaining = &remaining[index..];
        if let Some((slot, value)) = slots.iter().find(|(slot, _)| remaining.starts_with(slot)) {
            rendered.push_str(value);
            remaining = &remaining[slot.len()..];
        } else {
            rendered.push_str("__RAGTIME_OAUTH_");
            remaining = &remaining["__RAGTIME_OAUTH_".len()..];
        }
    }
    rendered.push_str(remaining);
    rendered
}

fn http_callback_response(status: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\nReferrer-Policy: no-referrer\r\nX-Content-Type-Options: nosniff\r\nContent-Security-Policy: {CALLBACK_CSP}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

fn coded_error(code: &str, message: &str, canonical_origin: Option<&str>) -> String {
    let mut error = json!({"code": code, "message": message});
    if let Some(origin) = canonical_origin {
        error["canonical_origin"] = json!(origin);
    }
    error.to_string()
}

fn verification_error() -> String {
    coded_error("verification_failed", ERROR, None)
}

// Forwards the server's structured `detail` object unchanged, so the webview
// receives the same `{code, message, canonical_origin}` shape.
fn pairing_error(body: &Value) -> String {
    match body.get("detail") {
        Some(detail @ Value::Object(_))
            if detail["code"].is_string() && detail["message"].is_string() =>
        {
            detail.to_string()
        }
        _ => verification_error(),
    }
}

// Plain HTTP is accepted only for names that mean this computer. Keep in sync
// with ragtime/tools/ragtime_connection.py.
const LOOPBACK_HTTP_HOSTS: [&str; 3] = ["localhost", "127.0.0.1", "app.lvh.me"];

fn server_origin(resource: &str) -> Option<Url> {
    let mut url = Url::parse(resource).ok()?;
    let host = url.host_str()?;
    let allowed_scheme =
        url.scheme() == "https" || (url.scheme() == "http" && LOOPBACK_HTTP_HOSTS.contains(&host));
    let bare = allowed_scheme
        && url.username().is_empty()
        && url.password().is_none()
        && url.query().is_none()
        && url.fragment().is_none();
    if !bare {
        return None;
    }
    if url.scheme() == "http" {
        url.set_host(Some("127.0.0.1")).ok()?;
    }
    Some(url)
}

fn operation_id_valid(operation_id: &str) -> bool {
    !operation_id.is_empty() && operation_id.len() <= 128 && operation_id.is_ascii()
}

fn callback(request: &str, redirect: &Url, expected: &str) -> Option<CallbackOutcome> {
    let mut lines = request.split("\r\n");
    let line = lines
        .next()?
        .strip_prefix("GET ")?
        .strip_suffix(" HTTP/1.1")?;
    if !line.starts_with("/callback?") || !line.is_ascii() || line.contains('#') {
        return None;
    }
    let hosts: Vec<_> = lines
        .filter_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.eq_ignore_ascii_case("host").then(|| value.trim())
        })
        .collect();
    if hosts != [format!("127.0.0.1:{}", redirect.port()?)] {
        return None;
    }
    let target = redirect.join(line).ok()?;
    let mut state = None;
    let mut code = None;
    let mut error = None;
    let mut described = false;
    for (field, value) in target.query_pairs() {
        match field.as_ref() {
            "state" if state.is_none() => state = Some(value),
            "code" if code.is_none() && !value.is_empty() => code = Some(value),
            "error" if error.is_none() && !value.is_empty() => error = Some(value),
            "error_description" if !described => described = true,
            _ => return None,
        }
    }
    if state? != expected {
        return None;
    }
    match error {
        None => Some(CallbackOutcome::Authorized(
            json!({"state": expected, "code": code?}),
        )),
        Some(err) if code.is_none() => Some(CallbackOutcome::Denied {
            cancelled: err == "access_denied",
        }),
        Some(_) => None,
    }
}

async fn wait_for_code(
    listener: TcpListener,
    redirect: &Url,
    expected: &str,
) -> Option<CallbackOutcome> {
    for _ in 0..8 {
        let (mut stream, peer) = listener.accept().await.ok()?;
        if !peer.ip().is_loopback() {
            continue;
        }
        let mut request = Vec::new();
        let mut buffer = [0; 1024];
        while request.len() < 8192 && !request.windows(4).any(|part| part == b"\r\n\r\n") {
            let Ok(Ok(count)) = timeout(Duration::from_secs(2), stream.read(&mut buffer)).await
            else {
                break;
            };
            if count == 0 {
                break;
            }
            request.extend_from_slice(&buffer[..count]);
        }
        if let Some(outcome) = std::str::from_utf8(&request)
            .ok()
            .and_then(|raw| callback(raw, redirect, expected))
        {
            let page = match &outcome {
                CallbackOutcome::Authorized(_) => render_callback_page(
                    "success",
                    "Signed in - Ragtime",
                    "Signed in",
                    "Return to Ragtime to finish connecting",
                    "You can close this tab.",
                ),
                CallbackOutcome::Denied { cancelled: true } => render_callback_page(
                    "cancelled",
                    "Sign-in cancelled - Ragtime",
                    "Not signed in",
                    "Sign-in was cancelled",
                    "You can close this tab and return to Ragtime.",
                ),
                CallbackOutcome::Denied { cancelled: false } => render_callback_page(
                    "error",
                    "Sign-in failed - Ragtime",
                    "Not signed in",
                    "Sign-in could not be completed",
                    "Close this tab and start sign-in again from Ragtime.",
                ),
            };
            let _ = stream
                .write_all(http_callback_response("200 OK", &page).as_bytes())
                .await;
            return Some(outcome);
        }
        let page = render_callback_page(
            "error",
            "Sign-in not verified - Ragtime",
            "Not verified",
            "This sign-in link is not valid",
            "It may have expired or already been used. Close this tab and start sign-in again from Ragtime.",
        );
        let _ = stream
            .write_all(http_callback_response("400 Bad Request", &page).as_bytes())
            .await;
    }
    None
}

async fn post_pairing(
    state: &Shared,
    launch_id: &str,
    path: &str,
    body: &Value,
) -> Result<(StatusCode, Value), String> {
    let response = request_for_launch(state, Method::POST, path, Some(launch_id))
        .await?
        .json(body)
        .send()
        .await
        .map_err(|_| verification_error())?;
    let status = response.status();
    let bytes = response.bytes().await.map_err(|_| verification_error())?;
    Ok((status, serde_json::from_slice(&bytes).unwrap_or(Value::Null)))
}

async fn cancel_pairing(state: &Shared, launch_id: &str, operation_id: &str) {
    let _ = post_pairing(
        state,
        launch_id,
        "/desktop/paired-servers/cancel",
        &json!({"operation_id": operation_id}),
    )
    .await;
}

// Removes the sender only when this flow owned it; a newer flow reusing the
// same operation_id keeps its open sender.
async fn release_cancel(state: &Shared, operation_id: &str) {
    let mut cancels = state.pairing_cancels.lock().await;
    if cancels
        .get(operation_id)
        .is_some_and(|sender| sender.is_closed())
    {
        cancels.remove(operation_id);
    }
}

#[tauri::command]
pub async fn desktop_connect_company(
    resource: String,
    operation_id: String,
    server_id: Option<String>,
    launch_id: String,
    state: State<'_, Shared>,
) -> Result<Value, String> {
    let route =
        server_origin(&resource).ok_or_else(|| coded_error("invalid_url", INVALID_URL, None))?;
    if !operation_id_valid(&operation_id) {
        return Err(verification_error());
    }
    let (cancel_sender, cancel) = oneshot::channel();
    if let Some(stale) = state
        .pairing_cancels
        .lock()
        .await
        .insert(operation_id.clone(), cancel_sender)
    {
        let _ = stale.send(());
    }
    let result = connect_flow(
        &resource,
        &route,
        &operation_id,
        server_id,
        &launch_id,
        &state,
        cancel,
    )
    .await;
    release_cancel(&state, &operation_id).await;
    result
}

async fn connect_flow(
    resource: &str,
    route: &Url,
    operation_id: &str,
    server_id: Option<String>,
    launch_id: &str,
    state: &Shared,
    cancel: oneshot::Receiver<()>,
) -> Result<Value, String> {
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .await
        .map_err(|_| verification_error())?;
    let port = listener
        .local_addr()
        .map_err(|_| verification_error())?
        .port();
    let redirect = Url::parse(&format!("http://127.0.0.1:{port}/callback"))
        .map_err(|_| verification_error())?;
    run_connect_flow(
        cancel,
        listener,
        &redirect,
        begin_pairing(
            state,
            launch_id,
            resource,
            route,
            operation_id,
            server_id,
            &redirect,
        ),
        |authorization: &Url| open::that(authorization.as_str()).is_ok(),
        |mut body: Value| {
            body["operation_id"] = json!(operation_id);
            async move {
                post_pairing(state, launch_id, "/desktop/paired-servers/finish", &body).await
            }
        },
        || cancel_pairing(state, launch_id, operation_id),
    )
    .await
}

// Starts pairing with the server and returns the validated authorization URL
// and the pending state the callback must echo.
async fn begin_pairing(
    state: &Shared,
    launch_id: &str,
    resource: &str,
    route: &Url,
    operation_id: &str,
    server_id: Option<String>,
    redirect: &Url,
) -> Result<(Url, String), String> {
    let (status, started) = post_pairing(
        state,
        launch_id,
        "/desktop/paired-servers/begin",
        &json!({
            "resource": resource,
            "redirect": redirect.as_str(),
            "operation_id": operation_id,
            "server_id": server_id,
        }),
    )
    .await?;
    if !status.is_success() {
        return Err(pairing_error(&started));
    }
    let expected_origin = route.origin().ascii_serialization();
    if started["server_origin"].as_str() != Some(expected_origin.as_str()) {
        return Err(verification_error());
    }
    let authorization = started["authorization"]
        .as_str()
        .and_then(|raw| Url::parse(raw).ok())
        .filter(|url| {
            url.path() == "/authorize" && url.origin().ascii_serialization() == expected_origin
        })
        .ok_or_else(verification_error)?;
    let expected = authorization
        .query_pairs()
        .find(|(key, _)| key == "state")
        .map(|(_, value)| value.into_owned())
        .filter(|value| value.len() >= 32)
        .ok_or_else(verification_error)?;
    Ok((authorization, expected))
}

// Runs the pairing flow under one cancel signal. A cancel before the loopback
// callback delivers its code drops the in-flight work (including the listener)
// and notifies the server best-effort through `cancel_remote`. After the code
// arrives, Python `/finish` is the single commit arbiter, so it is not raced.
async fn run_connect_flow<Begin, Open, Finish, FinishFut, Remote, RemoteFut>(
    mut cancel: oneshot::Receiver<()>,
    listener: TcpListener,
    redirect: &Url,
    begin: Begin,
    open_browser: Open,
    finish: Finish,
    cancel_remote: Remote,
) -> Result<Value, String>
where
    Begin: Future<Output = Result<(Url, String), String>>,
    Open: FnOnce(&Url) -> bool,
    Finish: FnOnce(Value) -> FinishFut,
    FinishFut: Future<Output = Result<(StatusCode, Value), String>>,
    Remote: Fn() -> RemoteFut,
    RemoteFut: Future<Output = ()>,
{
    let pre_commit = async {
        let (authorization, expected) = begin.await?;
        if !open_browser(&authorization) {
            cancel_remote().await;
            return Err(coded_error(
                "browser_unavailable",
                "Cannot open the system browser.",
                None,
            ));
        }
        match timeout(
            Duration::from_secs(180),
            wait_for_code(listener, redirect, &expected),
        )
        .await
        {
            Err(_) => {
                cancel_remote().await;
                Err(coded_error(
                    "timed_out",
                    "Sign-in timed out after 3 minutes.",
                    None,
                ))
            }
            Ok(None) => {
                cancel_remote().await;
                Err(verification_error())
            }
            Ok(Some(CallbackOutcome::Denied { .. })) => {
                cancel_remote().await;
                Err(coded_error("access_denied", "Sign-in was denied.", None))
            }
            Ok(Some(CallbackOutcome::Authorized(fields))) => Ok(fields),
        }
    };
    // Biased so a cancel that already fired wins before the browser opens.
    // Dropping `pre_commit` drops the listener if it is still open.
    let fields = tokio::select! {
        biased;
        _ = &mut cancel => {
            cancel_remote().await;
            return Err(coded_error("cancelled", "Sign-in cancelled.", None));
        }
        result = pre_commit => result?,
    };
    // Not raced against `cancel`: Python `/finish` checks cancellation up to its
    // persist commit, so a late cancel yields its 422 `cancelled` response, and
    // a pairing it already committed is reported truthfully.
    let (status, finished) = finish(fields).await?;
    if status.is_success() {
        Ok(finished)
    } else {
        Err(pairing_error(&finished))
    }
}

#[tauri::command]
pub async fn desktop_cancel_company_connect(
    operation_id: String,
    launch_id: String,
    state: State<'_, Shared>,
) -> Result<(), String> {
    let pending = state.pairing_cancels.lock().await.remove(&operation_id);
    if let Some(cancel) = pending {
        let _ = cancel.send(());
    }
    cancel_pairing(&state, &launch_id, &operation_id).await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use tokio::net::TcpStream;

    const PORT: u16 = 53211;

    fn redirect() -> Url {
        Url::parse(&format!("http://127.0.0.1:{PORT}/callback")).unwrap()
    }

    fn outcome(request: &str, expected: &str) -> Option<CallbackOutcome> {
        callback(request, &redirect(), expected)
    }

    fn request(target: &str) -> String {
        format!("GET {target} HTTP/1.1\r\nHost: 127.0.0.1:{PORT}\r\n\r\n")
    }

    fn assert_callback_response(response: &str, status: &str, tone: &str, heading: &str) {
        let (headers, body) = response.split_once("\r\n\r\n").unwrap();
        assert!(headers.starts_with(&format!("HTTP/1.1 {status}\r\n")));
        for header in [
            "Content-Type: text/html; charset=utf-8",
            "Cache-Control: no-store",
            "Referrer-Policy: no-referrer",
            "X-Content-Type-Options: nosniff",
            "Connection: close",
        ] {
            assert!(
                headers.lines().any(|line| line == header),
                "missing {header}"
            );
        }
        assert!(headers
            .lines()
            .any(|line| line == format!("Content-Length: {}", body.len())));
        assert!(headers
            .lines()
            .any(|line| line == format!("Content-Security-Policy: {CALLBACK_CSP}")));
        assert!(body.contains(&format!("data-tone=\"{tone}\"")));
        assert!(body.contains(heading));
        assert!(!body.contains("<script"));
        assert!(!body.contains("__RAGTIME_OAUTH_"));
        assert!(body.contains("<p id=\"oauth-callback-detail\"></p>"));
    }

    #[test]
    fn callback_page_escapes_html_in_all_supplied_slots() {
        let value = "&<>\"'";
        let page = render_callback_page(value, value, value, value, value);
        assert_eq!(page.matches("&amp;&lt;&gt;&quot;&#x27;").count(), 5);
    }

    #[test]
    fn callback_page_preserves_placeholder_names_in_supplied_text() {
        let title = "__RAGTIME_OAUTH_SCRIPT__ __RAGTIME_OAUTH_DETAIL__";
        let message = "__RAGTIME_OAUTH_DETAIL__ __RAGTIME_OAUTH_SCRIPT__";
        let page = render_callback_page("success", title, "status", "heading", message);
        assert!(page.contains(&format!("<title>{title}</title>")));
        assert!(page.contains(&format!("<p id=\"oauth-callback-message\">{message}</p>")));
        assert!(page.contains("<p id=\"oauth-callback-detail\"></p>"));
    }

    #[tokio::test]
    async fn provider_failure_and_invalid_callback_serve_secure_error_pages() {
        let (listener, port, redirect) = loopback().await;
        let waiting =
            tokio::spawn(async move { wait_for_code(listener, &redirect, "expected").await });
        let invalid = deliver(
            port,
            &format!("GET /callback?code=fixture&state=wrong HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n"),
        )
        .await;
        assert_callback_response(
            &invalid,
            "400 Bad Request",
            "error",
            "This sign-in link is not valid",
        );
        let failure = deliver(
            port,
            &format!("GET /callback?error=server_error&state=expected HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n"),
        )
        .await;
        assert_callback_response(
            &failure,
            "200 OK",
            "error",
            "Sign-in could not be completed",
        );
        assert!(matches!(
            waiting.await.unwrap(),
            Some(CallbackOutcome::Denied { cancelled: false })
        ));
    }

    async fn loopback() -> (TcpListener, u16, Url) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let redirect = Url::parse(&format!("http://127.0.0.1:{port}/callback")).unwrap();
        (listener, port, redirect)
    }

    async fn deliver(port: u16, raw: &str) -> String {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        stream.write_all(raw.as_bytes()).await.unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).await.unwrap();
        response
    }

    #[test]
    fn callback_checks_exact_destination_and_pending_state() {
        let valid = request("/callback?code=fixture&state=expected");
        assert!(matches!(
            outcome(&valid, "expected"),
            Some(CallbackOutcome::Authorized(_))
        ));
        assert!(outcome(&valid, "expired").is_none());
        assert!(outcome(&valid.replace("53211", "53212"), "expected").is_none());
        assert!(outcome(
            &valid.replace("code=fixture", "code=fixture&code=second"),
            "expected"
        )
        .is_none());
    }

    #[test]
    fn authorized_callback_returns_the_exact_code_and_state() {
        let valid = request("/callback?code=fixture&state=expected");
        match outcome(&valid, "expected") {
            Some(CallbackOutcome::Authorized(fields)) => {
                assert_eq!(fields, json!({"state": "expected", "code": "fixture"}));
            }
            _ => panic!("expected an authorized callback"),
        }
    }

    #[test]
    fn denied_callback_is_recognised_for_the_pending_state() {
        let denied = request("/callback?error=access_denied&state=expected");
        assert!(matches!(
            outcome(&denied, "expected"),
            Some(CallbackOutcome::Denied { cancelled: true })
        ));
        let described = request(
            "/callback?error=access_denied&error_description=No%20thanks&state=expected",
        );
        assert!(matches!(
            outcome(&described, "expected"),
            Some(CallbackOutcome::Denied { cancelled: true })
        ));
    }

    #[test]
    fn denial_rejects_wrong_state_host_and_duplicate_or_mixed_fields() {
        let denied = request("/callback?error=access_denied&state=expected");
        assert!(outcome(&denied, "expired").is_none());
        assert!(outcome(&denied.replace("53211", "53212"), "expected").is_none());
        assert!(outcome(
            &request("/callback?error=access_denied&error=again&state=expected"),
            "expected"
        )
        .is_none());
        assert!(outcome(
            &request("/callback?error=access_denied&code=fixture&state=expected"),
            "expected"
        )
        .is_none());
        assert!(outcome(
            &request("/callback?error=access_denied&error_description=a&error_description=b&state=expected"),
            "expected"
        )
        .is_none());
        assert!(outcome(
            &request("/callback?error=access_denied&state=expected&iss=extra"),
            "expected"
        )
        .is_none());
    }

    #[test]
    fn callback_rejects_fragments_empty_codes_duplicate_state_and_other_paths() {
        assert!(outcome(
            &request("/callback?code=fixture&state=expected#frag"),
            "expected"
        )
        .is_none());
        assert!(outcome(&request("/callback?code=&state=expected"), "expected").is_none());
        assert!(outcome(
            &request("/callback?code=fixture&state=expected&state=expected"),
            "expected"
        )
        .is_none());
        assert!(outcome(
            &request("/other?code=fixture&state=expected"),
            "expected"
        )
        .is_none());
        assert!(outcome(
            &request("/callback?code=fixture&state=expected&extra=1"),
            "expected"
        )
        .is_none());
        let doubled_host = format!(
            "GET /callback?code=fixture&state=expected HTTP/1.1\r\nHost: 127.0.0.1:{PORT}\r\nHost: 127.0.0.1:{PORT}\r\n\r\n"
        );
        assert!(outcome(&doubled_host, "expected").is_none());
    }

    #[test]
    fn coded_errors_serialize_structured_codes() {
        let plain: Value =
            serde_json::from_str(&coded_error("cancelled", "Sign-in cancelled.", None)).unwrap();
        assert_eq!(
            plain,
            json!({"code": "cancelled", "message": "Sign-in cancelled."})
        );
        let with_origin: Value = serde_json::from_str(&coded_error(
            "origin_mismatch",
            "Use the canonical address.",
            Some("https://ragtime.example.com"),
        ))
        .unwrap();
        assert_eq!(with_origin["code"], "origin_mismatch");
        assert_eq!(
            with_origin["canonical_origin"],
            "https://ragtime.example.com"
        );
    }

    #[test]
    fn pairing_errors_forward_the_structured_detail_or_fall_back() {
        let body = json!({"detail": {
            "code": "already_paired",
            "message": "This server is already paired.",
            "canonical_origin": "https://ragtime.example.com",
        }});
        let forwarded: Value = serde_json::from_str(&pairing_error(&body)).unwrap();
        assert_eq!(forwarded, body["detail"]);
        let fallback: Value =
            serde_json::from_str(&pairing_error(&json!({"detail": "boom"}))).unwrap();
        assert_eq!(fallback["code"], "verification_failed");
    }

    #[test]
    fn server_addresses_must_be_bare_allowed_origins() {
        assert!(server_origin("https://ragtime.example.com").is_some());
        for good in [
            "http://app.lvh.me:8000/",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ] {
            assert_eq!(
                server_origin(good).unwrap().origin().ascii_serialization(),
                "http://127.0.0.1:8000",
                "{good}"
            );
        }
        for bad in [
            "http://ragtime.example.com",
            "http://192.168.1.5:8000",
            "http://app.lvh.me.example.com",
            "http://user@app.lvh.me:8000",
            "https://user@ragtime.example.com",
            "https://user:secret@ragtime.example.com",
            "https://ragtime.example.com?x=1",
            "https://ragtime.example.com#top",
            "not a url",
        ] {
            assert!(server_origin(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn operation_ids_are_bounded_ascii() {
        assert!(operation_id_valid("op-1"));
        assert!(operation_id_valid(&"a".repeat(128)));
        assert!(!operation_id_valid(""));
        assert!(!operation_id_valid(&"a".repeat(129)));
        assert!(!operation_id_valid("ö"));
    }

    #[tokio::test]
    async fn wait_for_code_returns_the_authorized_code_and_answers_the_browser() {
        let (listener, port, redirect) = loopback().await;
        let waiting =
            tokio::spawn(async move { wait_for_code(listener, &redirect, "expected").await });
        let response = deliver(
            port,
            &format!(
                "GET /callback?code=fixture&state=expected HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n"
            ),
        )
        .await;
        assert!(response.starts_with("HTTP/1.1 200 OK"));
        assert_callback_response(
            &response,
            "200 OK",
            "success",
            "Return to Ragtime to finish connecting",
        );
        match waiting.await.unwrap() {
            Some(CallbackOutcome::Authorized(fields)) => {
                assert_eq!(fields["code"], "fixture");
            }
            _ => panic!("expected the authorized code"),
        }
    }

    #[tokio::test]
    async fn wait_for_code_reports_denial_and_closes_the_tab_with_a_message() {
        let (listener, port, redirect) = loopback().await;
        let waiting =
            tokio::spawn(async move { wait_for_code(listener, &redirect, "expected").await });
        let response = deliver(
            port,
            &format!(
                "GET /callback?error=access_denied&state=expected HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n"
            ),
        )
        .await;
        assert!(response.starts_with("HTTP/1.1 200 OK"));
        assert_callback_response(
            &response,
            "200 OK",
            "cancelled",
            "Sign-in was cancelled",
        );
        assert!(matches!(
            waiting.await.unwrap(),
            Some(CallbackOutcome::Denied { cancelled: true })
        ));
    }

    #[tokio::test]
    async fn cancelling_a_pending_connect_closes_the_loopback_listener() {
        let (listener, port, redirect) = loopback().await;
        let (cancel_sender, mut cancel) = oneshot::channel::<()>();
        let flow = tokio::spawn(async move {
            tokio::select! {
                _ = &mut cancel => "cancelled",
                _ = wait_for_code(listener, &redirect, "expected") => "finished",
            }
        });
        cancel_sender.send(()).unwrap();
        assert_eq!(flow.await.unwrap(), "cancelled");
        assert!(TcpStream::connect(("127.0.0.1", port)).await.is_err());
    }

    const STATE: &str = "expected-state-0123456789abcdef0123";

    fn authorization_url() -> Url {
        Url::parse(&format!(
            "https://ragtime.example.com/authorize?state={STATE}"
        ))
        .unwrap()
    }

    #[tokio::test]
    async fn cancelling_while_begin_is_pending_skips_the_browser_and_closes_the_listener() {
        let (listener, port, redirect) = loopback().await;
        let (cancel_sender, cancel) = oneshot::channel::<()>();
        let (begin_started, begin_signal) = oneshot::channel::<()>();
        let opened = Cell::new(false);
        let remote_calls = Cell::new(0);
        let remote_calls_ref = &remote_calls;
        let begin = async {
            let _ = begin_started.send(());
            std::future::pending::<Result<(Url, String), String>>().await
        };
        let flow = run_connect_flow(
            cancel,
            listener,
            &redirect,
            begin,
            |_: &Url| {
                opened.set(true);
                true
            },
            |_: Value| async { Err::<(StatusCode, Value), String>("finish must not run".into()) },
            || async move { remote_calls_ref.set(remote_calls_ref.get() + 1) },
        );
        let driver = async {
            begin_signal.await.unwrap();
            cancel_sender.send(()).unwrap();
        };
        let (result, ()) = tokio::join!(flow, driver);
        assert_eq!(
            result.unwrap_err(),
            coded_error("cancelled", "Sign-in cancelled.", None)
        );
        assert!(!opened.get());
        assert_eq!(remote_calls.get(), 1);
        assert!(TcpStream::connect(("127.0.0.1", port)).await.is_err());
    }

    #[tokio::test]
    async fn cancelling_while_waiting_for_the_callback_closes_the_listener() {
        let (listener, port, redirect) = loopback().await;
        let (cancel_sender, cancel) = oneshot::channel::<()>();
        let (opened_signal, opened) = oneshot::channel::<()>();
        let remote_calls = Cell::new(0);
        let remote_calls_ref = &remote_calls;
        let flow = run_connect_flow(
            cancel,
            listener,
            &redirect,
            async { Ok::<_, String>((authorization_url(), STATE.to_owned())) },
            |_: &Url| {
                let _ = opened_signal.send(());
                true
            },
            |_: Value| async { Err::<(StatusCode, Value), String>("finish must not run".into()) },
            || async move { remote_calls_ref.set(remote_calls_ref.get() + 1) },
        );
        let driver = async {
            opened.await.unwrap();
            cancel_sender.send(()).unwrap();
        };
        let (result, ()) = tokio::join!(flow, driver);
        assert_eq!(
            result.unwrap_err(),
            coded_error("cancelled", "Sign-in cancelled.", None)
        );
        assert_eq!(remote_calls.get(), 1);
        assert!(TcpStream::connect(("127.0.0.1", port)).await.is_err());
    }

    #[tokio::test]
    async fn cancel_after_the_callback_does_not_mask_a_committed_pairing() {
        let (listener, port, redirect) = loopback().await;
        let (cancel_sender, cancel) = oneshot::channel::<()>();
        let (finish_started, finish_signal) = oneshot::channel::<()>();
        let (release_finish, finish_release) = oneshot::channel::<(StatusCode, Value)>();
        let committed = json!({"id": "server-1", "status": "paired"});
        let remote_calls = Cell::new(0);
        let remote_calls_ref = &remote_calls;
        let flow = run_connect_flow(
            cancel,
            listener,
            &redirect,
            async { Ok::<_, String>((authorization_url(), STATE.to_owned())) },
            |_: &Url| true,
            |_: Value| async move {
                let _ = finish_started.send(());
                Ok::<_, String>(finish_release.await.unwrap())
            },
            || async move { remote_calls_ref.set(remote_calls_ref.get() + 1) },
        );
        let driver = async {
            let delivered = deliver(
                port,
                &format!(
                    "GET /callback?code=fixture&state={STATE} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n"
                ),
            )
            .await;
            assert_callback_response(
                &delivered,
                "200 OK",
                "success",
                "Return to Ragtime to finish connecting",
            );
            finish_signal.await.unwrap();
            cancel_sender.send(()).unwrap();
            release_finish.send((StatusCode::OK, committed.clone())).unwrap();
        };
        let (result, ()) = tokio::join!(flow, driver);
        assert_eq!(result.unwrap(), committed);
        assert_eq!(remote_calls.get(), 0);
    }

    #[tokio::test]
    async fn finish_rejected_as_cancelled_before_commit_reports_cancelled() {
        let (listener, port, redirect) = loopback().await;
        let (_cancel_sender, cancel) = oneshot::channel::<()>();
        let remote_calls = Cell::new(0);
        let remote_calls_ref = &remote_calls;
        let flow = run_connect_flow(
            cancel,
            listener,
            &redirect,
            async { Ok::<_, String>((authorization_url(), STATE.to_owned())) },
            |_: &Url| true,
            |_: Value| async {
                Ok::<_, String>((
                    StatusCode::UNPROCESSABLE_ENTITY,
                    json!({"detail": {"code": "cancelled", "message": "Sign-in cancelled."}}),
                ))
            },
            || async move { remote_calls_ref.set(remote_calls_ref.get() + 1) },
        );
        let callback = format!(
            "GET /callback?code=fixture&state={STATE} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n"
        );
        let driver = deliver(port, &callback);
        let (result, delivered) = tokio::join!(flow, driver);
        assert_callback_response(
            &delivered,
            "200 OK",
            "success",
            "Return to Ragtime to finish connecting",
        );
        let error: Value = serde_json::from_str(&result.unwrap_err()).unwrap();
        assert_eq!(
            error,
            json!({"code": "cancelled", "message": "Sign-in cancelled."})
        );
        assert_eq!(remote_calls.get(), 0);
    }
}
