use crate::{request_for_launch, Shared};
use reqwest::{Method, Url};
use serde_json::{json, Value};
use std::time::Duration;
use tauri::State;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
    time::timeout,
};

const ERROR: &str = "Could not verify the Ragtime sign-in";

fn callback(request: &str, redirect: &Url, expected: &str) -> Option<Value> {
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
    for (field, value) in target.query_pairs() {
        match field.as_ref() {
            "state" if state.is_none() => state = Some(value),
            "code" if code.is_none() && !value.is_empty() => code = Some(value),
            _ => return None,
        }
    }
    if state? != expected {
        return None;
    }
    Some(json!({"state":expected,"code":code?}))
}

async fn wait_for_code(
    listener: TcpListener,
    redirect: &Url,
    expected: &str,
) -> Result<Value, String> {
    for _ in 0..8 {
        let (mut stream, peer) = listener.accept().await.map_err(|_| ERROR)?;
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
        if let Some(response) = std::str::from_utf8(&request)
            .ok()
            .and_then(|raw| callback(raw, redirect, expected))
        {
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nCache-Control: no-store\r\nConnection: close\r\n\r\nReturn to Ragtime to finish signing in.").await;
            return Ok(response);
        }
        let _ = stream
            .write_all(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
            .await;
    }
    Err(ERROR.into())
}

#[tauri::command]
pub async fn desktop_connect_company(
    resource: String,
    launch_id: String,
    state: State<'_, Shared>,
) -> Result<Value, String> {
    let route = Url::parse(&resource).map_err(|_| ERROR)?;
    if route.scheme() != "https" || !route.username().is_empty() || route.password().is_some() {
        return Err(ERROR.into());
    }
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .await
        .map_err(|_| ERROR)?;
    let port = listener.local_addr().map_err(|_| ERROR)?.port();
    let redirect = Url::parse(&format!("http://127.0.0.1:{port}/callback")).map_err(|_| ERROR)?;
    let response: Value = request_for_launch(
        &state,
        Method::POST,
        "/desktop/company/begin",
        Some(&launch_id),
    )
    .await?
    .json(&json!({"resource":resource,"redirect":redirect.as_str()}))
    .send()
    .await
    .map_err(|_| ERROR)?
    .error_for_status()
    .map_err(|_| ERROR)?
    .json()
    .await
    .map_err(|_| ERROR)?;
    let authorization =
        Url::parse(response["authorization"].as_str().ok_or(ERROR)?).map_err(|_| ERROR)?;
    if authorization.origin() != route.origin() || authorization.path() != "/authorize" {
        return Err(ERROR.into());
    }
    let expected = authorization
        .query_pairs()
        .find(|(key, _)| key == "state")
        .map(|(_, value)| value.into_owned())
        .filter(|value| value.len() >= 32)
        .ok_or(ERROR)?;
    open::that(authorization.as_str()).map_err(|_| "Cannot open the system browser")?;
    let code = timeout(
        Duration::from_secs(180),
        wait_for_code(listener, &redirect, &expected),
    )
    .await
    .map_err(|_| ERROR)??;
    request_for_launch(
        &state,
        Method::POST,
        "/desktop/company/finish",
        Some(&launch_id),
    )
    .await?
    .json(&code)
    .send()
    .await
    .map_err(|_| ERROR)?
    .error_for_status()
    .map_err(|_| ERROR)?
    .json()
    .await
    .map_err(|_| ERROR.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn callback_checks_exact_destination_and_pending_state() {
        let redirect = Url::parse("http://127.0.0.1:53211/callback").unwrap();
        let valid =
            "GET /callback?code=fixture&state=expected HTTP/1.1\r\nHost: 127.0.0.1:53211\r\n\r\n";
        assert!(callback(valid, &redirect, "expected").is_some());
        assert!(callback(valid, &redirect, "expired").is_none());
        assert!(callback(&valid.replace("53211", "53212"), &redirect, "expected").is_none());
        assert!(callback(
            &valid.replace("code=fixture", "code=fixture&code=second"),
            &redirect,
            "expected"
        )
        .is_none());
    }
}
