"""Transport misconfiguration guard for credential-bearing development endpoints."""

from fastapi import HTTPException, Request

from ragtime.config.settings import settings


def effective_scheme(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-proto", "").split(",", 1)[0].strip().lower()
    return "https" if request.url.scheme == "https" or forwarded == "https" else request.url.scheme


def require_secure_transport(request: Request) -> None:
    """Catch HTTPS deployment misconfiguration; proxy headers are not proof of TLS."""
    if (settings.enable_https or settings.session_cookie_secure) and effective_scheme(request) != "https":
        raise HTTPException(status_code=403, detail={"code": "https_required"})
