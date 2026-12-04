"""Account-only download of canonical native skills."""

from __future__ import annotations

import io
import re
import zipfile
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response

from ragtime.content_protection.external import authorize_external_content, public_error_detail
from ragtime.userspace.development_access import DevelopmentPrincipal, resolve_development_principal
from ragtime.userspace.development_accounts import AccountDevelopmentService
from ragtime.userspace.development_bootstrap import build_user_skill_pack, skills_revision
from ragtime.userspace.development_transport import require_secure_transport

router = APIRouter(
    prefix="/indexes/userspace/development/skill-pack",
    tags=["User Space Development"],
    dependencies=[Depends(require_secure_transport)],
)
Client = Literal["opencode", "claude-code", "codex"]
PROFILES = {
    "opencode": ("~/.config/opencode/skills", "%USERPROFILE%\\.config\\opencode\\skills", "Restart OpenCode. Skills load when it starts."),
    "claude-code": ("~/.claude/skills", "%USERPROFILE%\\.claude\\skills", "Start a new Claude Code session."),
    "codex": ("~/.agents/skills", "%USERPROFILE%\\.agents\\skills", "Restart Codex, then check /skills."),
}
MAX_FILES = 1000
MAX_PACK_BYTES = 5 * 1024 * 1024
SAFE_PATH = re.compile(r"ragtime-[a-z0-9-]+/(?:SKILL\.md|references/[0-9]{3}\.md|scripts/[a-z0-9_-]+\.py)\Z")


async def _authorize(candidate: object, direction: str, principal: DevelopmentPrincipal, operation: str) -> None:
    try:
        await authorize_external_content(candidate, direction=direction, principal=principal, surface="development", operation=operation)
    except Exception as exc:
        if hasattr(exc, "public_detail"):
            raise HTTPException(status_code=403, detail=public_error_detail(exc)) from exc
        raise


def _archive(pack: dict[str, str]) -> bytes:
    if len(pack) > MAX_FILES:
        raise HTTPException(status_code=413, detail="Skill pack exceeds delivery limit")
    output = io.BytesIO()
    size = 0
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path, text in sorted(pack.items()):
            if path != "INSTALL.md" and not SAFE_PATH.fullmatch(path):
                raise HTTPException(status_code=500, detail="Invalid skill pack path")
            data = text.encode("utf-8")
            size += len(data)
            if size > MAX_PACK_BYTES:
                raise HTTPException(status_code=413, detail="Skill pack exceeds delivery limit")
            info = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compresslevel=9)
    result = output.getvalue()
    if len(result) > MAX_PACK_BYTES:
        raise HTTPException(status_code=413, detail="Skill pack exceeds delivery limit")
    return result


async def _prepare(client: Client, revision: str | None, principal: DevelopmentPrincipal, operation: str) -> tuple[dict[str, str], str, str, bytes]:
    if not AccountDevelopmentService.can_use_account_tools(principal):
        raise HTTPException(status_code=403, detail="account_tools_unavailable")
    await _authorize({"client": client, "revision": revision}, "inbound", principal, operation)
    pack = build_user_skill_pack()
    current = skills_revision(pack=pack)
    if revision is not None and revision != current:
        raise HTTPException(status_code=409, detail={"code": "stale_revision"})
    install_dir, windows_install_dir, reload = PROFILES[client]
    install = (
        "# Install Ragtime skills\n\n"
        f"Extract the skill directories into `{install_dir}` (Windows: `{windows_install_dir}`).\n\n"
        f"{reload}\n\n"
        f"Skills revision: `{current}`. Compare the effective revision with the workspace context; "
        "if stale or unknown, use the authorized document reader. Project-specific `ragtime-*` skills "
        "may override user-level skills through native discovery.\n\n"
        "This archive contains no configuration or credentials.\n"
    )
    return pack, current, install, _archive({**pack, "INSTALL.md": install})


@router.get("/manifest")
async def skill_pack_manifest(client: Client, response: Response, principal: DevelopmentPrincipal = Depends(resolve_development_principal)) -> dict:
    pack, revision, _, archive = await _prepare(client, None, principal, "skill_pack_manifest")
    install_dir, windows_install_dir, reload = PROFILES[client]
    result = {
        "client": client,
        "skills_revision": revision,
        "skill_count": sum(path.endswith("/SKILL.md") for path in pack),
        "bytes": len(archive),
        "filename": f"ragtime-skills-{client}-{revision[:8]}.zip",
        "install_dir": install_dir,
        "windows_install_dir": windows_install_dir,
        "reload": reload,
    }
    await _authorize(result, "outbound", principal, "skill_pack_manifest")
    response.headers["Cache-Control"] = "private, no-store"
    return result


@router.get("")
async def download_skill_pack(
    client: Client, revision: str | None = None, principal: DevelopmentPrincipal = Depends(resolve_development_principal)
) -> Response:
    pack, current, install, archive = await _prepare(client, revision, principal, "skill_pack")
    await _authorize(install, "outbound", principal, "skill_pack")
    await _authorize(pack, "outbound", principal, "skill_pack")
    return Response(
        archive,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="ragtime-skills-{client}-{current[:8]}.zip"',
            "Cache-Control": "private, no-store",
            "ETag": f'"{current}"',
            "X-Ragtime-Guidance-Revision": current,
        },
    )
