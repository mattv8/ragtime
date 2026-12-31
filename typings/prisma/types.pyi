from datetime import datetime
from typing import Any, TypedDict

# Fallback typing surface for prisma.types generated symbols.
# Keep this permissive because generated symbols vary with schema.

# Fields constructed by the shared token-rotation repository.
class AppSettingsUpdateInput(TypedDict, total=False):
    openaiCodexAccessToken: str
    openaiCodexRefreshToken: str
    openaiCodexTokenExpiresAt: datetime | None
    openaiCodexAccountId: str

def __getattr__(name: str) -> Any: ...
