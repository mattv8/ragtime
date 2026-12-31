from datetime import datetime
from typing import Any

class _Model:
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
    def __getattr__(self, name: str) -> Any: ...

class IndexJob(_Model): ...
class IndexMetadata(_Model): ...

class InstructionSkill(_Model):
    id: str
    toolConfigId: str | None
    mcpRouteId: str | None
    defaultRoute: bool
    name: str
    description: str
    content: str
    mode: str
    enabled: bool
    sortOrder: int
    createdAt: datetime
    updatedAt: datetime

class User(_Model): ...

def __getattr__(name: str) -> Any: ...
