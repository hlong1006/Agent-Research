from datetime import datetime
from typing import Any

from pydantic import Field

from domain.base import Contract, utcnow


class Event(Contract):
    run_id: str
    seq: int = Field(ge=1)
    type: str
    task_id: str | None = None
    timestamp: datetime = Field(default_factory=utcnow)
    data: dict[str, Any] = Field(default_factory=dict)
    schema_version: int = 1
