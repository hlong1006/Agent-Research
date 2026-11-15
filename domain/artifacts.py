from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from domain.base import Contract, canonical_json, digest, new_id


class Artifact(Contract):
    artifact_id: str = Field(default_factory=new_id)
    version: int = Field(default=1, ge=1)
    run_id: str
    owner_scope: str = "local"
    kind: str
    producer_task_id: str | None = None
    producer_attempt_id: str | None = None
    input_refs: tuple[str, ...] = ()
    quality: Literal["unverified", "accepted", "partial"] = "unverified"
    schema_version: int = 1
    cache_key: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)

    @property
    def ref(self) -> str:
        return f"artifact:{self.artifact_id}:v{self.version}"

    @property
    def content_hash(self) -> str:
        return digest(canonical_json(self.payload).encode())
