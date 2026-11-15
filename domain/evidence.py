from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from domain.base import Contract, canonical_json, digest, new_id


Verdict = Literal["unverified", "supported", "contradicted", "insufficient_evidence"]


class Locator(Contract):
    section_id: str | None = None
    page: int | None = Field(default=None, ge=1)
    table_id: str | None = None
    row: int | None = Field(default=None, ge=0)
    column: int | None = Field(default=None, ge=0)


class TableContext(Contract):
    caption: str = ""
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    footnotes: tuple[str, ...] = ()
    setup: str = ""


class Evidence(Contract):
    evidence_id: str = Field(default_factory=new_id)
    paper_id: str
    source_ref: str
    source_hash: str
    extraction_ref: str
    locator: Locator = Field(default_factory=Locator)
    exact_excerpt: str = ""
    table: TableContext | None = None

    @model_validator(mode="after")
    def has_content(self):
        if not self.exact_excerpt.strip() and self.table is None:
            raise ValueError("Evidence requires an excerpt or table context")
        return self

    @property
    def ref(self) -> str:
        return f"evidence:{self.evidence_id}"


class Claim(Contract):
    claim_id: str = Field(default_factory=new_id)
    version: int = Field(default=1, ge=1)
    statement: str
    kind: Literal["extracted", "derived", "interpretation"]
    paper_ids: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    structured_facts: dict[str, Any] = Field(default_factory=dict)
    derived_from: tuple[str, ...] = ()

    @property
    def ref(self) -> str:
        return f"claim:{self.claim_id}:v{self.version}"

    @property
    def content_hash(self) -> str:
        return digest(canonical_json(self).encode())


class Review(Contract):
    review_id: str = Field(default_factory=new_id)
    claim_ref: str
    claim_hash: str
    evidence_refs: tuple[str, ...]
    validation_checks: dict[str, bool] = Field(default_factory=dict)
    semantic_verdict: Verdict = "unverified"
    rationale: str = ""
    policy_version: str = "review-v1"

    @model_validator(mode="after")
    def supported_requires_evidence(self):
        if self.semantic_verdict == "supported" and not self.evidence_refs:
            raise ValueError("Supported verdict requires evidence")
        return self

    @property
    def ref(self) -> str:
        return f"review:{self.review_id}"
