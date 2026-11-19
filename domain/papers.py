from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field, model_validator

from domain.base import Contract, canonical_json, digest, new_id, utcnow


class PaperMetadata(Contract):
    paper_id: str
    version: int = Field(default=1, ge=1)
    title: str | None = None
    authors: tuple[str, ...] = ()
    abstract: str | None = None
    published: str | None = None
    external_ids: dict[str, str] = Field(default_factory=dict)
    urls: dict[str, str] = Field(default_factory=dict)
    provenance: dict[str, str] = Field(default_factory=dict)

    @property
    def ref(self) -> str:
        return f"metadata:{self.paper_id}:v{self.version}"


class PaperAnalysis(Contract):
    """Generation output deliberately has no metadata fields."""

    paper_id: str
    problem: str = ""
    method: str = ""
    result: str = ""
    limitation: str = ""
    claim_refs: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    gaps: tuple[str, ...] = ()


class SourceDocument(Contract):
    source_id: str = Field(default_factory=new_id)
    paper_id: str
    version: int = Field(default=1, ge=1)
    source_type: Literal["pdf", "html", "abstract"]
    content_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    blob_ref: str
    source_url: str | None = None
    external_version: str | None = None
    fetched_at: datetime = Field(default_factory=utcnow)

    @property
    def ref(self) -> str:
        return f"source:{self.source_id}:v{self.version}"


class ParsedRepresentation(Contract):
    extraction_id: str = Field(default_factory=new_id)
    source_ref: str
    source_hash: str
    extractor_version: str
    representation_hash: str
    sections: dict[str, str] = Field(default_factory=dict)
    tables: dict[str, dict[str, Any]] = Field(default_factory=dict)
    pages: dict[int, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def verify_hash(self):
        expected = digest(canonical_json({"sections": self.sections, "tables": self.tables,"pages":self.pages}).encode())
        if self.representation_hash != expected:
            raise ValueError("Parsed representation hash does not match content")
        return self

    @classmethod
    def build(cls, source: SourceDocument, extractor_version: str, *, sections=None, tables=None, pages=None):
        payload = {"sections": sections or {}, "tables": tables or {},"pages":pages or {}}
        return cls(source_ref=source.ref, source_hash=source.content_hash,
                   extractor_version=extractor_version,
                   representation_hash=digest(canonical_json(payload).encode()), **payload)

    @property
    def ref(self) -> str:
        return f"extraction:{self.extraction_id}"


def from_legacy(paper) -> tuple[PaperMetadata, PaperAnalysis | None]:
    """Snapshot legacy metadata without making it writable by generation output."""
    metadata = PaperMetadata(
        paper_id=paper.paper_id, title=paper.title, authors=tuple(paper.authors),
        abstract=paper.summary or None, published=paper.published or None,
        external_ids={k:v for k,v in {"arxiv":paper.arxiv_id,"doi":paper.doi,"openalex":paper.openalex_id}.items() if v},
        urls={k: v for k, v in {"abstract": paper.arxiv_abs_url, "html": paper.arxiv_html_url,
                               "pdf": paper.pdf_url,"source":paper.source_url}.items() if v},
        provenance={"legacy_metadata_status": paper.metadata_status,**paper.metadata_provenance},
    )
    analysis = None
    if paper.notes:
        analysis = PaperAnalysis(paper_id=paper.paper_id, **{
            k: getattr(paper.notes, k) for k in ("problem", "method", "result", "limitation")})
    return metadata, analysis


def apply_analysis(paper, analysis: PaperAnalysis):
    """Return a deep copy; only PMRL fields may cross this compatibility boundary."""
    from state import PMRLNotes

    if paper.paper_id != analysis.paper_id:
        raise ValueError("Analysis belongs to another paper")
    result = paper.model_copy(deep=True)
    fields = {k: getattr(analysis, k) for k in ("problem", "method", "result", "limitation")}
    result.notes = result.notes.model_copy(update=fields) if result.notes else PMRLNotes(**fields)
    # Completion of execution is not semantic validation.
    result.notes_quality = "unknown"
    return result
