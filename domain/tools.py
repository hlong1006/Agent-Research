from enum import StrEnum
from typing import Any, Literal

from pydantic import Field, model_validator

from domain.base import Contract


class ErrorCode(StrEnum):
    TIMEOUT = "TIMEOUT"
    RATE_LIMIT = "RATE_LIMIT"
    UPSTREAM_5XX = "UPSTREAM_5XX"
    INVALID_INPUT = "INVALID_INPUT"
    UNSUPPORTED_SOURCE = "UNSUPPORTED_SOURCE"
    INVALID_OUTPUT_SCHEMA = "INVALID_OUTPUT_SCHEMA"
    SOURCE_INCOMPLETE = "SOURCE_INCOMPLETE"
    MISSING_TABLE_CONTEXT = "MISSING_TABLE_CONTEXT"
    EVIDENCE_MISMATCH = "EVIDENCE_MISMATCH"
    CLAIM_CONTRADICTED = "CLAIM_CONTRADICTED"
    STALE_DEPENDENCY = "STALE_DEPENDENCY"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    DEADLINE_EXCEEDED = "DEADLINE_EXCEEDED"
    CANCELLED = "CANCELLED"
    PERMISSION_DENIED = "PERMISSION_DENIED"


class ToolError(Contract):
    code: ErrorCode
    message: str

    @property
    def retryable(self) -> bool:
        return self.code in {ErrorCode.TIMEOUT, ErrorCode.RATE_LIMIT, ErrorCode.UPSTREAM_5XX}


class ToolResult(Contract):
    tool: str
    status: Literal["ok", "partial", "not_found", "error"]
    data: Any = None
    source_refs: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    error: ToolError | None = None
    duration_ms: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def error_is_not_success(self):
        if (self.status == "error") != (self.error is not None):
            raise ValueError("Only error status has an error; empty search is not_found")
        return self
