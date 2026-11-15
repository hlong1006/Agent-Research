from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import Field, model_validator

from domain.base import Contract, canonical_json, digest, new_id


class Mode(StrEnum):
    CODE = "code"
    SINGLE_LLM = "single_llm"
    AGENT_LOOP = "agent_loop"


class Resources(Contract):
    tokens: int = Field(default=0, ge=0)
    llm_calls: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    cost_microunits: int = Field(default=0, ge=0)

    def plus(self, other: Resources) -> Resources:
        return Resources(**{k: getattr(self, k) + getattr(other, k) for k in type(self).model_fields})

    def fits(self, limit: Resources) -> bool:
        return all(getattr(self, k) <= getattr(limit, k) for k in type(self).model_fields)


class RunSpec(Contract):
    run_id: str = Field(default_factory=new_id)
    owner_scope: str = "local"
    budget: Resources
    deadline: datetime | None = None
    provider_concurrency: int = Field(default=3, ge=1)
    policy_version: str = "policy-v1"

    @model_validator(mode="after")
    def aware_deadline(self):
        if self.deadline is not None and self.deadline.utcoffset() is None:
            raise ValueError("Deadline requires timezone")
        return self


class TaskFacts(Contract):
    deterministic: bool = False
    input_sufficient: bool = True
    actionable_gap: bool = False
    needs_manager: bool = False
    permissions_ok: bool = True
    inputs_valid: bool = True
    no_progress: bool = False
    reuse_ref: str | None = None


class TaskSpec(Contract):
    task_id: str = Field(default_factory=new_id)
    run_id: str
    role: Literal["runtime", "manager", "discovery", "analyst", "reviewer", "synthesis"]
    task_kind: str
    objective: str
    input_refs: tuple[str, ...] = ()
    dependency_ids: tuple[str, ...] = ()
    allowed_capabilities: tuple[str, ...] = ()
    acceptance_criteria: tuple[str, ...] = ()
    facts: TaskFacts = Field(default_factory=TaskFacts)
    attempt_budget: Resources = Field(default_factory=Resources)
    max_attempts: int = Field(default=1, ge=1)
    max_steps: int = Field(default=6, ge=1)
    max_repairs: int = Field(default=2, ge=0)
    repair_of: str | None = None
    claim_lineage_ids: tuple[str, ...] = ()
    allow_partial_dependencies: bool = False
    idempotency_key: str = Field(default_factory=new_id)
    schema_version: int = 1
    generation_fingerprint: str = "offline-v1"
    provider_id: str = "default"

    @property
    def cache_key(self) -> str:
        return digest(canonical_json({k:getattr(self,k) for k in (
            "role","task_kind","objective","input_refs","acceptance_criteria","generation_fingerprint","provider_id")}).encode())

    @model_validator(mode="after")
    def repair_has_lineage(self):
        if self.repair_of and not self.claim_lineage_ids:
            raise ValueError("Repair requires claim lineage IDs")
        return self


class PolicyDecision(Contract):
    task_id: str
    policy_version: str = "policy-v1"
    disposition: Literal["execute", "reuse", "defer", "partial", "fail"]
    mode: Mode | None = None
    reason_codes: tuple[str, ...]
    executor: str | None = None


class TaskResult(Contract):
    task_id: str
    attempt_id: str
    status: Literal["completed", "partial", "failed", "cancelled"]
    artifact_refs: tuple[str, ...] = ()
    structured_summary: dict[str, Any] = Field(default_factory=dict)
    gaps: tuple[str, ...] = ()
    usage: Resources = Field(default_factory=Resources)
    usage_unknown: bool = False
    error_code: str | None = None
