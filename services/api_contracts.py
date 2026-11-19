"""Public hybrid DTOs; storage/runtime records never become HTTP responses directly."""
from typing import Literal

from pydantic import BaseModel,Field

from domain.evidence import Locator,TableContext
from domain.tasks import Resources


class ExecutionTaskDTO(BaseModel):
    taskId:str
    role:str
    kind:str
    status:str
    mode:Literal["code","single_llm","agent_loop","reuse"]|None=None


class ExecutionDTO(BaseModel):
    domainStatus:str
    tasks:list[ExecutionTaskDTO]
    budget:dict[str,Resources]=Field(default_factory=dict)
    managerInvocations:int=0
    managerReasons:list[str]=Field(default_factory=list)
    contextMode:Literal["new_research","report_followup"]|None=None


class ClaimDTO(BaseModel):
    claimRef:str
    statement:str
    verdict:Literal["unverified","supported","contradicted","insufficient_evidence"]
    evidenceRefs:list[str]


class EvidenceDTO(BaseModel):
    evidenceRef:str
    paperId:str
    sourceRef:str
    sourceKind:str
    sourceHash:str
    locator:Locator
    excerpt:str
    table:TableContext|None=None
