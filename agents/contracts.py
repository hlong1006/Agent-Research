from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from domain.base import Contract

ConceptFacet=Literal["definition","components","data_flow","mechanism","variants"]


class ChatAnswer(Contract):
    answer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)]


ExplanationText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=3500)]


class ConceptExplanation(Contract):
    definition: ExplanationText
    components: list[ExplanationText] = Field(min_length=3, max_length=8)
    workflow: ExplanationText
    example: ExplanationText
    applications: ExplanationText

    def markdown(self, *, vietnamese: bool) -> str:
        headings = (
            ("Khái niệm", "Thành phần và vai trò", "Cách hoạt động", "Ví dụ thực tế", "Ứng dụng")
            if vietnamese else
            ("Definition", "Components and roles", "How it works", "Example", "Applications")
        )
        components = "\n".join("- " + item for item in self.components)
        return "\n\n".join(
            f"### {heading}\n\n{body}"
            for heading, body in zip(headings, (self.definition, components, self.workflow, self.example, self.applications))
        )


class FoundationSource(Contract):
    title: str = Field(min_length=1)
    arxiv_id: str | None = Field(default=None,pattern=r"^\d{4}\.\d{4,5}(?:v\d+)?$")


class ResearchPlan(Contract):
    subquestions: list[str] = Field(min_length=1,max_length=6)
    queries: list[str] = Field(min_length=1,max_length=4)
    foundations: list[FoundationSource] = Field(default_factory=list,max_length=2)


class PlanPatch(Contract):
    queries: list[str] = Field(max_length=3)
    reason: str


class CandidateScore(Contract):
    paper_id: str
    score: float = Field(ge=0,le=1)
    subquestions: list[int] = Field(default_factory=list)
    primary_subquestion: int | None = None
    foundation_relevance: float = Field(default=0,ge=0,le=1)
    reason: str = ""


class CandidateScores(Contract):
    scores: list[CandidateScore]


class ConceptPart(Contract):
    name: str = Field(min_length=1)
    role: str = Field(min_length=1)


class ConceptStep(Contract):
    input: str = Field(min_length=1)
    operation: str = Field(min_length=1)
    output: str = Field(min_length=1)


class GeneratedClaim(Contract):
    statement: str
    aspect: Literal["overview","problem","method","application","result","limitation"] = "result"
    concept_facet: ConceptFacet | None = None
    concept_scope: Literal["general","canonical","specific_variant"] = "specific_variant"
    concept_parts: list[ConceptPart] = Field(default_factory=list,max_length=8)
    concept_steps: list[ConceptStep] = Field(default_factory=list,max_length=8)
    evidence_refs: list[str] = Field(min_length=1,max_length=8)
    kind: Literal["extracted","derived","interpretation"] = "extracted"
    facts: dict[str,str] = Field(default_factory=dict)


class AnalysisOutput(Contract):
    problem: str = ""
    method: str = ""
    result: str = ""
    limitation: str = ""
    claims: list[GeneratedClaim] = Field(default_factory=list,max_length=10)
    missing_sections: list[str] = Field(default_factory=list,max_length=5)


class ClaimVerdict(Contract):
    claim_ref: str
    verdict: Literal["supported","contradicted","insufficient_evidence"]
    reason: str
    concept_scope_supported: bool | None = None


class ReviewOutput(Contract):
    verdicts: list[ClaimVerdict]
    requested_sections: list[str] = Field(default_factory=list,max_length=4)


class SynthesisBlock(Contract):
    statement: str
    section: Literal["overview","theory","applications","comparison","limitations"] = "overview"
    concept_facet: ConceptFacet | None = None
    claim_refs: list[str] = Field(min_length=1)


class SynthesisOutput(Contract):
    blocks: list[SynthesisBlock] = Field(default_factory=list,max_length=12)
    gaps: list[str] = Field(default_factory=list,max_length=8)
