import pytest

from agents.hybrid import HybridEngine
from bench.research_fixtures import FixtureModel,FixtureReader,paper,CONCEPT_PARTS,CONCEPT_STEPS
from services.concept_explanation import missing
from services.discovery import Candidate,select_diverse
from tests.test_hybrid_research import setup,engine


STATEMENTS={
    "definition":"A coordinated research system is a set of agents collaborating on a shared research task.",
    "components":"A planner delegates tasks to worker agents, and a reviewer checks the findings.",
    "data_flow":"The planner receives a question, workers read sources, the reviewer checks findings, and synthesis returns a report.",
}


def concept_paper():
    value=paper()
    value.title="Coordinated research systems: architecture"
    value.sections["abstract"]=STATEMENTS["definition"]
    value.sections["methodology"]=" ".join(STATEMENTS.values())
    return value


class ConceptModel(FixtureModel):
    def __init__(self,*,scope="general",rubric=True):
        super().__init__();self.scope=scope;self.rubric=rubric

    def generate(self,request,*,limit):
        result=super().generate(request,limit=limit)
        if request["schema"]["title"]=="AnalysisOutput":
            ref=next(e["ref"] for e in request["data"]["packet"]["evidence"] if e.get("section")=="methodology")
            result.output["claims"]=[{"statement":text,"aspect":"method","concept_facet":key,
                "concept_scope":self.scope,"concept_parts":CONCEPT_PARTS if key=="components" else [],
                "concept_steps":CONCEPT_STEPS if key=="data_flow" else [],"evidence_refs":[ref]} for key,text in STATEMENTS.items()]
        if request["schema"]["title"]=="ReviewOutput":
            for verdict in result.output["verdicts"]:verdict["concept_scope_supported"]=self.rubric
        return result


def test_single_paper_explains_concept_parts_and_flow_before_paper_findings_without_extra_call(setup):
    store,_=setup;model=ConceptModel()
    state=engine(store,model).run({"user_query":"Giải thích kiến trúc tổng quát của coordinated research systems",
        "selected_papers":[concept_paper()]},"concept")
    assert state["status"]=="success"
    summary=state["answer_summary"]
    assert summary["lead"]==STATEMENTS["definition"]
    assert [b["heading"] for b in summary["blocks"][:3]]==["Khái niệm và mục đích","Các thành phần và vai trò","Luồng hoạt động"]
    assert summary["blocks"][1]["items"][0]["finding"]==STATEMENTS["components"]
    assert summary["blocks"][2]["items"][0]["finding"]==STATEMENTS["data_flow"]
    assert all(b["claimRefs"] for b in summary["blocks"][:3])
    assert state["final_report"].index("### Luồng hoạt động")<state["final_report"].index("## 2. Paper analyses")
    assert "Planner: Delegates research tasks" in state["final_report"]
    assert "User question → Planner delegates" in state["final_report"]
    assert model.calls==["AnalysisOutput","ReviewOutput"]


def test_rubric_rejection_prevents_importance_or_unchecked_label_becoming_concept(setup):
    store,_=setup
    class Marketing(ConceptModel):
        def generate(self,request,*,limit):
            result=super().generate(request,limit=limit)
            if request["schema"]["title"]=="AnalysisOutput":
                for claim in result.output["claims"]:claim["statement"]="This technology is important and widely used."
            return result
    source=concept_paper();source.sections["methodology"]="This technology is important and widely used."
    # A sentence can be true while failing the architecture-facet rubric.
    state=engine(store,Marketing(rubric=False)).run({"user_query":"kiến trúc tổng quát",
        "selected_papers":[source]},"no_rubric")
    assert state["status"]=="degraded"
    assert "Concept explanation incomplete" in state["final_report"]
    assert not state["answer_summary"]["lead"]==STATEMENTS["definition"]
    assert "important and widely used" not in state["final_report"]
    assert all(b["type"]=="caveats" for b in state["answer_summary"]["blocks"][:3])


def test_variant_architecture_is_not_promoted_to_general_definition(setup):
    store,_=setup
    state=engine(store,ConceptModel(scope="specific_variant")).run({"user_query":"kiến trúc tổng quát",
        "selected_papers":[concept_paper()]},"variant")
    assert state["status"]=="degraded"
    assert "Concept explanation incomplete: definition, components, data_flow" in state["final_report"]
    assert state["answer_summary"]["blocks"][0]["type"]=="caveats"


def test_synthesis_cannot_relabel_result_claim_as_general_architecture(setup):
    store,_=setup
    class Mislabels(FixtureModel):
        def generate(self,request,*,limit):
            result=super().generate(request,limit=limit)
            if request["schema"]["title"]=="SynthesisOutput":
                result.output["blocks"][0]["concept_facet"]="components"
            return result
    state=engine(store,Mislabels()).run({"user_query":"kiến trúc tổng quát","selected_papers":[paper(1),paper(2)]},"relabel")
    assert "no matching general-scope evidence claim" in state["final_report"]
    assert state["answer_summary"]["blocks"][1]["type"]=="caveats"


def test_focused_packet_reads_structural_description_beyond_importance_preamble(setup):
    store,_=setup;reader=FixtureReader(store);value=concept_paper()
    value.sections["methodology"]=("This work is important and widely used. "*230)+" ".join(STATEMENTS.values())
    _,source,parsed=reader.ingest(value)
    old=reader.packet(source,parsed)
    focused=reader.packet(source,parsed,focus="concept",max_chars=12000)
    assert not any(STATEMENTS["components"] in e.get("text","") for e in old["evidence"])
    assert any(STATEMENTS["components"] in e.get("text","") for e in focused["evidence"])
    assert sum(len(e.get("text","")) for e in focused["evidence"])<=12000


def test_concept_request_reserves_a_foundational_source_within_same_paper_budget():
    values=[Candidate(paper_id="application",title="Application results"),Candidate(paper_id="foundation",title="Architecture tutorial")]
    scores={"application":{"score":.99,"subquestions":[1],"foundation_relevance":.1},
            "foundation":{"score":.8,"subquestions":[0],"foundation_relevance":.95}}
    assert select_diverse(values,scores,1,require_foundation=True)[0].paper_id=="foundation"


def test_plain_paper_topic_still_requires_an_architecture_introduction():
    from services.concept_explanation import requested
    assert requested("cho tôi các paper về multi-agent")
    assert requested("cho tôi paper ứng dụng transformer")
    assert requested("Explain how chain-of-thought prompting works",direct=True)
    assert not requested("Explain the reported method",direct=True)
    assert not requested("tổng quan nội dung bài báo",direct=True)


def test_procedure_numbering_does_not_count_as_empirical_numbers():
    from agents.hybrid import numeric_checks
    from domain.evidence import Claim, Evidence, Locator

    claim = Claim(statement="Procedure: 1) Read the example; 2) Answer the question.", kind="extracted",
        paper_ids=("paper",), evidence_refs=("evidence:test",), structured_facts={"_concept_facet":"data_flow"})
    source = Evidence(evidence_id="test", paper_id="paper", source_ref="source:test", source_hash="hash",
        extraction_ref="extraction:test", locator=Locator(section_id="methodology"),
        exact_excerpt="Read the example and answer the question.")
    assert numeric_checks(claim, [source])["numbers_match"]
    with_unsupported_number = claim.model_copy(update={"statement":"Procedure: 1) Read 50 examples; 2) Answer."})
    assert not numeric_checks(with_unsupported_number, [source])["numbers_match"]


def test_components_and_flow_labels_alone_cannot_satisfy_the_content_contract(setup):
    store,_=setup
    class EmptyStructure(ConceptModel):
        def generate(self,request,*,limit):
            result=super().generate(request,limit=limit)
            if request["schema"]["title"]=="AnalysisOutput":
                for claim in result.output["claims"]:claim["concept_parts"]=[];claim["concept_steps"]=[]
            return result
    result=engine(store,EmptyStructure()).run({"user_query":"kiến trúc tổng quát","selected_papers":[concept_paper()]},"empty_structure")
    assert result["status"]=="degraded"
    assert "Concept explanation incomplete: components, data_flow" in result["final_report"]
