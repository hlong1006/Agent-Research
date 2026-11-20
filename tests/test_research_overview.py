import pytest

import api
from agents.hybrid import HybridEngine
from bench.research_fixtures import FixtureModel,FixtureReader,TopicReader,SearchFixture,paper
from services.discovery import Candidate,Discovery,select_diverse
from domain.tasks import Resources,RunSpec
from domain.tools import ToolResult
from tests.test_hybrid_research import setup,engine


class OverviewModel(FixtureModel):
    def generate(self,request,*,limit):
        result=super().generate(request,limit=limit)
        if request["schema"]["title"]=="AnalysisOutput":
            packet=request["data"]["packet"]
            evidence={e.get("section"):e["ref"] for e in packet["evidence"] if e.get("section")}
            result.output["problem"]="UNREVIEWED PMRL MUST NOT APPEAR"
            result.output["claims"] += [
                {"aspect":"problem","statement":"The paper studies agent memory.","evidence_refs":[evidence["abstract"]]},
                {"aspect":"method","statement":"Method A uses retrieval.","evidence_refs":[evidence["methodology"]]},
                {"aspect":"application","statement":"The method is evaluated on Dataset X.","evidence_refs":[evidence["setup"]]},
                {"aspect":"limitation","statement":"Evaluation is limited to Dataset X.","evidence_refs":[evidence["limitations"]]},
            ]
        return result


def test_topic_overview_uses_synthesis_and_per_paper_sections_through_api_projection(setup):
    store,_=setup
    result=engine(store,OverviewModel()).run({"selected_papers":[paper(1),paper(2)]},"overview")
    summary=api._public_answer_summary(result["answer_summary"])
    assert summary["paper"]=={}
    assert "supplied evidence describes retrieval-based memory" in summary["lead"]
    assert not summary["lead"].startswith("Method A achieves")
    benchmarks=next(b["rows"] for b in summary["blocks"] if b["type"]=="benchmarks")
    assert len(benchmarks)==2
    assert all((r["benchmark"],r["metric"],r["method_value"])==("Dataset X","Accuracy","90") for r in benchmarks)
    assert all(not r["baseline"] for r in benchmarks)  # a name alone does not establish a baseline value
    cards=next(b["items"] for b in summary["blocks"] if b["type"]=="paperCards")
    assert len(cards)==2 and all(c["expanded"] for c in cards)
    for card in cards:
        assert {b.get("heading") for b in card["blocks"]}>={"Bài toán","Phương pháp và đóng góp","Ứng dụng","Kết quả","Hạn chế"}
        assert any(b.get("items") for b in card["blocks"])  # nested lists survive safe DTO depth
    assert "UNREVIEWED PMRL" not in str(summary)+result["final_report"]
    assert "#### Phương pháp và đóng góp" in result["final_report"]
    assert result["selected_papers"][0]["notes"]["method"]=="Method A uses retrieval.\nThe method is evaluated on Dataset X."


def test_rejected_overview_claims_never_leak_into_card_or_report(setup):
    store,_=setup
    class Rejects(OverviewModel):
        def generate(self,request,*,limit):
            result=super().generate(request,limit=limit)
            if request["schema"]["title"]=="ReviewOutput":
                by_ref={c["ref"]:c for c in request["data"]["claims"]}
                for v in result.output["verdicts"]:
                    if by_ref[v["claim_ref"]]["structured_facts"].get("_aspect")=="method":v["verdict"]="contradicted"
            return result
    result=engine(store,Rejects()).run({"selected_papers":[paper()]},"reject_overview")
    assert not any(b.get("heading")=="Phương pháp và đóng góp" for b in result["answer_summary"]["blocks"])
    assert "Method A uses retrieval." not in result["final_report"]


def test_wrong_benchmark_never_appears_in_chat_table(setup):
    store,_=setup
    result=engine(store,FixtureModel(wrong=True)).run({"selected_papers":[paper()]},"wrong_benchmark")
    assert not any(b["type"]=="benchmarks" for b in result["answer_summary"]["blocks"])


def test_discovery_scores_all_batches_before_stopping(setup):
    store,_=setup;model=FixtureModel();service=engine(store,model)
    service.run_id="many_candidates";service.query="memory"
    store.create_run(RunSpec(run_id=service.run_id,budget=Resources(tokens=300000,llm_calls=20,tool_calls=20)))
    class Search:
        name="fixture"
        def search(self,query,*,limit):
            return ToolResult(tool=self.name,status="ok",data=[{"paper_id":str(i),"title":f"Memory study {i}"} for i in range(29)])
    _,state=Discovery(service,[Search()]).run("memory",["memory"],["memory"],rounds=1)
    assert len(state["scores"])==29 and model.calls.count("CandidateScores")==2
    assert "Scoring degraded" not in state["warnings"]


def test_diversity_avoids_duplicate_application_when_relevant_alternative_exists():
    a=Candidate(paper_id="vision1",title="Vision transformer image classification",abstract="Image patches vision attention image classification")
    b=a.model_copy(update={"paper_id":"vision2"})
    c=Candidate(paper_id="nlp",title="Language understanding",abstract="Text translation and natural language processing")
    noise=Candidate(paper_id="noise",title="Unrelated topic")
    scores={"vision1":{"score":.95,"subquestions":[0]},"vision2":{"score":.94,"subquestions":[0]},
        "nlp":{"score":.8,"subquestions":[1]},"noise":{"score":.1,"subquestions":[2,3,4]}}
    assert [p.paper_id for p in select_diverse([a,b,c,noise],scores,2)]==["vision1","nlp"]


def test_survey_mentioning_nlp_does_not_replace_a_paper_primarily_about_nlp():
    candidates=[Candidate(paper_id="vit",title="Vision Transformer and derivatives"),
        Candidate(paper_id="cv",title="A review of computer vision tasks"),
        Candidate(paper_id="nlp",title="Transformer language models"),
        Candidate(paper_id="compression",title="Transformer compression")]
    scores={"vit":{"score":.95,"subquestions":[0,1,2],"primary_subquestion":2},
        "cv":{"score":.9,"subquestions":[0,1,2],"primary_subquestion":2},
        "nlp":{"score":.75,"subquestions":[1],"primary_subquestion":1},
        "compression":{"score":.85,"subquestions":[0,3],"primary_subquestion":3}}
    selected=select_diverse(candidates,scores,3)
    assert {p.paper_id for p in selected}=={"vit","nlp","compression"}


def test_explicit_vietnamese_paper_request_is_new_search_not_old_report_followup(setup):
    store,_=setup
    original=engine(store).run({"selected_papers":[paper()]},"prior_overview")
    model=FixtureModel()
    service=HybridEngine(store,model,reader=TopicReader(store),search_tools=[SearchFixture()],max_papers=2,max_tokens=300000)
    result=service.run({"user_query":"cho tôi các bài báo về transformer và ứng dụng",
        "followup_context":{"reportId":original["report_id"]}},"new_topic")
    assert result["intent"]=="search" and "ResearchPlan" in model.calls


@pytest.mark.parametrize("query",[
    "cho tôi tổng quát lý thuyết về transformer và các paper ứng dụng transformer",
    "tìm paper về multi-agent",
])
def test_report_history_cannot_turn_a_new_objective_into_a_followup(setup,query):
    store,_=setup
    original=engine(store,OverviewModel()).run({"user_query":"transformer","selected_papers":[paper(1),paper(2)]},"previous_topic")
    model=FixtureModel();search=SearchFixture()
    service=HybridEngine(store,model,reader=TopicReader(store),search_tools=[search],max_papers=2,max_tokens=300000)
    result=service.run({"user_query":query,"followup_context":{"reportId":original["report_id"]}},"changed_scope")
    assert result["intent"]=="search" and search.calls and "ResearchPlan" in model.calls
    assert not store.binding("context-decision:changed_scope")["reuse"]
    assert any(b["type"]=="paperComparison" for b in result["answer_summary"]["blocks"])
    assert "### So sánh phạm vi và phương pháp" in result["final_report"]
    if "lý thuyết" in query:
        assert any(b.get("heading")=="Các thành phần và vai trò" for b in result["answer_summary"]["blocks"])
        assert "### Các thành phần và vai trò" in result["final_report"]


def test_true_followup_preserves_rich_sections_and_qualitative_comparison(setup):
    store,_=setup;model=OverviewModel()
    original=engine(store,model).run({"selected_papers":[paper(1),paper(2)]},"rich_context")
    before=len(model.calls)
    result=engine(store,model).run({"user_query":"So sánh các bài trên", "followup_context":{"reportId":original["report_id"]}},"rich_followup")
    assert result["intent"]=="followup" and model.calls[before:]==["SynthesisOutput","ReviewOutput"]
    public=api._public_answer_summary(result["answer_summary"])
    comparison=next(b for b in public["blocks"] if b["type"]=="paperComparison")
    assert len(comparison["rows"])==2 and comparison["rows"][0]["method"]=="Method A uses retrieval."
    assert "không được dùng để xếp hạng" in comparison["note"]
