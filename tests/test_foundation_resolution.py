import pytest

from domain.tasks import Resources,RunSpec
from domain.tools import ToolResult
from runtime.executors import ExecutionError
from services.discovery import ArxivSearch,Candidate,Discovery,select_diverse
from tools.arxiv_search import _clean_arxiv_query
from tests.test_hybrid_research import setup,engine,paper,FixtureModel


@pytest.mark.parametrize("query",[
    'intitle:Attention Is All You Need', 'title:Attention Is All You Need',
    'ti:Attention Is All You Need', 'ti:"Attention Is All You Need"',
])
def test_named_title_is_sent_as_arxiv_phrase_query(query):
    assert _clean_arxiv_query(query)=='ti:"Attention Is All You Need"'


def test_native_boolean_fields_are_preserved():
    query='ti:"attention" AND cat:cs.CL'
    assert _clean_arxiv_query(query)==query


def test_exact_title_metadata_is_anchored_and_alias_queries_share_one_search(setup,monkeypatch):
    store,_=setup;calls=[]
    value=paper().model_copy(update={"title":"Attention Is All You Need","arxiv_id":"1706.03762v7"})
    def search(**kwargs):calls.append(kwargs["query"]);return [value]
    import importlib
    monkeypatch.setattr(importlib.import_module("tools.arxiv_search"),"arxiv_search",search)
    service=engine(store);service.run_id="title_aliases";service.needs_concept=True
    store.create_run(RunSpec(run_id=service.run_id,budget=Resources(tokens=300000,llm_calls=20,tool_calls=20)))
    selected,state=Discovery(service,[ArxivSearch()]).run("Transformer",["architecture"],
        ['intitle:Attention Is All You Need','ti:"Attention Is All You Need"'],rounds=1,select=1)
    assert calls==['ti:"Attention Is All You Need"']
    assert selected[0].arxiv_id=="1706.03762v7" and selected[0].provenance["foundation_title_match"]
    assert not state["foundation_missing"]


def test_original_title_match_is_preferred_over_higher_scored_related_tutorial():
    original=Candidate(paper_id="original",title="An original architecture",provenance={"foundation_title_match":"arxiv exact-title identity match"})
    tutorial=Candidate(paper_id="tutorial",title="Architecture tutorial")
    scores={"original":{"score":.95,"foundation_relevance":.9,"subquestions":[0]},
        "tutorial":{"score":1.,"foundation_relevance":1.,"subquestions":[0]}}
    assert select_diverse([tutorial,original],scores,1,require_foundation=True)[0].paper_id=="original"


@pytest.mark.parametrize("failure_stage",["AnalysisOutput","ReviewOutput"])
def test_provider_failure_is_not_presented_as_missing_scientific_evidence(setup,failure_stage):
    store,_=setup
    class Fails(FixtureModel):
        def generate(self,request,*,limit):
            if request["schema"]["title"]==failure_stage:raise ExecutionError("PROVIDER_SCHEMA_REJECTED")
            return super().generate(request,limit=limit)
    result=engine(store,Fails()).run({"user_query":"kiến trúc transformer","selected_papers":[paper()]},"provider_failure")
    summary=result["answer_summary"]
    assert result["status"]=="degraded"
    assert "từ chối yêu cầu" in summary["lead"] and "chưa thể kết luận nguồn thiếu bằng chứng" in summary["lead"]
    assert summary["blocks"][0]["heading"]=="Phân tích nguồn chưa hoàn tất"
    assert "### Phân tích nguồn chưa hoàn tất" in result["final_report"]
    assert "### Khái niệm và mục đích" not in result["final_report"]


def test_abs_metadata_fallback_validates_identity_title_and_explicit_version():
    from services.foundation_sources import parse_citation_page
    html='''<meta name="citation_title" content="Attention Is All You Need">
    <meta name="citation_author" content="Source Author"><meta name="citation_date" content="2017/06/12">
    <meta name="citation_arxiv_id" content="1706.03762v7"><blockquote class="abstract mathjax">Abstract: A source abstract.</blockquote>'''
    result=parse_citation_page(html,"1706.03762v7","Attention Is All You Need")
    assert result["title"]=="Attention Is All You Need" and result["summary"]=="A source abstract."
    assert result["published"]=="2017-06-12" and result["metadata_source"]=="arxiv_abs_citation"
    with pytest.raises(ValueError):parse_citation_page(html,"1234.12345","Attention Is All You Need")
    with pytest.raises(ValueError):parse_citation_page(html,"1706.03762v6","Attention Is All You Need")
    with pytest.raises(ValueError):parse_citation_page(html,"1706.03762v7","A different title")


def test_foundation_identity_hint_cannot_be_an_arbitrary_url():
    from services.foundation_sources import fetch_foundation_metadata
    with pytest.raises(ValueError):fetch_foundation_metadata("https://private.invalid/secret","Title")


def test_canonical_architecture_counts_only_for_identity_verified_source(setup):
    from tests.test_concept_explanation import ConceptModel,concept_paper
    store,_=setup
    source=concept_paper()
    untrusted=engine(store,ConceptModel(scope="canonical")).run({"user_query":"kiến trúc tổng quát","selected_papers":[source]},"untrusted_canonical")
    assert "Concept explanation incomplete" in untrusted["final_report"]
    source=source.model_copy(update={"metadata_provenance":{"foundation_title_match":"authoritative id/title identity match"}})
    accepted=engine(store,ConceptModel(scope="canonical")).run({"user_query":"kiến trúc tổng quát","selected_papers":[source]},"trusted_canonical")
    assert accepted["status"]=="success"
    assert "kiến trúc gốc theo nguồn nền tảng" in accepted["final_report"]
    assert "### Các thành phần và vai trò" in accepted["final_report"] and "### Luồng hoạt động" in accepted["final_report"]


def test_canonical_scope_proposal_still_requires_independent_review(setup):
    from tests.test_concept_explanation import ConceptModel,concept_paper
    store,_=setup
    class ReferenceModel(ConceptModel):
        def generate(self,request,*,limit):
            result=super().generate(request,limit=limit)
            if request["schema"]["title"]=="AnalysisOutput":
                for claim in result.output["claims"]:
                    if claim["concept_facet"]=="definition":claim["concept_scope"]="general"
            return result
    source=concept_paper().model_copy(update={"metadata_provenance":{"foundation_title_match":"verified identity"}})
    accepted=engine(store,ReferenceModel(scope="specific_variant")).run({"user_query":"kiến trúc tổng quát","selected_papers":[source]},"canonical_proposal")
    assert accepted["status"]=="success"
    rejected=engine(store,ReferenceModel(scope="specific_variant",rubric=False)).run({"user_query":"kiến trúc tổng quát khác","selected_papers":[source]},"canonical_rejected")
    assert rejected["status"]=="degraded"
    assert rejected["answer_summary"]["blocks"][1]["type"]=="caveats"


@pytest.mark.parametrize("query,expected_id", [
    ("tìm paper về kiến trúc coordinated research systems", "2401.00001"),
    ("paper about chain of thought", "2201.11903v6"),
])
def test_topic_plan_resolves_foundation_even_when_query_search_is_down(setup,query,expected_id):
    from agents.hybrid import HybridEngine
    from tests.test_concept_explanation import ConceptModel,concept_paper
    from bench.research_fixtures import FixtureReader
    from domain.tools import ToolError,ErrorCode
    store,_=setup
    class PlanModel(ConceptModel):
        def reservation_tokens(self, request):
            return 10000

        def generate(self,request,*,limit):
            result=super().generate(request,limit=limit)
            if request["schema"]["title"]=="ResearchPlan":
                result.output.update(queries=["topic"],subquestions=["architecture"],foundations=[{"title":concept_paper().title,"arxiv_id":"2401.00001"}])
            if request["schema"]["title"]=="AnalysisOutput":
                for claim in result.output["claims"]:
                    if claim["concept_facet"]=="definition":claim["concept_scope"]="general"
            return result
    class Source:
        name="fixture";resolved=[]
        def resolve(self,title,arxiv_id):
            self.resolved.append((title,arxiv_id))
            return ToolResult(tool=self.name,status="ok",data=[Candidate(paper_id="source",title=title,arxiv_id=arxiv_id,
                provenance={"foundation_title_match":"verified id/title"}).model_dump(mode="json")])
        def search(self,*args,**kwargs):return ToolResult(tool=self.name,status="error",error=ToolError(code=ErrorCode.TIMEOUT,message="query API unavailable"))
    class Reader(FixtureReader):
        def acquire(self,value):return self.ingest(concept_paper().model_copy(update={"paper_id":value.paper_id,"metadata_provenance":value.metadata_provenance}))
    source=Source()
    state=HybridEngine(store,PlanModel(scope="specific_variant"),reader=Reader(store),search_tools=[source],max_tokens=24000).run(
        {"user_query":query},"foundation_fallback")
    assert len(source.resolved)==1 and source.resolved[0][1]==expected_id
    if expected_id=="2201.11903v6":
        assert source.resolved[0][0]=="Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"
    assert "### Luồng hoạt động" in state["final_report"]
    assert not any("Concept explanation incomplete" in g for b in state["answer_summary"]["blocks"] for g in b.get("items",[]) if isinstance(g,str))
    assert state["answer_summary"]["blocks"][1]["heading"]=="Các thành phần và vai trò"
    assert state["answer_summary"]["blocks"][1]["items"][0]["finding"]
