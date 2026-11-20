from bench.research_fixtures import paper,FixtureReader,FixtureModel,SearchFixture,TopicReader
from pathlib import Path

import pytest

from agents.hybrid import HybridEngine,HybridGraph
from domain.evidence import Claim,Evidence
from domain.tasks import Resources
from domain.tools import ErrorCode,ToolError,ToolResult
from runtime.executors import ModelResponse
from services.reading import PaperReader
from state import PaperItem,PaperTable
from storage.blobs import FileBlobStore
from storage.sqlite import SQLiteStore,StoreError








@pytest.fixture
def setup(tmp_path,monkeypatch):
    from config import config
    monkeypatch.setattr(config,"REPORTS_DIR",tmp_path/"reports")
    config.REPORTS_DIR.mkdir()
    store=SQLiteStore(tmp_path/"hybrid"/"research.sqlite",FileBlobStore(tmp_path/"hybrid"/"blobs"))
    return store,tmp_path


def engine(store,model=None,**kwargs):
    return HybridEngine(store,model or FixtureModel(),reader=FixtureReader(store),max_tokens=300000,**kwargs)


@pytest.mark.parametrize(
    "query, expected_schema, agent_harness",
    [
        ("Agent harness gồm những phần nào và ứng dụng ra sao?", "ConceptExplanation", True),
        ("Giải thích evaluation harness cho LLM, các thành phần và ứng dụng.", "ConceptExplanation", False),
        ("Tóm tắt ngắn gọn các thành phần và ứng dụng của agent harness.", "ChatAnswer", True),
    ],
)
def test_chat_concept_prompt_and_format(setup, query, expected_schema, agent_harness):
    class InspectingModel(FixtureModel):
        def generate(self, request, *, limit):
            assert ("execution layer around a language model" in request["instruction"]) is agent_harness
            return super().generate(request, limit=limit)

    store, _ = setup
    model = InspectingModel()
    result = engine(store, model).run({"user_query": query}, "chat")

    assert result["status"] == "success"
    assert model.calls == [expected_schema]


def test_direct_paper_end_to_end_no_manager_or_discovery(setup):
    store,tmp=setup;model=FixtureModel()
    state=engine(store,model).run({"user_query":"Explain the method","selected_papers":[paper()]},"direct")
    assert state["status"]=="success"
    assert "Method A achieves 90" in state["final_report"]
    assert (tmp/"reports"/state["report_id"]).is_file()
    assert model.calls==["AnalysisOutput","ReviewOutput"]
    assert store.run_status("direct")=="completed"
    assert store.binding("published:"+state["report_id"])
    assert {store.get_task(t["id"]).role for t in store.tasks("direct")}=={"runtime","analyst","reviewer"}
    tasks={store.get_task(t["id"]).task_kind:store.get_task(t["id"]) for t in store.tasks("direct")}
    assert tasks["analyze"].dependency_ids==(tasks["acquire"].task_id,)
    assert tasks["review"].dependency_ids==(tasks["analyze"].task_id,)
    assert tasks["final_gate"].dependency_ids==(tasks["review"].task_id,)


def test_wrong_benchmark_and_baseline_blocked_even_if_reviewer_agrees(setup):
    store,_=setup
    state=engine(store,FixtureModel(wrong=True)).run({"selected_papers":[paper()]},"wrong")
    assert state["status"]=="degraded"
    assert "- Method A achieves 90" not in state["final_report"]
    assert "No supported scientific findings" in state["final_report"]


def test_incomplete_source_publishes_partial_without_fabrication(setup):
    store,_=setup;state=engine(store).run({"selected_papers":[paper(incomplete=True)]},"partial")
    assert state["status"]=="degraded" and store.run_status("partial")=="partial"
    assert "abstract-only" in state["final_report"]
    assert "90" not in state["final_report"]


def test_known_gap_uses_deterministic_repair_before_agent_loop(setup):
    store,_=setup
    state=engine(store,FixtureModel(wrong=True,request_repair=True)).run({"selected_papers":[paper()]},"repair")
    kinds=[store.get_task(t["id"]).task_kind for t in store.tasks("repair")]
    assert "read_sections" in kinds and "repair" in kinds and "analyst_loop" not in kinds
    assert state["status"]=="degraded"


def test_reopen_published_run_does_not_call_provider_again(setup):
    store,_=setup;model=FixtureModel();initial={"selected_papers":[paper()]}
    first=engine(store,model).run(initial,"resume")
    fresh=SQLiteStore(store.path,store.blobs)
    assert engine(fresh,model).run(initial,"resume")==first
    assert len(model.calls)==2






def test_full_topic_uses_five_roles_and_cross_paper_review(setup):
    from tests.test_concept_explanation import ConceptModel,concept_paper
    class FoundationReader(FixtureReader):
        def acquire(self,value):return self.ingest(concept_paper().model_copy(update={"paper_id":value.paper_id}))
    store,_=setup;model=ConceptModel();search=SearchFixture()
    service=HybridEngine(store,model,reader=FoundationReader(store),search_tools=[search],max_papers=2,max_tokens=300000)
    state=service.run({"user_query":"Find papers about coordinated research systems"},"topic")
    assert state["status"]=="success"
    assert "ResearchPlan" in model.calls and "SynthesisOutput" in model.calls
    assert {store.get_task(t["id"]).role for t in store.tasks("topic")}>={"manager","discovery","analyst","reviewer","synthesis"}
    assert model.calls.count("ReviewOutput")==3
    assert len(search.calls)==1


def test_network_failure_does_not_trigger_query_refinement(setup):
    store,_=setup;model=FixtureModel();search=SearchFixture(fail=True)
    service=HybridEngine(store,model,reader=TopicReader(store),search_tools=[search],max_tokens=300000)
    with pytest.raises(StoreError,match="No suitable"):
        service.run({"user_query":"Papers about agent memory"},"network")
    assert model.calls==["ResearchPlan"] and len(search.calls)==1


def test_mixed_react_request_prefers_resolved_original_and_keeps_both_outputs(setup):
    store, _ = setup
    class ReActSource(SearchFixture):
        def resolve(self, title, arxiv_id):
            assert arxiv_id == "2210.03629"
            assert title == "ReAct: Synergizing Reasoning and Acting in Language Models"
            return ToolResult(tool=self.name, status="ok", data=[{
                "paper_id": "p3", "title": title, "arxiv_id": arxiv_id,
                "provenance": {"foundation_title_match": "verified test metadata"},
            }])

    class ReActReader(FixtureReader):
        def acquire(self, value):
            return self.ingest(paper().model_copy(update={
                "paper_id": value.paper_id,
                "title": value.title,
                "arxiv_id": value.arxiv_id,
                "metadata_provenance": value.metadata_provenance,
            }))

    model = FixtureModel()
    service = HybridEngine(store, model, reader=ReActReader(store), search_tools=[ReActSource()],
                           max_papers=2, max_tokens=300000)
    state = service.run({"user_query": "What is ReAct for agents and how does it work? Find related papers."}, "react_mixed")
    summary = state["answer_summary"]
    assert summary["papers"][0]["arxivId"] == "2210.03629"
    assert len(summary["papers"]) == 2
    assert summary["blocks"][0]["type"] == "generalExplanation"
    assert any("ReAct" in item for item in summary["blocks"][0]["items"])
    assert "ReAct đan xen" not in state["final_report"]
    assert model.calls.count("ConceptExplanation") == 1


def test_agent_harness_question_uses_scoped_plan_and_rejects_unrelated_papers(setup):
    store, _ = setup
    class HarnessSearch(SearchFixture):
        def search(self, query, *, limit, from_year=None):
            self.calls.append(query)
            return ToolResult(tool=self.name, status="ok", data=[
                {"paper_id":"p1", "title":"LLM Agent Harness", "abstract":"Agent harness that manages tool calls.", "arxiv_id":"2401.00001"},
                {"paper_id":"p2", "title":"IoT Digital Twins", "abstract":"Sensor calibration and distributed monitoring.", "arxiv_id":"2401.00002"},
            ])

    search = HarnessSearch()
    model = FixtureModel()
    service = HybridEngine(store, model, reader=TopicReader(store), search_tools=[search], max_tokens=300000)
    result = service.run({"user_query":"tìm paper về các thành phần và ứng dụng của harness cho LLM Agent"},"harness_scoped")
    assert "ResearchPlan" not in model.calls  # a provider schema error cannot interrupt this plan
    assert search.calls == ["agent harness", "LLM agent runtime", "harness language model"]
    assert [p["paper_id"] for p in result["selected_papers"]] == ["p1"]


def test_invalid_planner_output_falls_back_to_original_search(setup):
    store, _ = setup
    class InvalidPlanModel(FixtureModel):
        def generate(self, request, *, limit):
            if request["schema"]["title"] == "ResearchPlan":
                self.calls.append("ResearchPlan")
                return ModelResponse({"subquestions":[]}, Resources(tokens=30, llm_calls=1))
            return super().generate(request, limit=limit)

    search = SearchFixture()
    model = InvalidPlanModel()
    service = HybridEngine(store, model, reader=TopicReader(store), search_tools=[search], max_tokens=300000)
    result = service.run({"user_query":"paper about agent memory architecture"},"plan_fallback")
    assert model.calls.count("ResearchPlan") == 2
    assert search.calls[0] == "paper about agent memory architecture"
    assert "Kế hoạch từ mô hình không hợp lệ" in result["final_report"]


def test_failed_review_shows_processing_status_and_unverified_claims(setup):
    from runtime.executors import ExecutionError
    from services.research_presentation import paper_analysis_status

    store, _ = setup
    class ReviewBudgetBlocked(FixtureModel):
        def generate(self, request, *, limit):
            if request["schema"]["title"] == "ReviewOutput":
                raise ExecutionError("BUDGET_EXHAUSTED")
            return super().generate(request, limit=limit)

    result = engine(store, ReviewBudgetBlocked()).run({"selected_papers":[paper()]},"review_blocked")
    blocks = result["answer_summary"]["blocks"]
    assert any("thiếu ngân sách" in block.get("text","") for block in blocks)
    assert "insufficient_evidence" not in result["final_report"]
    assert "sai định dạng" in paper_analysis_status({"gaps":["Analysis failed: INVALID_OUTPUT_SCHEMA"]})


def test_reader_retrieval_and_packet_bounded_source_versions(setup):
    store,_=setup;reader=FixtureReader(store)
    _,source,parsed=reader.ingest(paper())
    assert reader.outline(parsed)["sections"] and reader.get_table(parsed,"Table 1")["headers"]
    assert "experiments" in reader.search(parsed,"Accuracy")
    packet=reader.packet(source,parsed,max_chars=200)
    assert sum(len(e.get("text","")) for e in packet["evidence"])<=200
    for item in packet["evidence"]:
        assert Evidence.model_validate(store.get_object(item["ref"])).source_ref==source.ref


def test_graph_facade_preserves_legacy_stream_shape(setup):
    store,_=setup;graph=HybridGraph(engine(store))
    updates=list(graph.stream({"selected_papers":[paper()]},{"configurable":{"thread_id":"graph"}},stream_mode="updates"))
    assert "final_report" in updates[-1]
    assert graph.get_state({}).values["report_id"]=="hybrid_graph.md"


def test_followup_reuses_verified_artifacts_without_new_search_or_analysis(setup):
    store,_=setup;model=FixtureModel()
    first=engine(store,model).run({"selected_papers":[paper()]},"original")
    before=len(model.calls)
    state=engine(store,model).run({"user_query":"Compare these papers", "followup_context":{"reportId":first["report_id"]}},"followup")
    assert state["intent"]=="followup" and state["followup_answer"]
    assert model.calls[before:]==["SynthesisOutput","ReviewOutput"]
    assert not any(store.get_task(t["id"]).role in {"manager","discovery","analyst"} for t in store.tasks("followup"))


def test_cross_paper_unmatched_setup_ranking_removed(setup):
    store,_=setup
    class Ranks(FixtureModel):
        def generate(self,request,*,limit):
            result=super().generate(request,limit=limit)
            if request.get("schema",{}).get("title")=="SynthesisOutput":
                result.output["blocks"][0]["statement"]="Method A is better than other methods."
            return result
    class DifferentReader(FixtureReader):
        def acquire(self,value):return self.ingest(value)
    a=paper(1);b=paper(2)
    # Neither accepted claim includes a verified split, so cross-paper ranking is unsafe.
    service=HybridEngine(store,Ranks(),reader=DifferentReader(store),max_tokens=300000)
    # Strip split from generated structured facts to make compatibility unknown.
    original=service.model.generate
    def generate(request,*,limit):
        response=original(request,limit=limit)
        if request.get("schema",{}).get("title")=="AnalysisOutput":
            for claim in response.output["claims"]:claim["facts"].pop("split",None)
        return response
    service.model.generate=generate
    state=service.run({"selected_papers":[a,b]},"ranking")
    assert "- Method A is better" not in state["final_report"]
    assert "Cross-paper ranking excluded" in state["final_report"]


def test_verified_analysis_reused_on_continuation_and_source_change_invalidates(setup):
    store,_=setup;model=FixtureModel()
    first=engine(store,model).run({"user_query":"Study","selected_papers":[paper()]},"cache_first")
    before=len(model.calls)
    second=engine(store,model).run({"user_query":"Study","selected_papers":[paper()]},"cache_second")
    assert len(model.calls)==before and second["status"]=="success"
    assert any(store.get_task(t["id"]).task_kind=="reuse_analysis" for t in store.tasks("cache_second"))
    changed=paper();changed.sections["limitations"]="Updated limitation in a new source version."
    engine(store,model).run({"user_query":"Study","selected_papers":[changed]},"cache_changed")
    assert len(model.calls)>before


def test_numeric_substrings_do_not_accept_different_values():
    from agents.hybrid import numeric_checks
    evidence=Evidence(paper_id="p",source_ref="s",source_hash="h",extraction_ref="x",exact_excerpt="Accuracy is 190 percent.")
    claim=Claim(statement="Accuracy is 90 percent.",kind="extracted",paper_ids=("p",),evidence_refs=(evidence.ref,))
    assert not numeric_checks(claim,[evidence])["numbers_match"]


def test_duplicate_direct_inputs_do_not_repeat_analysis(setup):
    store,_=setup;model=FixtureModel()
    state=engine(store,model).run({"selected_papers":[paper(),paper()]},"duplicates")
    assert len(state["selected_papers"])==1 and len(model.calls)==2


def test_comparison_table_only_for_matching_verified_setup(setup):
    store,_=setup
    class Values(FixtureModel):
        def generate(self,request,*,limit):
            result=super().generate(request,limit=limit)
            if request.get("schema",{}).get("title")=="AnalysisOutput":
                for claim in result.output["claims"]:claim["facts"]["method_value"]="90"
            return result
    state=engine(store,Values()).run({"selected_papers":[paper(1),paper(2)]},"table")
    assert "| Paper | Method | Reported value | Verified claim |" in state["final_report"]
    assert "does not establish statistical superiority" in state["final_report"]
    from services.durable_registry import execution_view
    assert execution_view(store,"table")["managerInvocations"]==0
