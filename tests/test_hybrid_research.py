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
    state=service.run({"user_query":"Coordinated research systems"},"topic")
    assert state["status"]=="success"
    assert "ResearchPlan" in model.calls and "SynthesisOutput" in model.calls
    assert {store.get_task(t["id"]).role for t in store.tasks("topic")}>={"manager","discovery","analyst","reviewer","synthesis"}
    assert model.calls.count("ReviewOutput")==3
    assert len(search.calls)==1


def test_network_failure_does_not_trigger_query_refinement(setup):
    store,_=setup;model=FixtureModel();search=SearchFixture(fail=True)
    service=HybridEngine(store,model,reader=TopicReader(store),search_tools=[search],max_tokens=300000)
    with pytest.raises(StoreError,match="No suitable"):
        service.run({"user_query":"Agent memory"},"network")
    assert model.calls==["ResearchPlan"] and len(search.calls)==1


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
    state=engine(store,model).run({"user_query":"Explain the reported method", "followup_context":{"reportId":first["report_id"]}},"followup")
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
