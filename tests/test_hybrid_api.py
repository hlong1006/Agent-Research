import asyncio

import pytest
from httpx import ASGITransport,AsyncClient

import api
from agents.hybrid import HybridGraph
from services.durable_registry import DurableRunRegistry
from services.hybrid_api import allowed_claims
from storage.blobs import FileBlobStore
from storage.sqlite import SQLiteStore
from tests.test_hybrid_research import FixtureModel,FixtureReader,SearchFixture,engine,paper


@pytest.fixture
def service(tmp_path,monkeypatch):
    from config import config
    monkeypatch.setattr(config,"REPORTS_DIR",tmp_path/"reports");config.REPORTS_DIR.mkdir()
    store=SQLiteStore(tmp_path/"research.sqlite",FileBlobStore(tmp_path/"blobs"))
    registry=DurableRunRegistry(store,persist_dir=tmp_path/"threads")
    from agents.hybrid import HybridEngine
    def factory():
        reader=FixtureReader(store)
        reader.acquire=lambda value:reader.ingest(paper().model_copy(update={"paper_id":value.paper_id}))
        return HybridGraph(HybridEngine(store,FixtureModel(),reader=reader,search_tools=[SearchFixture(fail=True)],max_tokens=300000))
    return api.create_app(graph_factory=factory,registry_instance=registry),registry,store


async def wait_run(client,run_id):
    for _ in range(200):
        data=(await client.get("/api/runs/"+run_id)).json()
        if data["status"]!="running":return data
        await asyncio.sleep(.02)
    raise AssertionError("Run did not finish")


@pytest.mark.asyncio
async def test_harness_question_returns_a_chat_answer_without_a_research_report(service):
    app, _, store = service
    async with AsyncClient(transport=ASGITransport(app=app),base_url="http://test") as client:
        thread = (await client.post("/api/threads")).json()["threadId"]
        question = "giải thích cho tôi harness là gì và nó gồm những thành phần nào ? các ứng dụng nó như thế nào cho LLM để tạo lên các Agent tốt ?"
        response = await client.post(f"/api/threads/{thread}/messages",data={"query":question})
        run_id = response.json()["runId"]
        snapshot = await wait_run(client,run_id)
        assert snapshot["status"] == "success"
        assert "Harness điều phối" in snapshot["answer"]
        for heading in ("Khái niệm", "Thành phần và vai trò", "Cách hoạt động", "Ví dụ thực tế", "Ứng dụng"):
            assert f"### {heading}\n" in snapshot["answer"]
        assert "`get_order`" in snapshot["answer"]
        assert not snapshot["result"]["reportReady"]
        assert not snapshot["result"]["papers"]
        assert snapshot["result"]["answerSummary"] is None
        assert store.run_status(run_id) == "completed"
        assert [store.get_task(t["id"]).task_kind for t in store.tasks(run_id)] == ["chat_answer"]
        assert any(event["type"] == "assistant.completed" and event["node"] == "answer_chat"
                   for event in snapshot["traceEvents"])
        history = (await client.get(f"/api/threads/{thread}")).json()
        assert any(message["role"] == "assistant" and "Harness điều phối" in message["content"]
                   for message in history["messages"])


@pytest.mark.asyncio
async def test_mixed_react_request_keeps_the_explanation_when_search_fails(service):
    app, _, store = service
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        question = "giải thích cho tôi ReAct là gì? ứng dụng của nó trong Agent như thế nào ? cho tôi các paper liên quan đến ReAct"
        response = await client.post("/api/runs", data={"query": question})
        snapshot = await wait_run(client, response.json()["runId"])

    assert snapshot["status"] == "degraded"
    assert "ReAct đan xen suy luận và hành động" in snapshot["answer"]
    assert "### Ứng dụng" in snapshot["answer"]
    assert "### Paper liên quan" in snapshot["answer"]
    assert "Có lỗi khi truy cập nguồn tìm kiếm" in snapshot["answer"]
    assert not snapshot["result"]["reportReady"]
    assert not snapshot["result"]["papers"]
    assert store.run_status(snapshot["runId"]) == "partial"


@pytest.mark.asyncio
async def test_hybrid_api_contract_claims_evidence_and_reconnect(service):
    app,registry,store=service
    async with AsyncClient(transport=ASGITransport(app=app),base_url="http://test") as client:
        thread=(await client.post("/api/threads")).json()["threadId"]
        response=await client.post(f"/api/threads/{thread}/messages",data={"query":"1706.03762"})
        assert response.status_code==202
        run_id=response.json()["runId"]
        snapshot=await wait_run(client,run_id)
        assert snapshot["status"]=="success" and snapshot["schemaVersion"]==2
        assert snapshot["result"]["reportReady"] and snapshot["execution"]["tasks"]
        claims=(await client.get(f"/api/runs/{run_id}/claims")).json()
        assert claims and claims[0]["verdict"]=="supported"
        evidence=(await client.get(f"/api/runs/{run_id}/evidence/"+claims[0]["evidenceRefs"][0])).json()
        assert evidence["table"]["headers"] and "local_pdf_path" not in str(evidence)
        replay=await client.get(f"/api/runs/{run_id}/events?after_seq=1")
        assert replay.text.count("event: snapshot")==1
        assert "event: step.completed" not in replay.text
        history=(await client.get(f"/api/threads/{thread}")).json()
        assert len(history["messages"])==2


@pytest.mark.asyncio
async def test_registry_reopens_same_trace_and_sequence(service):
    app,registry,store=service
    async with AsyncClient(transport=ASGITransport(app=app),base_url="http://test") as client:
        result=await client.post("/api/runs",data={"query":"1706.03762"})
        snapshot=await wait_run(client,result.json()["runId"])
    reopened=DurableRunRegistry(SQLiteStore(store.path,store.blobs),persist_dir=registry.persist_dir)
    reopened.load_threads()
    restored=reopened.snapshot(snapshot["runId"]).model_dump(mode="json",by_alias=True)
    assert restored["seq"]==snapshot["seq"] and restored["traceEvents"]==snapshot["traceEvents"]
    assert restored["result"]["reportReady"]


@pytest.mark.asyncio
async def test_evidence_cannot_be_read_through_another_run(service):
    app,registry,store=service
    async with AsyncClient(transport=ASGITransport(app=app),base_url="http://test") as client:
        first=(await client.post("/api/runs",data={"query":"1706.03762"})).json()
        await wait_run(client,first["runId"])
        second=(await client.post("/api/runs",data={"query":"2205.09991"})).json()
        await wait_run(client,second["runId"])
        claims=(await client.get(f"/api/runs/{first['runId']}/claims")).json()
        response=await client.get(f"/api/runs/{second['runId']}/claims/"+claims[0]["claimRef"])
        assert response.status_code==404


@pytest.mark.asyncio
async def test_remote_access_rejected_for_local_release(service):
    app,_,_=service
    async with AsyncClient(transport=ASGITransport(app=app,client=("192.0.2.15",5000)),base_url="http://test") as client:
        assert (await client.get("/api/threads")).status_code==403


@pytest.mark.asyncio
async def test_unpublished_hybrid_report_not_listed_or_downloaded(service):
    from config import config
    app,_,_=service
    path=config.REPORTS_DIR/"hybrid_unpublished.md";path.write_text("# Unsafe draft",encoding="utf-8")
    async with AsyncClient(transport=ASGITransport(app=app),base_url="http://test") as client:
        assert (await client.get("/api/reports/hybrid_unpublished.md/download")).status_code==404
        assert (await client.get("/api/reports/hybrid_unpublished.md")).status_code==404
        assert not any(r["reportId"]==path.name for r in (await client.get("/api/reports")).json())


@pytest.mark.asyncio
async def test_cancel_late_provider_and_resume_new_run(service):
    import threading
    from agents.hybrid import HybridEngine
    app,registry,store=service
    started=threading.Event();release=threading.Event()
    class Waits(FixtureModel):
        def generate(self,request,*,limit):
            started.set()
            assert release.wait(8)
            return super().generate(request,limit=limit)
    def factory():
        reader=FixtureReader(store)
        reader.acquire=lambda value:reader.ingest(paper().model_copy(update={"paper_id":value.paper_id}))
        return HybridGraph(HybridEngine(store,Waits(),reader=reader,max_tokens=300000))
    app.state.graph_factory=factory
    async with AsyncClient(transport=ASGITransport(app=app),base_url="http://test") as client:
        original=(await client.post("/api/runs",data={"query":"1706.03762"})).json()
        for _ in range(150):
            if started.is_set():break
            await asyncio.sleep(.02)
        assert started.is_set()
        cancelled=await client.post(f"/api/runs/{original['runId']}/cancel")
        assert cancelled.json()["status"]=="error"
        release.set()
        for _ in range(150):
            with store.transaction() as db:
                active=db.execute("SELECT COUNT(*) FROM attempts WHERE status='running'").fetchone()[0]
            if not active:break
            await asyncio.sleep(.02)
        assert store.binding("published:hybrid_"+original["runId"]+".md") is None
        resumed=await client.post(f"/api/runs/{original['runId']}/resume")
        assert resumed.status_code==202 and resumed.json()["runId"]!=original["runId"]
        new=await wait_run(client,resumed.json()["runId"])
        assert new["status"]=="success" and store.binding("continuation:"+new["runId"])["parent_run_id"]==original["runId"]


def test_thread_history_recovers_from_sqlite_without_json_files(service):
    app,registry,store=service
    thread=registry.create_thread("Durable")
    record=registry.create(api.RunInput(query="Question"),"gemini","fixture",api._initial_state("Question",[]),thread_id=thread.thread_id)
    registry.add_user_message(thread.thread_id,query="Question",run_id=record.run_id)
    reopened=DurableRunRegistry(SQLiteStore(store.path,store.blobs),persist_dir=registry.persist_dir/"missing-json-directory")
    reopened.load_threads()
    snapshot=reopened.thread_snapshot(thread.thread_id)
    assert snapshot.messages[0].content=="Question" and record.run_id in snapshot.run_ids


@pytest.mark.asyncio
async def test_evidence_masks_paths_in_table_and_locator(service):
    from domain.evidence import Claim,Evidence,Locator,TableContext
    from domain.tasks import RunSpec,Resources
    app,registry,store=service
    record=registry.create(api.RunInput(query="safe"),"gemini","fixture",api._initial_state("safe",[]))
    store.create_run(RunSpec(run_id=record.run_id,budget=Resources()))
    from state import PaperTable
    supplied=paper()
    supplied.sections["C:/private/notes.txt"]="See C:/private/notes.txt"
    supplied.tables=[PaperTable(label="private",rows=[["Notes"],["C:/private/secret.txt"]])]
    _,source,parsed=FixtureReader(store).ingest(supplied)
    evidence=Evidence(paper_id=source.paper_id,source_ref=source.ref,source_hash=source.content_hash,extraction_ref=parsed.ref,
        locator=Locator(section_id="C:/private/notes.txt",table_id="private"),exact_excerpt="See C:/private/notes.txt",
        table=TableContext.model_validate(parsed.tables["private"]))
    store.put_evidence(evidence)
    claim=Claim(statement="A finding",kind="extracted",paper_ids=(source.paper_id,),evidence_refs=(evidence.ref,))
    store.put_claim(claim)
    store.bind("analysis:"+record.run_id+":paper",{"claims":[claim.ref],"reviews":[]})
    async with AsyncClient(transport=ASGITransport(app=app),base_url="http://test") as client:
        result=await client.get(f"/api/runs/{record.run_id}/evidence/"+evidence.ref)
    assert result.status_code==200 and "C:/private" not in result.text
    assert "path omitted" in result.text


@pytest.mark.asyncio
async def test_legacy_rollback_retains_published_report(service,monkeypatch):
    from config import config
    app,registry,store=service
    state=engine(store).run({"selected_papers":[paper()]},"rollback")
    monkeypatch.setattr(config,"RESEARCH_ENGINE","legacy")
    monkeypatch.setattr(config,"HYBRID_DIR",store.path.parent)
    # Default hybrid store filename is part of the rollback lookup contract.
    assert store.path.name=="research.sqlite"
    legacy=api.create_app(graph_factory=lambda:None,registry_instance=api.RunRegistry())
    async with AsyncClient(transport=ASGITransport(app=legacy),base_url="http://test") as client:
        result=await client.get("/api/reports/"+state["report_id"]+"/download")
    assert result.status_code==200 and "Method A achieves" in result.text


@pytest.mark.asyncio
async def test_startup_recovers_real_process_crash_without_repeating_extraction(tmp_path,monkeypatch):
    import os
    import subprocess
    import sys
    from pathlib import Path
    from config import config
    script=r'''
import os,sys
from pathlib import Path
from config import config
from agents.hybrid import HybridEngine
from bench.research_fixtures import FixtureModel,FixtureReader,paper
from services.durable_registry import DurableRunRegistry
from storage.sqlite import SQLiteStore
from storage.blobs import FileBlobStore
import api
root=Path(sys.argv[1]);config.REPORTS_DIR=root/"reports";config.REPORTS_DIR.mkdir()
store=SQLiteStore(root/"research.sqlite",FileBlobStore(root/"blobs"))
registry=DurableRunRegistry(store,persist_dir=root/"threads")
initial={"user_query":"Study","selected_papers":[paper().model_dump(mode="json")]}
record=registry.create(api.RunInput(query="Study"),"gemini","fixture",initial)
store.bind("crash-case",{"run_id":record.run_id})
class Crashes(FixtureModel):
    def generate(self,request,*,limit):
        if request["schema"]["title"]=="ReviewOutput":os._exit(86)
        return super().generate(request,limit=limit)
HybridEngine(store,Crashes(),reader=FixtureReader(store),max_tokens=300000).run(initial,record.run_id)
'''
    result=subprocess.run([sys.executable,"-c",script,str(tmp_path)],cwd=Path(__file__).resolve().parents[1],
        env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"},capture_output=True,timeout=25)
    assert result.returncode==86
    store=SQLiteStore(tmp_path/"research.sqlite",FileBlobStore(tmp_path/"blobs"))
    run_id=store.binding("crash-case")["run_id"]
    monkeypatch.setattr(config,"REPORTS_DIR",tmp_path/"reports")
    registry=DurableRunRegistry(store,persist_dir=tmp_path/"threads")
    model=FixtureModel()
    app=api.create_app(graph_factory=lambda:HybridGraph(engine(store,model)),registry_instance=registry)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app),base_url="http://test") as client:
            restored=await wait_run(client,run_id)
    assert restored["status"]=="success" and restored["result"]["reportReady"]
    assert model.calls==["ReviewOutput"]
    assert store.budget(run_id)["reserved"].tokens==30000  # crashed remote request remains unknown
    assert len(store.bindings("published:"))==1
