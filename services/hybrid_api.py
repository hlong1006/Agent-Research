"""Extra hybrid endpoints; private state and source paths never cross these DTOs."""
import threading

from fastapi import HTTPException

from domain.evidence import Claim,Evidence,Review
from services.durable_registry import execution_view
from services.api_contracts import ClaimDTO,EvidenceDTO,ExecutionDTO
from storage.sqlite import StoreError


def allowed_claims(store,run_id):
    refs=set()
    for value in store.bindings("analysis:"+run_id+":").values():
        refs.update(value.get("claims",[]))
    manifest=store.binding("published:hybrid_"+run_id+".md")
    if manifest:refs.update(store.get_artifact(manifest["artifact_ref"]).payload.get("claims",[]))
    return refs


def install_routes(app,registry):
    import api
    store=registry.store
    def require(run_id):
        record=registry.get(run_id)
        if record is None:raise HTTPException(404,"Run not found")
        return record

    def public(value):
        if isinstance(value,str):return api._context_text(value,limit=100000)
        if isinstance(value,dict):return {k:public(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [public(v) for v in value]
        return value

    @app.get("/api/runs/{run_id}/tasks",response_model=ExecutionDTO)
    async def tasks(run_id:str):
        require(run_id);return execution_view(store,run_id)

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel(run_id:str):
        record=require(run_id)
        with registry.lock:
            if record.status!="running":return registry.snapshot(run_id)
            store.bind("cancel:"+run_id,{"cancel_requested":True})
            try:
                if store.run_status(run_id) in {"completed","partial"}:
                    raise HTTPException(409,"Report is already published")
                store.cancel_run(run_id)
            except StoreError:pass
            registry.append_event(run_id,"run.failed",node="workflow",status="error",summary="Run cancelled",details={"message":"CANCELLED"})
            registry.set_terminal(run_id,"error",error="CANCELLED")
            return registry.snapshot(run_id)

    @app.post("/api/runs/{run_id}/resume",status_code=202)
    async def resume(run_id:str):
        record=require(run_id)
        if record.status=="running":raise HTTPException(409,"Run is still active")
        if record.status=="success":raise HTTPException(409,"Completed runs do not need continuation; send a follow-up instead")
        initial=store.binding("api-input:"+run_id)
        if not initial:raise HTTPException(404,"No resumable input")
        try:
            next_run=registry.create(record.input,record.provider,record.model,initial,thread_id=record.thread_id)
        except api.ActiveRunError:raise HTTPException(409,"Another run is active") from None
        store.bind("continuation:"+next_run.run_id,{"parent_run_id":run_id})
        if record.thread_id:
            registry.add_user_message(record.thread_id,query=record.input.query or "Continue paper analysis",run_id=next_run.run_id)
        threading.Thread(target=api._execute_run,args=(next_run.run_id,app.state.graph_factory,initial,registry),daemon=True).start()
        return registry.snapshot(next_run.run_id)

    @app.get("/api/runs/{run_id}/claims",response_model=list[ClaimDTO])
    async def claims(run_id:str):
        require(run_id)
        result=[]
        review_refs=[r for data in store.bindings("analysis:"+run_id+":").values() for r in data.get("reviews",[])]
        manifest=store.binding("published:hybrid_"+run_id+".md")
        if manifest:review_refs.extend(store.get_artifact(manifest["artifact_ref"]).input_refs)
        verdicts={}
        for review_ref in review_refs:
            review=Review.model_validate(store.get_object(review_ref))
            verdicts[review.claim_ref]=review.semantic_verdict
        for ref in sorted(allowed_claims(store,run_id)):
            claim=Claim.model_validate(store.get_object(ref))
            result.append({"claimRef":ref,"statement":public(claim.statement),"verdict":verdicts.get(ref,"unverified"),"evidenceRefs":list(claim.evidence_refs)})
        return result

    @app.get("/api/runs/{run_id}/claims/{claim_id:path}",response_model=ClaimDTO)
    async def claim_detail(run_id:str,claim_id:str):
        require(run_id)
        if claim_id not in allowed_claims(store,run_id):raise HTTPException(404,"Claim not in this run")
        return next(c for c in await claims(run_id) if c["claimRef"]==claim_id)

    @app.get("/api/runs/{run_id}/evidence/{evidence_id:path}",response_model=EvidenceDTO)
    async def evidence_detail(run_id:str,evidence_id:str):
        require(run_id)
        allowed={r for ref in allowed_claims(store,run_id) for r in Claim.model_validate(store.get_object(ref)).evidence_refs}
        if evidence_id not in allowed:raise HTTPException(404,"Evidence not in this run")
        evidence=Evidence.model_validate(store.get_object(evidence_id))
        return {"evidenceRef":evidence.ref,"paperId":evidence.paper_id,"sourceRef":evidence.source_ref,
                "sourceKind":(store.binding("reader:"+evidence.source_ref) or {}).get("origin","unknown"),
                "sourceHash":evidence.source_hash,"locator":public(evidence.locator.model_dump()),
                "excerpt":public(evidence.exact_excerpt),"table":public(evidence.table.model_dump(mode="json")) if evidence.table else None}
