"""Opt-in Gemini concept explanation check using a real, already cached source.

No fresh search/acquisition. Source DB is opened read-only, results go to --out.
Missing conceptual facets fail this check even if a partial report is published.
"""
import argparse
import json
import sqlite3
import time
from pathlib import Path
from unittest.mock import patch

from agents.hybrid import HybridEngine
from domain.evidence import Claim
from services.concept_explanation import groups,missing
from services.gemini_gateway import GeminiGateway
from services.reading import PaperReader
from state import PaperItem
from storage.blobs import FileBlobStore
from storage.sqlite import SQLiteStore


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-db",type=Path,default=Path("data/hybrid/research.sqlite"))
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--paper-id")
    parser.add_argument("--query",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--max-tokens",type=int,default=60000)
    args=parser.parse_args()
    if not 30000<=args.max_tokens<=100000:parser.error("Token cap must be 30000..100000")
    with sqlite3.connect(args.source_db.resolve().as_uri()+"?mode=ro",uri=True) as db:
        row=db.execute("SELECT payload FROM bindings WHERE key=?",("api-run:"+args.run_id,)).fetchone()
    if not row:parser.error("Source run not found")
    papers=json.loads(row[0])["state"]["selected_papers"]
    raw=next((p for p in papers if not args.paper_id or p["paper_id"]==args.paper_id),None)
    if not raw:parser.error("Source paper not found")
    paper=PaperItem.model_validate(raw)
    if not any(paper.sections.values()):parser.error("Cached source has no sections")
    args.out.mkdir(parents=True,exist_ok=True)
    reports=args.out/"reports";reports.mkdir(exist_ok=True)
    store=SQLiteStore(args.out/"research.sqlite",FileBlobStore(args.out/"blobs"))
    class CachedReader(PaperReader):
        def acquire(self,value):return self.ingest(value)
    run_id="concept_"+str(time.time_ns());start=time.perf_counter();error=None
    from config import config
    model=GeminiGateway()
    with patch.object(config,"REPORTS_DIR",reports):
        try:
            state=HybridEngine(store,model,reader=CachedReader(store),max_tokens=args.max_tokens).run(
                {"user_query":args.query,"selected_papers":[paper]},run_id)
        except Exception as exc:
            state={"status":"error"};error=type(exc).__name__
    manifest=store.binding("published:"+state.get("report_id",""))
    accepted=[]
    if manifest:
        artifact=store.get_artifact(manifest["artifact_ref"])
        accepted=[Claim.model_validate(store.get_object(ref)) for ref in artifact.payload["claims"]]
    packet=store.binding("analysis:"+run_id+":"+state.get("selected_papers",[raw])[0]["paper_id"])
    source=store.get_object(packet["source_ref"]) if packet else {}
    result={"source_scope":"real cached extraction; no new retrieval/acquisition", "source_paper_id":paper.paper_id,
        "source_title":paper.title,"source_hash":source.get("content_hash"),"query":args.query,"model":model.model,
        "status":state["status"],"seconds":time.perf_counter()-start,"error_type":error,
        "budget":{k:v.model_dump() for k,v in store.budget(run_id).items()},"currency_cost":None,
        "concept_missing":missing(accepted),"concept_facets":{k:[c.statement for c in v] for k,v in groups(accepted).items()},
        "report_id":state.get("report_id"),"new_retrieval_calls":0}
    result["task_errors"]=[store.result(t["id"]).error_code for t in store.tasks(run_id)
        if store.result(t["id"]) and store.result(t["id"]).error_code]
    from bench.hybrid_manifest import provenance
    result["provenance"]=provenance()
    (args.out/"manifest.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in {"concept_facets","provenance"}},ensure_ascii=True,indent=2))
    if result["concept_missing"] or state["status"]=="error":raise SystemExit(2)


if __name__=="__main__":main()
