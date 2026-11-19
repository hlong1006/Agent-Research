"""Opt-in bounded Gemini integration against a supplied synthetic source fixture.

This checks real authentication, JSON schema, token accounting and final gate.
It does not measure real-world retrieval quality. No secret enters the manifest.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from agents.hybrid import HybridEngine
from bench.research_fixtures import FixtureReader,paper
from domain.base import digest
from services.gemini_gateway import GeminiGateway
from storage.blobs import FileBlobStore
from storage.sqlite import SQLiteStore


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--key-stdin",action="store_true")
    parser.add_argument("--strategy",choices=["hybrid","fixed"],default="hybrid")
    parser.add_argument("--max-tokens",type=int,default=40000)
    args=parser.parse_args()
    if not 30000<=args.max_tokens<=120000:parser.error("Live smoke token cap must be between 30000 and 120000")
    credential=sys.stdin.readline().strip() if args.key_stdin else None
    model=GeminiGateway(api_key=credential)
    args.out.mkdir(parents=True,exist_ok=True)
    store=SQLiteStore(args.out/"research.sqlite",FileBlobStore(args.out/"blobs"))
    initial={"user_query":"Explain only the supplied study results. Do not add outside information.","selected_papers":[paper()]}
    run_id="live_"+str(time.time_ns())
    service=HybridEngine(store,model,reader=FixtureReader(store),max_tokens=args.max_tokens,strategy=args.strategy)
    start=time.perf_counter();error=None
    try:state=service.run(initial,run_id)
    except Exception as exc:
        state={"status":"error"};error=type(exc).__name__  # never dump credential-bearing provider details
    budget=store.budget(run_id)
    published=store.binding("published:"+state.get("report_id",""))
    verified=len(store.get_artifact(published["artifact_ref"]).payload.get("claims",[])) if published else 0
    manifest={"run_id":run_id,"provider":"gemini","model":model.model,"strategy":args.strategy,
        "source_scope":"synthetic supplied fixture; not retrieval evaluation","status":state["status"],
        "seconds":time.perf_counter()-start,"budget":{k:v.model_dump() for k,v in budget.items()},
        "report_id":state.get("report_id"),"error_type":error,"currency_cost":None,"verified_claims":verified,
        "task_errors":[store.result(row["id"]).error_code for row in store.tasks(run_id) if store.result(row["id"]) and store.result(row["id"]).error_code]}
    from bench.hybrid_manifest import provenance
    manifest["provenance"]=provenance()
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,ensure_ascii=True,indent=2))
    if state["status"]=="error" or not verified:raise SystemExit(1)


if __name__=="__main__":main()
