"""Opt-in exact-title retrieval -> real reader -> Gemini -> reviewed concept report.

The named source is resolved through the production arXiv adapter. Runtime then
reads the source; no fabricated metadata, claims, evidence or model fallback.
"""
import argparse
import json
import re
import time
from pathlib import Path
from unittest.mock import patch

from agents.hybrid import HybridEngine
from domain.evidence import Claim
from services.concept_explanation import groups,missing
from services.discovery import ArxivSearch,Candidate
from services.gemini_gateway import GeminiGateway
from storage.blobs import FileBlobStore
from storage.sqlite import SQLiteStore


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--title',required=True)
    parser.add_argument('--arxiv-id',help='Known source identity; verified against authoritative title metadata')
    parser.add_argument('--query',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--max-tokens',type=int,default=60000)
    args=parser.parse_args()
    if not 30000<=args.max_tokens<=100000:parser.error('Token cap must be 30000..100000')
    args.out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    source=ArxivSearch().resolve(args.title,args.arxiv_id) if args.arxiv_id else ArxivSearch().search('intitle:'+args.title,limit=10)
    normalize=lambda s:re.sub(r'\W+','',s.casefold())
    matches=[Candidate.model_validate(p) for p in (source.data or []) if normalize(p['title'])==normalize(args.title)]
    if source.status=='error' or len(matches)!=1:
        result={'status':'source_resolution_failed','source_query_calls':1,'matches':len(matches),'source_error':source.error.code.value if source.error else None,'model_calls':0}
        (args.out/'manifest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result));raise SystemExit(2)
    paper=matches[0].paper();store=SQLiteStore(args.out/'research.sqlite',FileBlobStore(args.out/'blobs'))
    reports=args.out/'reports';reports.mkdir(exist_ok=True)
    from config import config
    from bench.hybrid_manifest import provenance
    model=GeminiGateway();run_id='foundation_'+str(time.time_ns());error=None
    with patch.object(config,'REPORTS_DIR',reports):
        try:state=HybridEngine(store,model,max_tokens=args.max_tokens).run({'user_query':args.query,'selected_papers':[paper]},run_id)
        except Exception as exc:state={'status':'error'};error=type(exc).__name__
    manifest=store.binding('published:'+state.get('report_id',''));accepted=[]
    if manifest:
        accepted=[Claim.model_validate(store.get_object(r)) for r in store.get_artifact(manifest['artifact_ref']).payload['claims']]
    result={'status':state['status'],'error_type':error,'source_title':paper.title,'arxiv_id':paper.arxiv_id,
        'source_scope':'live arXiv id/title resolver and real reader, single-source Gemini extraction/review' if args.arxiv_id else 'live exact-title adapter and real reader, single-source Gemini extraction/review',
        'seconds':time.perf_counter()-start,'source_resolution_calls':1,'source_query_calls':0 if args.arxiv_id else 1,'model':model.model,
        'budget':{k:v.model_dump() for k,v in store.budget(run_id).items()},'currency_cost':None,
        'concept_missing':missing(accepted),'concept_facets':{k:[c.statement for c in v] for k,v in groups(accepted).items()},
        'report_id':state.get('report_id'),'task_errors':[store.result(t['id']).error_code for t in store.tasks(run_id) if store.result(t['id']) and store.result(t['id']).error_code],
        'provenance':provenance()}
    acquired=list(store.bindings('acquired:'+run_id+':').values())
    if acquired:
        original=acquired[0];source=store.get_object(original['source_ref']);parsed=store.get_object(original['extraction_ref'])
        result.update(source_ref=original['source_ref'],source_hash=source['content_hash'],extraction_ref=original['extraction_ref'],representation_hash=parsed['representation_hash'])
    (args.out/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in {'concept_facets','provenance'}},ensure_ascii=True,indent=2))
    if result['concept_missing'] or result['status']=='error':raise SystemExit(2)


if __name__=='__main__':main()
