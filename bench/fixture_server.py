"""Local UI test server with synthetic sources. Never enable as a live fallback."""
from pathlib import Path
import tempfile

from config import config
from agents.hybrid import HybridEngine,HybridGraph
from bench.research_fixtures import FixtureModel,FixtureReader,SearchFixture,paper,CONCEPT_PARTS,CONCEPT_STEPS
from storage.blobs import FileBlobStore
from storage.sqlite import SQLiteStore
from services.conversation_routing import normalize

Path("tmp").mkdir(exist_ok=True)
root=Path(tempfile.mkdtemp(prefix="ui-fixture-",dir="tmp")).resolve()
config.RESEARCH_ENGINE="legacy"  # the explicitly injected registry below is hybrid
config.REPORTS_DIR=root/"reports";config.REPORTS_DIR.mkdir(parents=True,exist_ok=True)
from api import create_app
from services.durable_registry import DurableRunRegistry

store=SQLiteStore(root/"research.sqlite",FileBlobStore(root/"blobs"))
registry=DurableRunRegistry(store,persist_dir=root/"threads")


class UIModel(FixtureModel):
    def generate(self,request,*,limit):
        result=super().generate(request,limit=limit)
        if request["schema"]["title"]=="ResearchPlan":
            result.output["queries"]=[request["data"]["query"]]
        if request["schema"]["title"]=="CandidateScores":
            for index,score in enumerate(result.output["scores"]):score["foundation_relevance"]=.95 if index==0 else .1
        if request["schema"]["title"]=="AnalysisOutput" and request["data"].get("conceptual_explanation"):
            ref=next(e["ref"] for e in request["data"]["packet"]["evidence"] if e.get("section")=="methodology")
            result.output["claims"] += [{"statement":text,"aspect":"method","concept_facet":key,"concept_scope":"general",
                "concept_parts":CONCEPT_PARTS if key=="components" else [],"concept_steps":CONCEPT_STEPS if key=="data_flow" else [],"evidence_refs":[ref]}
                for key,text in CONCEPT.items()]
        if request["schema"]["title"]=="ReviewOutput":
            for verdict in result.output["verdicts"]:verdict["concept_scope_supported"]=True
        return result


class UISearch(SearchFixture):
    def search(self,query,*,limit,**kwargs):
        result=super().search(query,limit=limit,**kwargs)
        if "react" in normalize(query).split():
            return result.model_copy(update={"status":"not_found","data":[]})
        label="Multi-agent" if "multi agent" in normalize(query) else "Transformer"
        return result.model_copy(update={"data":[{**p,"title":f"{label} fixture paper {i+1}"} for i,p in enumerate(result.data)]})


CONCEPT={"definition":"The fixture architecture is a coordinated research system.",
    "components":"A planner assigns work to agents and a reviewer checks their findings.",
    "data_flow":"A question enters the planner, agents read sources, the reviewer checks findings, and synthesis returns a report."}


def factory():
    reader=FixtureReader(store)
    def acquire(value):
        source=paper().model_copy(update={"paper_id":value.paper_id,"title":value.title or "Paper 1",
            "arxiv_id":value.arxiv_id,"arxiv_abs_url":value.arxiv_abs_url})
        source.sections["methodology"]+=" "+" ".join(CONCEPT.values())
        return reader.ingest(source)
    reader.acquire=acquire
    return HybridGraph(HybridEngine(store,UIModel(),reader=reader,search_tools=[UISearch()],max_tokens=300000))


app=create_app(graph_factory=factory,registry_instance=registry)
