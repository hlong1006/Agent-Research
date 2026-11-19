"""Deterministic research fixtures; never used as a fallback for live providers."""
from domain.tasks import Resources
from domain.tools import ToolResult,ToolError,ErrorCode
from runtime.executors import ModelResponse
from services.reading import PaperReader
from state import PaperItem,PaperTable

CONCEPT_PARTS=[{"name":"Planner","role":"Delegates research tasks to worker agents."},
    {"name":"Worker agents","role":"Read sources and produce findings."},
    {"name":"Reviewer","role":"Checks the findings before synthesis."}]
CONCEPT_STEPS=[{"input":"User question","operation":"Planner delegates source-reading tasks to workers","output":"Research tasks"},
    {"input":"Research tasks","operation":"Workers read sources, reviewer checks findings, synthesis composes the report","output":"Verified report"}]

def paper(number=1,*,incomplete=False):
    return PaperItem(paper_id=f"p{number}",title=f"Paper {number}",summary="Agent memory study",authors=["Source Author"],
        sections={"abstract":"Agent memory study","methodology":"Method A uses retrieval.","setup":"Dataset X test split. Accuracy unit percent.",
                  "experiments":"Method A achieves 90 percent Accuracy on Dataset X test split, compared with Baseline B at 80 percent.","limitations":"Limited to Dataset X."} if not incomplete else {"abstract":"Agent memory study"},
        tables=[] if incomplete else [PaperTable(label="Table 1",caption="Dataset X test split Accuracy (percent)",
            rows=[["Method","Accuracy"],["Method A","90"],["Baseline B","80"]])])


class FixtureReader(PaperReader):
    def acquire(self,value):return self.ingest(value)


class FixtureModel:
    model="offline-fixture-v1"
    def __init__(self,*,wrong=False,request_repair=False):
        self.calls=[];self.wrong=wrong;self.request_repair=request_repair
    def generate(self,request,*,limit):
        schema=request.get("schema",{}).get("title")
        data=request.get("data",{})
        self.calls.append(schema)
        if schema=="ResearchPlan":output={"subquestions":["memory methods"],"queries":["agent memory"]}
        elif schema=="PlanPatch":output={"queries":[],"reason":"No further strategy"}
        elif schema=="CandidateScores":output={"scores":[{"paper_id":p["paper_id"],"score":.9,"subquestions":[0],"reason":"Relevant"} for p in data["candidates"]]}
        elif schema=="AnalysisOutput":
            packet=data["packet"]
            table=next((e for e in packet["evidence"] if "table_id" in e),None)
            output={"problem":"Memory","method":"Retrieval","result":"90","limitation":"Limited scope","claims":[]}
            if table:output["claims"]=[{"statement":"Method A achieves 90 percent Accuracy on Dataset X test split.","evidence_refs":[table["ref"]],
                "facts":{"method":"Method A","benchmark":"Dataset Z" if self.wrong else "Dataset X","baseline":"Baseline C" if self.wrong else "Baseline B","metric":"Accuracy","unit":"percent","split":"test split"}}]
        elif schema=="ReviewOutput":
            output={"verdicts":[{"claim_ref":c["ref"],"verdict":"supported","reason":"Matches source"} for c in data["claims"]],
                    "requested_sections":["setup"] if self.request_repair else []}
        elif schema=="SynthesisOutput":output={"blocks":[{"statement":"The supplied evidence describes retrieval-based memory evaluated on Dataset X.","claim_refs":[c["ref"] for c in data["claims"]]}],"gaps":[]}
        elif schema=="PMRLCoreGeneration":output={"problem":"Agent memory","method":"Method A uses retrieval.","result":"Method A achieves 90 percent Accuracy on Dataset X test split.","limitation":"Limited to Dataset X."}
        elif schema=="OverviewSingle":output={"tldr":"Method A achieves 90 percent Accuracy on Dataset X test split.","problem":"Agent memory","intuition":"Retrieval","keyResults":["Method A achieves 90 percent Accuracy on Dataset X test split."],"takeaway":"Limited to Dataset X."}
        elif schema=="TextOutput":output={"text":"### Paper 1\n\n- **Vấn đề**: Agent memory.\n- **Phương pháp**: Method A uses retrieval.\n- **Kết quả chính**: Method A achieves 90 percent Accuracy on Dataset X test split.\n- **Hạn chế**: Limited to Dataset X."}
        else:raise AssertionError(f"Unexpected schema {schema}")
        return ModelResponse(output,Resources(tokens=30,llm_calls=1))


class SearchFixture:
    name="fixture"
    def __init__(self,*,fail=False):self.calls=[];self.fail=fail
    def search(self,query,*,limit,from_year=None):
        self.calls.append(query)
        if self.fail:return ToolResult(tool=self.name,status="error",error=ToolError(code=ErrorCode.RATE_LIMIT,message="unavailable"))
        return ToolResult(tool=self.name,status="ok",data=[{"paper_id":f"p{i}","title":f"Paper {i}","abstract":"Agent memory","arxiv_id":f"2401.0000{i}"} for i in (1,2)])


class TopicReader(FixtureReader):
    def acquire(self,value):return self.ingest(paper(int(value.paper_id[-1])))
