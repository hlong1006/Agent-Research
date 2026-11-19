import pytest

from domain.tools import ErrorCode,ToolError,ToolResult
from services.discovery import Candidate,OpenAlexSearch,Discovery,identity
from tests.test_hybrid_research import FixtureModel,engine,paper
from domain.tasks import RunSpec,Resources


def test_openalex_normalizes_abstract_doi_and_non_arxiv_scope():
    class Client:
        has_key=True
        def _get(self,path,params):
            assert params["search"]=="memory" and "abstract_inverted_index" in params["select"]
            return {"results":[{"id":"https://openalex.org/W1","title":"Study","doi":"https://doi.org/10.TEST/ONE",
                "authorships":[{"author":{"display_name":"Author"}}],"publication_date":"2024-01-01",
                "abstract_inverted_index":{"memory":[1],"Agent":[0]},"primary_location":{"landing_page_url":"https://doi.org/10.test/one"}}]}
    result=OpenAlexSearch(Client()).search("memory",limit=5)
    candidate=Candidate.model_validate(result.data[0])
    assert candidate.abstract=="Agent memory" and candidate.doi=="10.test/one"
    assert candidate.arxiv_id is None and candidate.paper().arxiv_abs_url is None
    assert candidate.paper().source_url=="https://doi.org/10.test/one"


def test_identity_keeps_precise_ids_and_does_not_fuzzily_merge_titles():
    a=Candidate(paper_id="a",title="Memory in agents",authors=("One",),doi="https://doi.org/10.X/Y")
    b=Candidate(paper_id="b",title="Memory for agents",authors=("Two",),doi="10.x/y")
    assert identity(a)==identity(b)
    assert identity(Candidate(paper_id="c",title="Memory in agents",authors=("Other",)))!=identity(Candidate(paper_id="d",title="Memory in agents",authors=("One",)))


def test_accumulation_dedup_query_history_and_scoring_reuse(setup):
    # setup fixture is imported below from the research suite.
    store,_=setup;model=FixtureModel();service=engine(store,model)
    service.run_id="discovery";service.query="memory"
    store.create_run(RunSpec(run_id="discovery",budget=Resources(tokens=300000,llm_calls=30,tool_calls=20)))
    class Search:
        name="fixture"
        def __init__(self):self.calls=[]
        def search(self,query,*,limit):
            self.calls.append(query)
            return ToolResult(tool=self.name,status="ok",data=[{"paper_id":query,"title":"Memory study","abstract":"Memory", "doi":"10.same/paper","authors":["Source"]}])
    tool=Search()
    first,state=Discovery(service,[tool]).run("memory",["memory"],["first"],rounds=1,select=1)
    second,state=Discovery(service,[tool]).run("memory",["memory"],["first","second"],rounds=1,select=1)
    assert len(first)==len(second)==1 and tool.calls==["first","second"]
    assert model.calls.count("CandidateScores")==1
    assert "second" in second[0].related_ids


from tests.test_hybrid_research import setup
