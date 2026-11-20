from __future__ import annotations

import re
from typing import Protocol

from pydantic import Field

from agents.contracts import CandidateScores
from domain.base import Contract,canonical_json,digest
from domain.tasks import TaskFacts
from domain.tools import ErrorCode,ToolError,ToolResult
from state import PaperItem


class Candidate(Contract):
    paper_id: str
    title: str
    abstract: str = ""
    authors: tuple[str,...] = ()
    published: str = ""
    arxiv_id: str | None = None
    doi: str | None = None
    openalex_id: str | None = None
    url: str | None = None
    provenance: dict[str,str] = Field(default_factory=dict)
    related_ids: tuple[str,...] = ()

    def paper(self):
        return PaperItem(paper_id=self.paper_id,title=self.title,summary=self.abstract,
            authors=list(self.authors),published=self.published,arxiv_id=self.arxiv_id,
            doi=self.doi,openalex_id=self.openalex_id,source_url=self.url,metadata_provenance=self.provenance,
            arxiv_abs_url=f"https://arxiv.org/abs/{self.arxiv_id}" if self.arxiv_id else None,
            metadata_status="complete" if self.title and self.authors else "missing",
            source_quality={"coverageStatus":"incomplete","sourceFormat":"abstract"})


class SearchTool(Protocol):
    name: str
    def search(self,query: str,*,limit: int,from_year: int | None=None) -> ToolResult: ...


def normalize_doi(value):
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)","",str(value or "").strip().lower()) or None


def identity(candidate: Candidate):
    if candidate.doi: return "doi:"+normalize_doi(candidate.doi)
    if candidate.arxiv_id: return "arxiv:"+re.sub(r"v\d+$","",candidate.arxiv_id)
    if candidate.openalex_id: return "openalex:"+candidate.openalex_id.rsplit("/",1)[-1]
    return "title:"+re.sub(r"\W+","",candidate.title.casefold())+":"+(candidate.authors[0].casefold() if candidate.authors else candidate.paper_id)


def aliases(candidate):
    keys={identity(candidate)}
    if candidate.arxiv_id: keys.add("arxiv:"+re.sub(r"v\d+$","",candidate.arxiv_id))
    if candidate.doi: keys.add("doi:"+normalize_doi(candidate.doi))
    if candidate.openalex_id: keys.add("openalex:"+candidate.openalex_id.rsplit("/",1)[-1])
    return keys


def _from_paper(paper):
    return Candidate(paper_id=paper.paper_id,title=paper.title,abstract=paper.summary,
                     authors=tuple(paper.authors),published=paper.published,arxiv_id=paper.arxiv_id,
                     url=paper.arxiv_abs_url,provenance={"metadata":"arxiv"})


class ArxivSearch:
    name="arxiv"
    @staticmethod
    def normalize_query(query):
        from tools.arxiv_search import _clean_arxiv_query
        return _clean_arxiv_query(query)

    def search(self,query,*,limit,from_year=None):
        from tools.arxiv_search import arxiv_search,exact_title_query
        try:
            query=self.normalize_query(query)
            papers=arxiv_search(query=query,max_results=limit)
            data=[_from_paper(p).model_dump(mode="json") for p in papers if not from_year or p.published[:4].isdigit() and int(p.published[:4])>=from_year]
            title=exact_title_query(query)
            if title:
                normalize=lambda s:re.sub(r"\W+","",s.casefold())
                for candidate in data:
                    if normalize(candidate["title"])==normalize(title):
                        candidate["provenance"]["foundation_title_match"]="arxiv exact-title identity match"
            return ToolResult(tool=self.name,status="ok" if data else "not_found",data=data)
        except Exception:
            return ToolResult(tool=self.name,status="error",error=ToolError(code=ErrorCode.TIMEOUT,message="arXiv unavailable"))

    def resolve(self,title,arxiv_id):
        from services.foundation_sources import fetch_foundation_metadata
        try:
            metadata=fetch_foundation_metadata(arxiv_id,title)
            candidate=Candidate(paper_id="arxiv_"+re.sub(r"v\d+$","",metadata["arxiv_id"]),title=metadata["title"],
                abstract=metadata.get("summary",""),authors=tuple(metadata.get("authors",[])),published=metadata.get("published",""),
                arxiv_id=metadata["arxiv_id"],url=metadata["abs_url"],
                provenance={"metadata":metadata.get("metadata_source","arxiv_metadata_cache"),"foundation_title_match":"authoritative id/title identity match"})
            return ToolResult(tool=self.name,status="ok",data=[candidate.model_dump(mode="json")])
        except ValueError:
            return ToolResult(tool=self.name,status="error",error=ToolError(code=ErrorCode.EVIDENCE_MISMATCH,message="Foundation identity could not be verified"))
        except Exception:
            return ToolResult(tool=self.name,status="error",error=ToolError(code=ErrorCode.TIMEOUT,message="Foundation metadata unavailable"))


class LocalSearch:
    name="local_fts"
    def search(self,query,*,limit,from_year=None):
        from config import config
        from tools.local_index import search_local
        if not config.LOCAL_INDEX_ENABLED or not config.LOCAL_INDEX_PATH.is_file():
            return ToolResult(tool=self.name,status="error",error=ToolError(code=ErrorCode.UNSUPPORTED_SOURCE,message="Local index not configured"))
        try:
            papers=search_local(query,limit,index_path=config.LOCAL_INDEX_PATH,date_before=config.LOCAL_INDEX_CUTOFF)
            data=[_from_paper(p).model_dump(mode="json") for p in papers if not from_year or p.published[:4].isdigit() and int(p.published[:4])>=from_year]
            return ToolResult(tool=self.name,status="ok" if data else "not_found",data=data)
        except Exception:
            return ToolResult(tool=self.name,status="error",error=ToolError(code=ErrorCode.INVALID_INPUT,message="Local index query failed"))


class OpenAlexSearch:
    name="openalex"
    def __init__(self,client=None):
        from tools.openalex import OpenAlexClient
        self.client=client or OpenAlexClient()

    def search(self,query,*,limit,from_year=None):
        if not self.client.has_key:
            return ToolResult(tool=self.name,status="error",error=ToolError(code=ErrorCode.UNSUPPORTED_SOURCE,message="OpenAlex not configured"))
        params={"search":query,"per_page":str(min(limit,50)),"select":"id,title,authorships,publication_date,abstract_inverted_index,ids,doi,primary_location"}
        if from_year: params["filter"]=f"from_publication_date:{from_year}-01-01"
        raw=self.client._get("/works",params)
        if not isinstance(raw,dict) or not isinstance(raw.get("results"),list):
            return ToolResult(tool=self.name,status="error",error=ToolError(code=ErrorCode.UPSTREAM_5XX,message="OpenAlex unavailable"))
        data=[]
        from tools.openalex import arxiv_id_of_work
        for work in raw["results"]:
            words={position:word for word,positions in (work.get("abstract_inverted_index") or {}).items() for position in positions}
            doi=normalize_doi(work.get("doi")); arxiv=arxiv_id_of_work(work)
            identifier=("arxiv_"+re.sub(r"v\d+$","",arxiv)) if arxiv else "work_"+digest((doi or work.get("id","")).encode())[:24]
            data.append(Candidate(paper_id=identifier,title=work.get("title") or "",abstract=" ".join(words[p] for p in sorted(words)),
                authors=tuple(a["author"]["display_name"] for a in work.get("authorships",[]) if a.get("author",{}).get("display_name")),
                published=work.get("publication_date") or "",doi=doi,arxiv_id=arxiv,openalex_id=work.get("id"),
                url=(work.get("primary_location") or {}).get("landing_page_url"),provenance={"metadata":"openalex","abstract":"openalex"}).model_dump(mode="json"))
        return ToolResult(tool=self.name,status="ok" if data else "not_found",data=data)


def select_diverse(candidates,scores,count,questions=(),*,require_foundation=False,preferred_foundation_id=None):
    """Relevant set with marginal coverage and lexical redundancy penalties.

    Coverage is an estimate from metadata, not a verified scientific finding.
    Keep the relevance floor: diversity cannot rescue an irrelevant candidate.
    """
    remaining=[p for p in candidates if scores.get(p.paper_id,{}).get("score",0)>=.5]
    selected=[];covered=set();primary_covered=set()
    def tokens(p):return set(re.findall(r"[\w-]+",(p.title+" "+p.abstract).casefold()))
    words={p.paper_id:tokens(p) for p in remaining}
    def primary(p):
        score=scores.get(p.paper_id,{});indices=score.get("subquestions",[])
        if score.get("primary_subquestion") in indices:return score["primary_subquestion"]
        if len(indices)==1:return indices[0]
        # Old scoring artifacts have no primary field. Prefer explicit title
        # overlap over a survey's passing mention of several application areas.
        stop={"transformer","transformers","model","models","paper","papers","applications"}
        title=set(re.findall(r"[\w-]+",p.title.casefold()))-stop
        matches={i:len(title&(set(re.findall(r"[\w-]+",questions[i].casefold()))-stop)) for i in indices if i<len(questions)}
        return max(matches,key=matches.get) if matches and max(matches.values())>0 else None
    if require_foundation and count:
        preferred = next((p for p in candidates if p.arxiv_id
            and re.sub(r"v\d+$", "", p.arxiv_id) == preferred_foundation_id
            and p.provenance.get("foundation_title_match")), None)
        foundations=[p for p in remaining if scores[p.paper_id].get("foundation_relevance",0)>=.6 or p.provenance.get("foundation_title_match")]
        if preferred or foundations:
            best=preferred or max(foundations,key=lambda p:(bool(p.provenance.get("foundation_title_match")),scores[p.paper_id].get("foundation_relevance",0),scores[p.paper_id]["score"]))
            remaining=[p for p in remaining if p.paper_id != best.paper_id]
            selected.append(best)
            covered.update(scores.get(best.paper_id,{}).get("subquestions",[]))
            if primary(best) is not None:primary_covered.add(primary(best))
    while remaining and len(selected)<count:
        def value(p):
            score=scores[p.paper_id]
            novelty=len(set(score.get("subquestions",[]))-covered)
            focus=primary(p)
            primary_novelty=focus is not None and focus not in primary_covered
            overlap=max((len(words[p.paper_id]&words[s.paper_id])/max(1,len(words[p.paper_id]|words[s.paper_id])) for s in selected),default=0)
            return score["score"]+.12*novelty+.4*primary_novelty-.5*overlap
        best=max(remaining,key=value);remaining.remove(best);selected.append(best)
        covered.update(scores[best.paper_id].get("subquestions",[]))
        if primary(best) is not None:primary_covered.add(primary(best))
    return selected


class Discovery:
    def __init__(self,engine,tools):
        self.engine,self.tools=engine,list(tools)

    def run(self,query,questions,queries,*,rounds=3,limit=15,select=3,foundations=(),preferred_foundation_id=None):
        from services.research_scope import is_agent_harness, matches_agent_harness

        e=self.engine
        scoped_harness = is_agent_harness(query)
        def relevant(candidate):
            return not scoped_harness or matches_agent_harness(candidate.title, candidate.abstract)

        old=e.store.binding("discovery:"+e.run_id) or {}
        candidates={p["paper_id"]:Candidate.model_validate(p) for p in old.get("candidates",[])}
        candidates={key: paper for key, paper in candidates.items() if relevant(paper)}
        scores=dict(old.get("scores",{})); used=set(old.get("used",[])); warnings=list(old.get("warnings",[]))
        if old.get("objective")!=query:scores={}
        for hint in list(foundations)[:2]:
            if not hint.arxiv_id:continue
            for tool in self.tools:
                if not hasattr(tool,"resolve"):continue
                fingerprint=digest(canonical_json([tool.name,"resolve",hint.model_dump()]).encode())
                if fingerprint in used:continue
                used.add(fingerprint)
                result=e.tool_task("resolve-"+fingerprint,lambda t=tool,h=hint:t.resolve(h.title,h.arxiv_id),kind="resolve_foundation",role="discovery")
                if result.error:warnings.append(f"{tool.name} foundation: {result.error.code.value}");continue
                for raw in result.data or []:
                    candidate=Candidate.model_validate(raw)
                    if not relevant(candidate):continue
                    match=next((p for p in candidates.values() if aliases(p)&aliases(candidate)),None)
                    if match:
                        candidates[match.paper_id]=match.model_copy(update={"provenance":{**match.provenance,**candidate.provenance}})
                    else:candidates[candidate.paper_id]=candidate
        pending=list(queries); no_progress=0
        for round_no in range(rounds):
            before=len(candidates); successful=False
            for text in pending[:4]:
                for tool in self.tools:
                    normalized=tool.normalize_query(text) if hasattr(tool,"normalize_query") else text
                    fingerprint=digest(canonical_json([tool.name,normalized.casefold().strip(),limit]).encode())
                    if fingerprint in used: continue
                    e.check_running(); used.add(fingerprint)
                    result=e.tool_task(f"search-{fingerprint}",lambda t=tool,q=normalized:t.search(q,limit=limit),kind="search",role="discovery")
                    if result.status=="error":
                        warnings.append(f"{tool.name}: {result.error.code.value}");continue
                    successful=True
                    for raw in result.data or []:
                        candidate=Candidate.model_validate(raw)
                        if not candidate.title or not relevant(candidate): continue
                        match=next((p for p in candidates.values() if aliases(p)&aliases(candidate)),None)
                        if match:
                            updates={k:getattr(candidate,k) for k in ("abstract","doi","arxiv_id","openalex_id","url") if not getattr(match,k) and getattr(candidate,k)}
                            updates["provenance"]={**match.provenance,**{k:v for k,v in candidate.provenance.items() if k not in match.provenance}}
                            updates["related_ids"]=tuple(dict.fromkeys((*match.related_ids,candidate.paper_id,*(("arxiv:"+candidate.arxiv_id,) if candidate.arxiv_id else ()))))
                            candidates[match.paper_id]=match.model_copy(update=updates)
                        else: candidates[candidate.paper_id]=candidate
            new=[p for p in candidates.values() if p.paper_id not in scores]
            if len(new)>60:warnings.append("Candidate scoring limited to 60 new candidates per round; remaining candidates are unscored")
            # Objective/rubric in each scoring task's fingerprint invalidates reuse.
            for offset in range(0,min(len(new),60),15):
                group=new[offset:offset+15]
                batch=digest(canonical_json([query,[p.model_dump(mode="json") for p in group],questions,"coverage-diversity-v2"]).encode())[:16]
                output=e.model_task(f"score-{batch}","discovery",CandidateScores,
                    "Score every candidate exactly once for relevance to the user's complete query. "
                    "Map to zero-based subquestion indices only for directly covered topics; a passing mention does not cover an application area. "
                    "Set primary_subquestion to the one question the paper primarily addresses (one of subquestions), not every topic mentioned in a survey. "
                    "Rate foundation_relevance in [0,1]: does its abstract/title indicate a foundational/tutorial explanation of the requested concept's "
                    "definition, components and data flow? Application performance or claims of importance alone are not foundational explanation. "
                    "Reward foundational work and distinct application areas for broad overview requests. Copy only candidate paper_ids. "
                    "Scores and coverage are selection estimates, not scientific verification.",
                    {"query":query,"conceptual_explanation":getattr(e,"needs_concept",False),"subquestions":questions,"candidates":[p.model_dump(mode="json")|{"abstract":p.abstract[:1000]} for p in group]})
                if output:
                    known={p.paper_id for p in group}
                    for score in output.scores:
                        if score.paper_id in known and all(0<=i<len(questions) for i in score.subquestions):
                            scores[score.paper_id]=score.model_dump()
                for paper in group:
                    if paper.paper_id not in scores:
                        overlap=len(set(query.casefold().split())&set((paper.title+" "+paper.abstract).casefold().split()))
                        scores[paper.paper_id]={"paper_id":paper.paper_id,"score":min(.6,overlap/max(1,len(query.split()))),"subquestions":[],"reason":"heuristic fallback, unscored by LLM"}
                        warnings.append("Scoring degraded")
            need_foundation=getattr(e,"needs_concept",False)
            selected=select_diverse(candidates.values(),scores,select,questions,require_foundation=need_foundation,
                preferred_foundation_id=preferred_foundation_id)
            covered={i for p in selected for i in scores.get(p.paper_id,{}).get("subquestions",[])}
            state={"objective":query,"candidates":[p.model_dump(mode="json") for p in candidates.values()],"scores":scores,"used":sorted(used),"warnings":list(dict.fromkeys(warnings)),"coverage":len(covered)/max(1,len(questions)),"coverage_kind":"estimated_metadata","selection_policy":"coverage-diversity-v2"}
            state["foundation_missing"]=need_foundation and not any(scores.get(p.paper_id,{}).get("foundation_relevance",0)>=.6 or p.provenance.get("foundation_title_match") for p in selected)
            e.store.bind("discovery:"+e.run_id,state)
            if len(selected)>=select and len(covered)==len(questions) and not state["foundation_missing"]: break
            no_progress=no_progress+1 if len(candidates)==before else 0
            if no_progress>=2 or not successful: break  # network failure is not query irrelevance
            if round_no+1<rounds and not scoped_harness:
                from agents.contracts import PlanPatch
                patch=e.model_task(f"refine-{digest(canonical_json([pending,sorted(covered)]).encode())[:16]}","discovery",PlanPatch,
                    "Propose new search queries for uncovered questions. Avoid used queries. Do not change research scope.",
                    {"query":query,"questions":questions,"covered":sorted(covered),"previous":pending})
                pending=patch.queries if patch else []
                if not pending: break
            else:
                break
        return selected,state if 'state' in locals() else old
