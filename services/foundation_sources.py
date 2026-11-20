"""Resolve an LLM-proposed identity against authoritative arXiv metadata.

An id/title hint is not trusted metadata until the source confirms both.
The abstract landing page is independent of export.arxiv.org query availability.
"""
import re
from html.parser import HTMLParser

import requests


def known_foundation(query):
    from agents.contracts import FoundationSource
    from services.conversation_routing import normalize

    # Only bibliographic identity is curated. The resolver checks the source
    # and the reader and reviewer still produce the explanation.
    text = normalize(query)
    if re.search(r"\bchain of thought\b", text):
        return FoundationSource(
            title="Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
            arxiv_id="2201.11903v6",
        )
    if re.search(r"\breact\b", text) and re.search(
        r"\b(?:agents?|llms?|language models?|mo hinh ngon ngu|reasoning and acting)\b", text
    ):
        return FoundationSource(
            title="ReAct: Synergizing Reasoning and Acting in Language Models",
            arxiv_id="2210.03629",
        )
    return None


def normalized_title(value):return re.sub(r"\W+","",value.casefold())


class CitationPage(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True);self.meta={};self.abstract=[];self.in_abstract=False

    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag=="meta":
            name=attrs.get("name","").lower()
            self.meta.setdefault(name,[]).append(attrs.get("content",""))
        if tag=="blockquote" and "abstract" in attrs.get("class","").split():self.in_abstract=True

    def handle_endtag(self,tag):
        if tag=="blockquote":self.in_abstract=False

    def handle_data(self,text):
        if self.in_abstract:self.abstract.append(text)


def parse_citation_page(html,arxiv_id,expected_title):
    page=CitationPage();page.feed(html)
    first=lambda key:(page.meta.get(key) or [""])[0]
    title=first("citation_title")
    if not title or normalized_title(title)!=normalized_title(expected_title):raise ValueError("Foundation title does not match authoritative metadata")
    identifiers=[*page.meta.get("citation_arxiv_id",[]),*page.meta.get("citation_pdf_url",[]),*page.meta.get("dc.identifier",[])]
    base=re.sub(r"v\d+$","",arxiv_id)
    if not any(re.search(r"(?<!\d)"+re.escape(base)+r"(?:v\d+)?(?!\d)",v) for v in identifiers):
        raise ValueError("Foundation id does not match authoritative metadata")
    version=re.search(r"v\d+$",arxiv_id)
    advertised=[m.group(1) for v in identifiers for m in re.finditer(re.escape(base)+r"(v\d+)",v)]
    if version and advertised and any(v!=version.group() for v in advertised):raise ValueError("Foundation version mismatch")
    date=first("citation_date").replace("/","-")[:10]
    return {"arxiv_id":arxiv_id,"title":title,"authors":page.meta.get("citation_author",[]),"published":date,
        "summary":re.sub(r"^\s*Abstract\s*:\s*",""," ".join(page.abstract),flags=re.I).strip(),
        "abs_url":"https://arxiv.org/abs/"+arxiv_id,"html_url":"https://arxiv.org/html/"+arxiv_id,
        "pdf_url":"https://arxiv.org/pdf/"+arxiv_id+".pdf","subjects":[],"metadata_source":"arxiv_abs_citation"}


def fetch_foundation_metadata(arxiv_id,expected_title):
    if not re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?",arxiv_id):raise ValueError("Invalid arXiv identity hint")
    from config import config
    from tools.arxiv_search import get_cached_arxiv_metadata,_write_metadata_cache
    from tools.rate_limit import host_slot
    cached=get_cached_arxiv_metadata(arxiv_id)
    if cached and normalized_title(cached.get("title",""))==normalized_title(expected_title):return cached
    url="https://arxiv.org/abs/"+arxiv_id
    with host_slot("arxiv.org"):
        response=requests.get(url,headers={"User-Agent":config.ARXIV_USER_AGENT},timeout=15,stream=True,allow_redirects=False)
        try:
            if response.status_code!=200:
                response.raise_for_status();raise ValueError("Unexpected metadata redirect")
            data=bytearray()
            for chunk in response.iter_content(65536):
                data.extend(chunk)
                if len(data)>2*1024*1024:raise ValueError("Metadata page too large")
            metadata=parse_citation_page(bytes(data).decode("utf-8",errors="replace"),arxiv_id,expected_title)
            _write_metadata_cache(metadata,arxiv_id)
            return metadata
        finally:response.close()
