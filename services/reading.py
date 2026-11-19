from __future__ import annotations

from pathlib import Path

from domain.base import canonical_json,digest
from domain.evidence import Evidence,Locator,TableContext
from domain.papers import ParsedRepresentation,SourceDocument,from_legacy
from state import PaperItem
from storage.sqlite import StoreError


class PaperReader:
    def __init__(self, store, *, owner="local"):
        self.store,self.owner=store,owner

    def acquire(self, paper: PaperItem) -> tuple[PaperItem,SourceDocument,ParsedRepresentation]:
        from tools.pdf_parser import sync_extract_pdf_content
        paper=sync_extract_pdf_content(paper)
        return self.ingest(paper)

    def ingest(self, paper: PaperItem):
        """Persist raw PDF when available, otherwise an explicitly extracted-text snapshot."""
        metadata,_=from_legacy(paper)
        source_key="paper-source:"+digest((self.owner+paper.paper_id).encode())
        prior=self.store.binding(source_key)
        raw_path=Path(paper.local_pdf_path) if paper.local_pdf_path else None
        if raw_path and raw_path.is_file():
            data=raw_path.read_bytes(); kind="pdf"
        else:
            data=canonical_json({"sections":paper.sections,"text":paper.extracted_text or paper.summary,
                                 "tables":[t.model_dump() for t in paper.tables]}).encode()
            kind="abstract" if not paper.sections else "html"
        source_hash=digest(data)
        if prior and prior["hash"]==source_hash:
            source=SourceDocument.model_validate(self.store.get_object(prior["ref"],owner_scope=self.owner))
        else:
            source=self.store.add_source(data,paper_id=paper.paper_id,source_type=kind,owner_scope=self.owner,
                source_id=prior["id"] if prior else digest(source_key.encode()),version=prior["version"]+1 if prior else 1,
                external_version=paper.arxiv_id,source_url=paper.arxiv_abs_url or paper.source_url)
            self.store.bind(source_key,{"id":source.source_id,"version":source.version,"hash":source_hash,"ref":source.ref})
        sections=dict(paper.sections) or {"abstract":paper.summary or paper.extracted_text or ""}
        tables={}
        for i,t in enumerate(paper.tables):
            if t.rows:
                tables[t.label or f"Table {i+1}"]=TableContext(caption=t.caption,headers=tuple(t.rows[0]),
                    rows=tuple(tuple(r) for r in t.rows[1:]),setup=sections.get("setup","")).model_dump(mode="json")
        pages={}
        if kind=="pdf" and raw_path:
            import pymupdf
            with pymupdf.open(raw_path) as pdf:
                pages={i+1:pdf[i].get_text() for i in range(min(len(pdf),50))}
        parsed=ParsedRepresentation.build(source,"hybrid-reader-v1",sections=sections,tables=tables,pages=pages)
        parsed=parsed.model_copy(update={"extraction_id":digest((source.ref+parsed.representation_hash+parsed.extractor_version).encode())})
        self.store.put_extraction(parsed,owner_scope=self.owner)
        self.store.bind("reader:"+source.ref,{"paper":paper.model_dump(mode="json"),"extraction_ref":parsed.ref,
            "origin":"raw_pdf" if kind=="pdf" else "extracted_snapshot"})
        return paper,source,parsed

    def outline(self, parsed):
        return {"sections":list(parsed.sections),"tables":list(parsed.tables),"pages":list(parsed.pages)}

    def read_section(self, parsed, section):
        if section not in parsed.sections: raise StoreError("Unknown section")
        return parsed.sections[section]

    def get_table(self, parsed, table):
        if table not in parsed.tables: raise StoreError("Unknown table")
        return parsed.tables[table]

    def read_page(self, parsed, page):
        if page not in parsed.pages: raise StoreError("Unknown page")
        return parsed.pages[page]

    def search(self, parsed, query):
        terms=set(query.casefold().split())
        return [k for k,v in parsed.sections.items() if any(t in v.casefold() for t in terms)]

    def packet(self, source, parsed, *, sections=None, tables=None, max_chars=16000,focus=None):
        selected=sections if sections is not None else [k for k in ("abstract","methodology","setup","experiments","limitations") if k in parsed.sections]
        if focus=="concept" and sections is None:
            import re
            structural=[k for k in parsed.sections if re.search(r"architecture|framework|method|background|preliminar|introduction|overview|system|model|kiến trúc",k,re.I)]
            selected=list(dict.fromkeys(structural+selected))
        pieces=[]; size=0;truncated=False
        for section in selected:
            text=self.read_section(parsed,section)
            # Bound packets at paragraph boundaries; never invent a locator.
            width=min(5000,max(0,max_chars-size));start=0
            if focus=="concept" and len(text)>width and width:
                import re
                # Exact contiguous windows preserve source locators. Prefer
                # structural descriptions over introductory importance claims.
                pattern=r"\b(consists?|components?|modules?|input|output|receives?|passes?|produces?|layers?|messages?|interact\w*|workflow|architecture|gồm|đầu vào|đầu ra|thành phần|chuyển|xử lý)\b"
                offsets=list(range(0,max(1,len(text)-width+1),1000))+[max(0,len(text)-width)]
                start=max(offsets,key=lambda offset:len(set(re.findall(pattern,text[offset:offset+width].casefold()))))
            excerpt=text[start:start+width]
            truncated=truncated or len(excerpt)<len(text)
            if not excerpt.strip(): continue
            evidence=Evidence(evidence_id=digest((parsed.ref+section+excerpt).encode()),paper_id=source.paper_id,
                source_ref=source.ref,source_hash=source.content_hash,extraction_ref=parsed.ref,
                locator=Locator(section_id=section),exact_excerpt=excerpt)
            self.store.put_evidence(evidence,owner_scope=self.owner)
            pieces.append({"ref":evidence.ref,"section":section,"text":excerpt})
            size+=len(excerpt)
        for table_id in (tables if tables is not None else parsed.tables):
            raw=self.get_table(parsed,table_id)
            text=canonical_json(raw)
            if size+len(text)>max_chars:truncated=True;continue
            evidence=Evidence(evidence_id=digest((parsed.ref+table_id).encode()),paper_id=source.paper_id,
                source_ref=source.ref,source_hash=source.content_hash,extraction_ref=parsed.ref,
                locator=Locator(table_id=table_id),table=TableContext.model_validate(raw))
            self.store.put_evidence(evidence,owner_scope=self.owner)
            pieces.append({"ref":evidence.ref,"table_id":table_id,"table":raw});size+=len(text)
        return {"paper_id":source.paper_id,"source_ref":source.ref,"extraction_ref":parsed.ref,
                "evidence":pieces,"outline":self.outline(parsed),"truncated":truncated}

    def page_packet(self,source,parsed,page,*,max_chars=5000):
        text=self.read_page(parsed,page);excerpt=text[:max_chars]
        pieces=[]
        if excerpt.strip():
            evidence=Evidence(evidence_id=digest((parsed.ref+str(page)+excerpt).encode()),paper_id=source.paper_id,
                source_ref=source.ref,source_hash=source.content_hash,extraction_ref=parsed.ref,
                locator=Locator(page=page),exact_excerpt=excerpt)
            self.store.put_evidence(evidence,owner_scope=self.owner)
            pieces=[{"ref":evidence.ref,"page":page,"text":excerpt}]
        return {"paper_id":source.paper_id,"source_ref":source.ref,"extraction_ref":parsed.ref,
                "evidence":pieces,"truncated":len(text)>len(excerpt)}
