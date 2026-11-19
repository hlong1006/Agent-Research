"""Evidence-backed concept coverage, independent from paper/result summaries."""
import re

from services.conversation_routing import normalize


FACETS=(("definition","Khái niệm và mục đích"),
        ("components","Các thành phần và vai trò"),
        ("data_flow","Luồng hoạt động"),
        ("mechanism","Cơ chế phối hợp và xử lý"),
        ("variants","Biến thể và phạm vi áp dụng"))
REQUIRED=("definition","components","data_flow")
CONCEPT_POLICY="concept-v1"


def requested(query,*,direct=False):
    q=normalize(query)
    explicit=re.search(r"\b(kien truc|ly thuyet|co che|cau truc|la gi|hoat dong|architecture|theory|what is|what are|how does|explain how)\b",q)
    # A topic research answer introduces the concept before the bibliography,
    # even when the user only says "papers about ...". Direct-paper reviews
    # and explicit report followups keep their cheaper path unless requested.
    return bool(explicit) or (not direct and bool(q))


def facet(claim):
    return claim.structured_facts.get("_concept_facet")


def eligible(claim):
    scope=claim.structured_facts.get("_concept_scope")
    valid_scope=scope=="general" or (scope=="canonical" and claim.structured_facts.get("_canonical_source") is True)
    if facet(claim) not in dict(FACETS) or not valid_scope:return False
    if facet(claim)=="components":
        parts=claim.structured_facts.get("_concept_parts",[])
        return isinstance(parts,list) and len(parts)>=2 and all(isinstance(p,dict) and p.get("name","").strip() and p.get("role","").strip() for p in parts)
    if facet(claim)=="data_flow":
        steps=claim.structured_facts.get("_concept_steps",[])
        return isinstance(steps,list) and len(steps)>=2 and all(isinstance(s,dict) and all(s.get(k,"").strip() for k in ("input","operation","output")) for s in steps)
    return True


def groups(claims):
    result={key:[] for key,_ in FACETS}
    seen=set()
    for claim in claims:
        if eligible(claim) and claim.statement not in seen:
            result[facet(claim)].append(claim);seen.add(claim.statement)
    return result


def missing(claims):
    by_facet=groups(claims)
    return [key for key in REQUIRED if not by_facet[key]]


def execution_problem(gaps):
    errors=[g for g in gaps if g.startswith(("Analysis failed:","Review failed:","Paper acquisition/analysis failed"))]
    if not errors:return None
    if any("PROVIDER_SCHEMA_REJECTED" in g or "PROVIDER_REQUEST_REJECTED" in g for g in errors):
        return "Dịch vụ mô hình đã từ chối yêu cầu phân tích nguồn. Phần kiến trúc chưa được xử lý xong; chưa thể kết luận nguồn thiếu bằng chứng."
    if any("BUDGET_EXHAUSTED" in g for g in errors):
        return "Ngân sách xử lý chưa đủ để hoàn tất phân tích hoặc kiểm chứng nguồn. Phần kiến trúc chưa được đánh giá đầy đủ."
    return "Bước đọc hoặc kiểm chứng nguồn chưa hoàn tất do lỗi thực thi. Phần kiến trúc chưa được đánh giá đầy đủ."


def explanation_blocks(claims,*,problem=None):
    by_facet=groups(claims);blocks=[]
    if problem and not any(by_facet.values()):
        return [{"type":"caveats","heading":"Phân tích nguồn chưa hoàn tất","text":problem}]
    for key,heading in FACETS:
        items=by_facet[key]
        if items:
            descriptions=[]
            for claim in items:
                descriptions.append({"finding":claim.statement})
                if claim.structured_facts.get("_concept_scope")=="canonical":
                    descriptions.append({"finding":"Phạm vi: kiến trúc gốc theo nguồn nền tảng.","why":"Các biến thể có thể thay đổi cấu trúc hoặc cấu hình này."})
                if key=="components":descriptions.extend({"finding":p["name"],"why":p["role"]} for p in claim.structured_facts["_concept_parts"])
                if key=="data_flow":descriptions.extend({"finding":f"{i+1}. {s['input']} → {s['operation']} → {s['output']}"} for i,s in enumerate(claim.structured_facts["_concept_steps"]))
            blocks.append({"type":"insights","heading":heading,
                "items":descriptions,"claimRefs":[c.ref for c in items]})
        elif key in REQUIRED:
            blocks.append({"type":"caveats","heading":heading,
                "text":problem or "Chưa có đủ bằng chứng đã kiểm chứng cho mục này; tổng quan kiến trúc còn thiếu."})
    return blocks
