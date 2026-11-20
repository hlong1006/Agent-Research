"""Build an overview from accepted claims; never display raw PMRL generation."""
from collections import defaultdict


ASPECTS=(
    ("overview","Tổng quan","intuition"),
    ("problem","Bài toán","problem"),
    ("method","Phương pháp và đóng góp","intuition"),
    ("application","Ứng dụng","intuition"),
    ("result","Kết quả","keyResults"),
    ("limitation","Hạn chế","caveats"),
)


def claim_groups(claims):
    groups=defaultdict(list)
    for claim in claims:
        aspect=claim.structured_facts.get("_aspect","result")
        groups[aspect if aspect in {a[0] for a in ASPECTS} else "result"].append(claim)
    return groups


def verified_notes(claims,gaps=()):
    groups=claim_groups(claims)
    def text(*aspects):return "\n".join(c.statement for aspect in aspects for c in groups[aspect])
    return {"problem":text("overview","problem"),"method":text("method","application"),
            "result":text("result"),"limitation":"\n".join(filter(None,[text("limitation"),*dict.fromkeys(gaps)]))}


def paper_analysis_status(analysis):
    failures = [gap for gap in analysis["gaps"]
                if gap.startswith(("Analysis failed:", "Review failed:", "Paper acquisition/analysis failed"))]
    if any("BUDGET_EXHAUSTED" in gap for gap in failures):
        return "Lượt này thiếu ngân sách để xử lý hoặc kiểm chứng đầy đủ bài này."
    if any("INVALID_OUTPUT_SCHEMA" in gap for gap in failures):
        return "Bước phân tích hoặc kiểm chứng trả dữ liệu sai định dạng."
    if failures:
        return "Đọc, phân tích hoặc kiểm chứng chưa hoàn tất do lỗi xử lý."
    return "Lượt này chưa xác minh được nhận định nào từ các đoạn nguồn đã đọc."


def paper_blocks(analysis):
    groups=claim_groups(analysis["claims"]);blocks=[]
    for aspect,heading,kind in ASPECTS:
        statements=[c.statement for c in groups[aspect]]
        if not statements:continue
        if kind in {"keyResults","caveats"}:
            blocks.append({"type":kind,"heading":heading,"items":statements})
        else:blocks.append({"type":kind,"heading":heading,"text":" ".join(statements)})
    if not analysis["claims"]:
        blocks.append({"type":"caveats","heading":"Trạng thái phân tích","text":paper_analysis_status(analysis)})
    if analysis["gaps"]:
        blocks.append({"type":"caveats","heading":"Phần chưa xác minh","items":list(dict.fromkeys(analysis["gaps"]))})
    return blocks


def comparison_rows(analyses):
    rows=[]
    for analysis in analyses:
        groups=claim_groups(analysis["claims"])
        def text(*aspects):
            return " ".join(c.statement for aspect in aspects for c in groups[aspect]) or "Chưa đủ bằng chứng"
        paper=analysis["paper"]
        rows.append({"paperId":paper.paper_id,"title":paper.title,"url":paper.arxiv_abs_url or paper.source_url,
            "problem":text("overview","problem"),"method":text("method"),"application":text("application"),
            "result":text("result"),"limitation":text("limitation")})
    return rows


def benchmark_rows(analyses, limit=6):
    """Select a short, paper-balanced table from reviewed quantitative claims."""
    rows_by_paper = []
    for analysis in analyses:
        paper = analysis["paper"]
        rows = []
        seen = set()
        for claim in analysis["claims"]:
            facts = claim.structured_facts
            fields = ("benchmark", "split", "metric", "method", "method_value", "unit", "baseline", "baseline_value")
            values = {key: str(facts.get(key) or "").strip() for key in fields}
            if not all(values[key] for key in ("benchmark", "metric", "method_value")):
                continue
            if not (values["baseline"] and values["baseline_value"]):
                values["baseline"] = values["baseline_value"] = ""
            signature = tuple(values.values())
            if signature in seen:
                continue
            seen.add(signature)
            rows.append({
                **values, "title": paper.title, "url": paper.arxiv_abs_url or paper.source_url,
                "claimRef": claim.ref,
            })
        rows_by_paper.append(rows)
    return [
        rows[index]
        for index in range(limit)
        for rows in rows_by_paper if index < len(rows)
    ][:limit]


def answer_summary(analyses,synthesis,gaps,report_id,*,followup=False,query="",concept_required=None):
    count=len(analyses)
    from services.concept_explanation import requested,explanation_blocks,groups as concept_groups,eligible,execution_problem
    if concept_required is None:concept_required=requested(query,direct=count==1 and not followup)
    concept_claims=[*synthesis,*(c for a in analyses for c in a["claims"])]
    problem=execution_problem(gaps)
    concept_prefix=explanation_blocks(concept_claims,problem=problem) if concept_required else []
    refs=[];cards=[]
    for analysis in analyses:
        paper=analysis["paper"]
        ref={"paperId":paper.paper_id,"title":paper.title,"arxivId":paper.arxiv_id,
             "published":paper.published,"url":paper.arxiv_abs_url or paper.source_url}
        refs.append(ref)
        groups=claim_groups(analysis["claims"])
        introductory=groups["overview"] or groups["problem"] or groups["method"] or analysis["claims"]
        cards.append({**ref,"intuition":introductory[0].statement if introductory else paper_analysis_status(analysis),
                      "expanded":True,"blocks":paper_blocks(analysis)})
    if count==1 and not followup:
        blocks=concept_prefix+paper_blocks(analyses[0])
        intro=cards[0]["intuition"]
    else:
        blocks=list(concept_prefix)
        synthesis_groups=defaultdict(list)
        for claim in synthesis:
            if not concept_required or not eligible(claim):
                synthesis_groups[claim.structured_facts.get("_synthesis_section","overview")].append(claim)
        for section,heading in (("overview","Tổng quan chủ đề"),("theory","Lý thuyết và cơ chế"),("applications","Các hướng ứng dụng")):
            if synthesis_groups[section]:blocks.append({"type":"insights","heading":heading,"items":[{"finding":c.statement} for c in synthesis_groups[section]]})
        from services.conversation_routing import normalize
        if not concept_required and not synthesis_groups["theory"] and any(term in normalize(query) for term in ("ly thuyet","theory")):
            blocks.append({"type":"caveats","heading":"Lý thuyết và cơ chế","text":"Nguồn đã kiểm chứng hiện chưa đủ để giải thích đầy đủ cơ chế nền tảng. Các kết quả ứng dụng dưới đây không thay thế phần lý thuyết còn thiếu."})
        blocks.append({"type":"paperCards","heading":"Các paper và đóng góp","items":cards})
        if count>1:
            blocks.append({"type":"paperComparison","heading":"So sánh các paper","rows":comparison_rows(analyses),
                "note":"Bảng đối chiếu phạm vi và nội dung đã có bằng chứng. Kết quả khác benchmark hoặc thiết lập không được dùng để xếp hạng hơn/kém."})
        for section,heading in (("comparison","Nhận xét so sánh"),("limitations","Giới hạn của tổng hợp")):
            if synthesis_groups[section]:blocks.append({"type":"insights","heading":heading,"items":[{"finding":c.statement} for c in synthesis_groups[section]]})
        intro=synthesis[0].statement if synthesis else "Tổng quan theo từng bài được trình bày dưới đây; chưa đủ bằng chứng cho kết luận tổng hợp."
    # For multi-paper queries the lead must not impersonate the first paper.
    lead=intro if count==1 else f"Đã chọn {count} bài trong phạm vi tìm kiếm hiện tại. "+intro
    if concept_required:
        definitions=concept_groups(concept_claims)["definition"]
        lead=definitions[0].statement if definitions else problem or "Phần giải thích kiến trúc chưa có đủ bằng chứng; các mục còn thiếu được nêu trước phần paper liên quan."
    if gaps:blocks.append({"type":"caveats","items":list(dict.fromkeys(gaps))})
    benchmarks = benchmark_rows(analyses)
    if benchmarks:
        index = next((i for i, block in enumerate(blocks)
                      if block["type"] in {"paperCards", "keyResults"}), len(concept_prefix))
        blocks.insert(index, {"type":"benchmarks", "heading":"Benchmark đã kiểm chứng", "rows":benchmarks})
    return {"kind":"single" if count==1 else "multi","lead":lead,"papers":refs,
            "paper":refs[0] if count==1 else {},"blocks":blocks,"actions":{"reportId":report_id}}
