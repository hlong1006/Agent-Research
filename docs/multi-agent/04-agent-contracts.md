# 04. Thiết kế từng vai trò

[Mục lục](README.md) | [Execution policy](02-execution-policy.md) | [Contracts](03-data-contracts.md)

Các action dưới đây là interface mục tiêu; phải xây adapter trước khi cấp cho model.
Runtime chỉ thực thi action trong schema/allowlist. Mỗi role có thể dùng cùng một
model; lựa chọn model khác phải dựa trên evaluation cùng workload.

## 1. Research Manager

**Input:** user objective, constraints, intent/profile, plan hiện tại, task summaries,
coverage gaps và remaining budget projection. Không nhận toàn bộ nguồn dài.

**Action:** propose_plan, propose_plan_patch, request_specialist_task, propose_finish.
Runtime cấp ID, validate DAG, scope và budget. Manager không trực tiếp sửa ledger,
metadata, evidence hay gắn semantic verdict thay Reviewer.

**Output:** ResearchPlan gồm subquestions, inclusion/exclusion criteria, required
evidence, task proposals, acceptance criteria và kết quả kỳ vọng. PlanPatch chỉ mô
tả delta, lý do và affected task refs, không viết lại toàn bộ lịch sử.

**Mode:** template bằng code cho direct paper/follow-up rõ ràng; single LLM khi
initial planning phức tạp; các replan task được kích hoạt bởi gap chuyên môn.

**Acceptance:** đủ scope để dispatch; task chỉ dùng capability thực có; không có
dependency cycle; mục tiêu nằm trong yêu cầu user; có điều kiện dừng. Không tự đặt
năm lọc hay tiêu chí loại paper mà không ghi rõ đó là giả định có thể điều chỉnh.

## 2. Discovery

**Input:** subquestions, criteria, source capabilities, query history và candidate refs.

**Actions:** search(source, query, filters, limit), lookup_identifiers,
expand_references, expand_citations, request_batch_scoring, finish_candidates.
Không tự đổi user objective để có nhiều kết quả hơn.

**Đường thông thường:** chuẩn hóa query/source request -> search -> deterministic
normalize/dedup/prefilter -> một LLM batch scoring -> coverage projection.

**Loop:** source/query strategy cần điều chỉnh do thiếu relevance hoặc coverage.
HTTP failure được tách khỏi scientific gap. Query fingerprint gồm source và filters;
lọc trùng không cấm tìm cùng text trên nguồn khác có dữ liệu khác.

**Output:** CandidateSet gồm canonical IDs, score/reason, scored_from, subquestion
mapping, selection/exclusion rationale, source availability và missing coverage.
Score fallback bằng heuristic có nhãn riêng, không coi tương đương LLM-scored.

**Acceptance:** không duplicate identity rõ ràng; tiêu chí chọn đúng scope; có ID
truy nguồn; gap minh bạch. Coverage = phần subquestion có ứng viên đủ relevance,
tính theo trọng số đã chốt trong plan; đây là ước lượng coverage retrieval, chưa phải
bằng chứng đã trả lời câu hỏi. Cần hiệu chuẩn threshold trên gold set.

**Dừng:** đạt criteria, hết search budget, không có strategy khả thi hoặc bão hòa
(khởi điểm: hai vòng liên tiếp không có ứng viên mới hữu ích). Không giảm threshold
âm thầm để đạt số lượng tối thiểu.

## 3. Paper Analyst

**Input:** paper/source version, research question, SourcePacket và analysis đã có.

**Actions:** get_outline, read_sections, search_within_paper, get_tables,
read_pdf_pages, extract_analysis, report_gap, finish_analysis. Nên hỗ trợ batch
section/table retrieval. OCR chỉ cấp sau khi có implementation và evaluation.

**Đường thông thường:** acquisition/parse bằng code, packet có method/results/setup/
limitations phù hợp, single LLM extraction PMRL + structured claims + evidence refs.
Tái sử dụng PMRL hiện có; không bắt model tóm tắt lặp từng section rồi viết lại toàn
bộ nội dung nếu không cần.

**Loop:** lựa chọn đoạn/bảng/trang bổ sung khi packet thiếu hoặc extraction lỗi.
Known table ID đi thẳng code task. Missing evidence không đồng nghĩa paper không
có thông tin; phân biệt chưa tìm thấy và nguồn thực sự không cung cấp.

**Output:** PaperAnalysis gồm contributions, PMRL, methods, setup, claims, evidence
refs, source coverage và gaps. Claim mới bắt đầu unverified; Analyst không tự
chấp nhận chính claim của mình chỉ bằng confidence.

**Acceptance:** evidence refs resolve về đúng source snapshot, thiếu gì ghi rõ,
không tự tạo số liệu hoặc metadata. Nguồn abstract-only chỉ cho abstract-level
analysis, không được gắn complete full-text analysis.

## 4. Evidence Reviewer

**Input:** claim versions, independent source lookup refs, structured facts và checks.
Reviewer lấy evidence từ source store, không chỉ đọc lời giải thích của Analyst.

**Actions:** retrieve_evidence, get_table_context, read_setup, compare_facts,
calculate_registered_expression, issue_verdict, request_repair. Calculation dùng
handler đã kiểm soát, không cần quyền arbitrary shell/Python execution.

**Đường thông thường:** code checks toàn bộ refs/excerpts/numbers; semantic review
batch theo bảng/section cho thực nghiệm, so sánh và diễn giải. Claim metadata có thể
xác minh trực tiếp bằng adapter/code với method được ghi rõ.

**Loop:** cần thêm nguồn để xác định method/dataset/split/baseline hoặc giải quyết
mâu thuẫn. Hai model đồng ý không thay thế bằng chứng nguồn.

**Output:** VerificationReport theo claim, semantic verdict, validation methods,
evidence refs, lỗi và repair request có phạm vi cụ thể.

**Acceptance:** supported phải có căn cứ đúng quan hệ; contradicted khác với
insufficient_evidence; không tự viết lại nguồn. False acceptance và false rejection
đều được đo. Khi hết budget, kết luận thiếu căn cứ không tự được chấp nhận.

## 5. Synthesis

**Input:** accepted analyses, current reviews, plan, coverage/gaps và claim refs.

**Actions:** retrieve_artifacts, propose_outline, draft_synthesis,
request_evidence_task, revise_draft, finish_draft. Không truy cập unrestricted web
để bổ sung thông tin ngoài scope mà không tạo task/source record.

**Đường thông thường:** một LLM call trên structured analyses đủ nguồn. Report nhỏ
có thể dùng template/renderer. Tách outline riêng chỉ khi report phức tạp chứng minh
được cần; không mặc định thêm một LLM call cho mọi run.

**Loop:** thiếu evidence cho kết luận mới hoặc revision sau review. Trình bày theo
paper-level, method-level, research-level khi phù hợp; không buộc mọi report theo
cùng ba cấp nếu user chỉ hỏi một paper.

**Output:** draft blocks gắn claim refs, new/changed claim manifest, limitations,
unanswered questions. Novel cross-paper inference phải được review trước publish.
Không so sánh trực tiếp khác benchmark/split/unit hoặc coi thiếu báo cáo là không có.

**Acceptance:** claim refs đầy đủ, review đúng version; report trả lời câu hỏi;
không có kết luận mạnh hơn nguồn; metadata/link/BibTeX do code render.

## 6. Shared role boundary

Every task có output schema, structured error, usage và exit reason. Public trace
chỉ dùng operational summary. Role prompts mô tả mục tiêu, nguồn đáng tin cậy,
tools, action schema và stop rules; không yêu cầu phát chain-of-thought.

Không thêm một agent riêng cho mỗi tool hoặc mỗi field PMRL. Thêm vai trò mới chỉ
khi có mục tiêu/chính sách/capability riêng và benchmark cho thấy lợi ích.

## 7. Kịch bản phối hợp bắt buộc

1. Direct paper đủ nguồn: code template -> Analyst single LLM -> review -> synthesis;
   không có Discovery/Manager LLM không cần thiết.
2. Topic thiếu hướng nghiên cứu: Discovery loop, nếu cần đổi plan thì Manager replan.
3. Sai baseline: Reviewer tạo lỗi cụ thể, Analyst sửa đúng claim, review lại version mới.
4. Table parser không giữ header: đổi retrieval/extraction; nếu vẫn thiếu thì partial.
5. Follow-up đã có evidence: reuse, trả lời và review delta, không tải lại mọi paper.
6. Budget hết khi repair: giữ claim supported, loại claim sai, công bố gap của report.
