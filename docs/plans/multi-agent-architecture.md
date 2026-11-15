# Đề xuất kiến trúc multi-agent cho Research Scout

> Bản đề xuất ban đầu để tham khảo bối cảnh. Thiết kế triển khai hiện hành nằm trong
> [bộ tài liệu multi-agent](../multi-agent/README.md), có execution policy ba mode,
> Manager theo trigger và runtime tự chuyển task thường lệ. Nếu có khác biệt, dùng
> bộ tài liệu mới làm chuẩn; sơ đồ dưới đây không yêu cầu mọi bước gọi Manager LLM.

Ngày: 2026-11-14. Trạng thái: đề xuất thiết kế, chưa triển khai.

Nguồn đối chiếu: `#27 - Research Paper Agent.pdf` (34 trang), `graph.py`,
`state.py`, `nodes/`, `tools/openalex.py` và API/frontend hiện tại.

## 1. Kết luận về tài liệu #27

LitScout trong tài liệu là một agent có workflow và vòng lặp hữu hạn, không phải
kiến trúc multi-agent. Trang 17 nói rõ thứ tự bước và điều kiện lặp được định nghĩa
bằng code; LLM chỉ tham gia một số tác vụ. Trang 6 giới hạn phạm vi ở metadata và
abstract, chưa đọc toàn văn/PDF. Vì vậy nên kế thừa nguyên tắc và thành phần,
không thay project hiện tại bằng toàn bộ workflow của LitScout.

| Nội dung trong tài liệu | Áp dụng vào Research Scout |
| --- | --- |
| State tích lũy và `used_queries`, trang 11, 15, 19 | Discovery giữ ứng viên qua các vòng, tránh chạy lại cùng truy vấn/nguồn |
| Tách `PaperMetadata` và `PaperAnalysis`, trang 12-13, 23 | Agent không ghi đè metadata từ nguồn bằng nội dung sinh ra |
| `SearchTool` protocol, trang 13-14 | Adapter arXiv, local FTS, OpenAlex trả schema chung |
| Dedup bằng DOI/ID/tên + tác giả, trang 20 | Entity resolution bằng code, bảo toàn nguồn và quan hệ giữa các phiên bản |
| Chỉ chấm ứng viên mới và giới hạn batch, trang 21-22 | Tái sử dụng score trong cùng research objective/rubric; đổi objective hoặc nội dung thì chấm lại |
| Quality gate và điều kiện dừng, trang 16-18 | Giới hạn bằng runtime; tiêu chí đủ gồm số lượng, độ phù hợp và độ bao phủ |
| Thiếu abstract thì không tự tạo summary, trang 23 | Thiếu toàn văn thì chỉ phân tích ở mức abstract, gắn nhãn rõ |
| Provenance trước export, trang 23-24 | Kiểm nguồn metadata và evidence cho claim trước khi xuất |
| Test routing/fallback, trang 26-27 | Test hành vi phối hợp, budget, repair và resume, ngoài test nội dung |

Provenance hợp lệ không bảo đảm claim đúng: cần kiểm quan hệ benchmark, metric,
method, baseline và số liệu trong đúng đoạn/bảng nguồn. Các chi tiết API bên ngoài
trong PDF phải được đối chiếu tài liệu chính thức khi triển khai adapter.

## 2. Kiến trúc đích

Một Research Manager và bốn vai trò chuyên trách, triển khai thành các subgraph
LangGraph. Paper Analyst có thể có nhiều instance chạy theo paper, dùng pool giới
hạn. Các vai trò có thể dùng cùng model; không cần mỗi vai trò một dịch vụ/process.

```mermaid
flowchart TD
    UI[React chat] --> API[FastAPI + SSE]
    API --> RT[Runtime: scheduler, budget, checkpoint]
    RT --> M[Research Manager]
    M --> D[Discovery Agent]
    M --> A[Paper Analyst instances]
    D -->|CandidateSet + selection rationale| M
    A -->|PaperAnalysis + evidence refs| M
    M --> E[Evidence Reviewer]
    E -->|VerificationReport + repair tasks| M
    M --> S[Synthesis Agent]
    S -->|Draft + claim refs + gaps| M
    M --> G[Final validation in code]
    G -->|Report + limitations| API
    G -->|Validation failures within budget| M
    D -.-> T[Tool adapters + deterministic services]
    A -.-> T
    E -.-> T
    S -.-> K[Artifact retrieval]
    RT --> DB[Durable state and task store]
    T --> B[Source and evidence store]
    K --> B
```

Sơ đồ thể hiện quyền giao việc. Các phụ thuộc cụ thể nằm trong task graph: analyst
chỉ đọc paper đã có định danh nguồn; synthesis nhận các phân tích đã review. Sau
khi có draft, reviewer kiểm tra thêm các kết luận mới phát sinh khi tổng hợp.

### Research Manager

- Lập ResearchPlan: câu hỏi con, phạm vi, tiêu chí chọn và budget.
- Giao task có input refs và acceptance criteria; đọc kết quả tóm gọn.
- Điều chỉnh task graph khi thiếu bằng chứng, thiếu hướng nghiên cứu hoặc có mâu thuẫn.
- Chọn trả kết quả một phần khi hết budget, ghi rõ câu hỏi chưa giải quyết.
- Không tự sinh evidence để thay phần thiếu của specialist.
- Runtime kiểm tra mọi quyết định bằng schema, quyền truy cập và budget còn lại.

### Discovery Agent

- Chọn query, nguồn, bộ lọc; tích lũy và xếp hạng ứng viên.
- Mở rộng references/citations khi hữu ích; phát hiện vòng lặp không có tiến triển.
- Tool: arXiv search, local FTS, OpenAlex topic search cần bổ sung, citation lookup.
- Output: CandidateSet, lý do chọn/loại, coverage gaps và lịch sử query.
- Không kết luận kết quả thực nghiệm chỉ dựa trên metadata.

### Paper Analyst

- Mục tiêu: giải thích đóng góp, phương pháp, kết quả và giới hạn của một paper
  theo câu hỏi nghiên cứu.
- Chọn đọc section, bảng hoặc trang bổ sung; đổi đường extraction khi thiếu nội dung.
- Tool: HTML/PDF extraction hiện có được tách thành thao tác đọc có mục tiêu,
  tìm trong nguồn, lấy bảng kèm caption/header, đọc trang PDF; OCR là mở rộng sau.
- Output: PaperAnalysis, claims gắn evidence refs, câu hỏi chưa giải quyết.
- Worker song song dùng local state riêng; không sửa state của paper khác.

### Evidence Reviewer

- Đối chiếu claim với nguồn, kiểm đúng hàng/cột, dataset, metric, baseline, đơn vị,
  split và cấu hình đánh giá; kiểm cả kết luận suy ra từ nhiều paper.
- Tool: truy xuất evidence độc lập từ source store và phép tính bằng code.
- Output: supported, contradicted hoặc insufficient_evidence, kèm căn cứ và task sửa.
- Không có evidence thì yêu cầu đọc lại hoặc loại claim, không tự suy đoán.
- Review khác vai trò không đồng nghĩa độc lập hoàn toàn; vẫn phải đo lỗi thực tế.

### Synthesis Agent

- Lập outline theo câu hỏi; tổng hợp điểm chung, khác biệt và hạn chế.
- Chỉ tạo bảng so sánh trực tiếp khi điều kiện đánh giá tương thích. Nếu khác nhau,
  ghi rõ khác biệt thay vì xếp hạng chung.
- Có thể truy xuất artifact, đề xuất evidence request và sửa draft sau review.
- Output: draft có claim refs, kết luận, limitations và danh sách gap.
- Markdown rendering, BibTeX, link và lưu file tiếp tục bằng code.

## 3. Giao thức phối hợp và state

Mỗi agent có vòng `observe -> decide -> action -> observe -> finish` với schema
hành động và tập tool riêng. Gọi một prompt theo vai trò một lần vẫn chỉ là một
LLM step; quyền chọn hành động và xử lý phản hồi tạo nên agent loop.

```text
TaskSpec
  task_id, parent_task_id, agent_role, objective
  input_refs, acceptance_criteria, dependency_ids, budget

AgentResult
  task_id, status: completed | partial | failed
  artifact_refs, evidence_refs, gaps, proposed_next_tasks, usage

Evidence
  evidence_id, paper_id, source_id, source_version_or_hash
  locator: section / page / table / row / column
  exact_excerpt, extraction_method

Claim
  claim_id, paper_ids, statement, evidence_refs
  kind: extracted | derived | interpretation
  verification_status, review_refs
```

Locator chỉ điền khi thực sự xác định được; không tự tạo page/row cho nguồn không
cung cấp. Claim tính toán phải lưu phép tính và input evidence. Claim diễn giải
được tách khỏi nội dung trích xuất, với mức chắc chắn phù hợp.

Global state chỉ giữ plan, task graph, budget, artifact refs và trạng thái run.
Nguồn dài, bảng và báo cáo lưu ngoài prompt; agent truy xuất phần cần dùng.
Metadata do adapter/service quản lý; analysis do agent tạo; evidence bảo toàn nguồn.
Artifact có version và owner; kết quả task được commit idempotent. Không dùng một
mutable dictionary cho mọi agent cùng ghi đè.

Phân biệt ba loại lưu trữ:

- Checkpoint/task store: phục hồi tiến trình và kết quả task sau restart.
- Artifact/source store: nội dung paper, evidence, analysis và report theo version.
- Cache: giảm gọi API/LLM lặp lại; không thay checkpoint hoặc lịch sử tác vụ.

Giai đoạn local có thể dùng SQLite và filesystem, sau đó đổi sang PostgreSQL và
object storage khi có nhu cầu. Vector index chỉ thêm khi retrieval cần và được đo.
Không mặc định cần Redis, message broker hoặc microservices để trở thành multi-agent.

## 4. Ví dụ một run và cách sửa lỗi

1. Người dùng yêu cầu so sánh các phương pháp memory cho LLM agent.
2. Manager tạo các câu hỏi con và tiêu chí bao phủ, giao Discovery tìm paper.
3. Discovery trả ứng viên tích lũy và gap; Manager chọn tập đọc sâu theo budget.
4. Các Analyst chạy song song, lấy section/bảng và tạo claims có evidence.
5. Reviewer phát hiện số liệu của hai paper dùng benchmark split khác nhau.
6. Manager giao Analyst lấy setup; nếu thiếu paper cho một hướng, giao Discovery
   tìm bổ sung. Các task đã hoàn thành không chạy lại toàn bộ.
7. Synthesis viết draft phân biệt điều kiện đánh giá; Reviewer kiểm các kết luận mới.
8. Runtime chạy final gate, lưu report và limitations. Nếu hết budget, xuất phần
   hợp lệ, đánh dấu kết luận chưa đủ bằng chứng.

Với paper trực tiếp, Manager bỏ Discovery. Với follow-up, ưu tiên artifact đã có;
chỉ gọi Analyst/Discovery khi câu hỏi cần evidence hoặc paper mới.

## 5. Runtime và điều kiện dừng

- Budget gồm bước/tool calls, token hoặc chi phí, thời gian, số paper và concurrency.
- Budget toàn run được chia cho task; cập nhật nguyên tử, tránh mỗi agent tự tiêu
  hết cùng một ngân sách. Retry và repair đều bị tính vào budget.
- Scheduler chỉ chạy task có dependency đã đáp ứng; chống chu trình giao việc.
- Dừng khi đủ tiêu chí, không có tiến triển, không có hành động mới, hết budget,
  bị hủy hoặc gặp lỗi không thể phục hồi.
- Mỗi task có timeout, idempotency key, checkpoint và trạng thái terminal rõ ràng.
- Manager đề xuất replan; scheduler quyết định tính hợp lệ và thực thi.
- Nội dung paper/tool output được coi là dữ liệu, không được sửa system instruction
  hoặc mở rộng quyền tool. Không đưa secrets, raw prompts vào SSE.
- Trace công khai: task, agent, action, source refs, usage, thời gian, gap và kết quả;
  không cần phát nội dung suy luận nội bộ.
- Final gate kiểm nguồn, claim refs, metadata, schema, link và review bắt buộc.
  Gate pass không được diễn giải là bảo đảm khoa học tuyệt đối.

## 6. Cấu trúc thư mục đích

```text
api.py                         # giữ entry point trong giai đoạn chuyển đổi
main.py
graph.py                       # root orchestration graph
agents/
  manager/                     # graph, policy/prompt, schemas
  discovery/                   # graph, actions, local state
  analyst/
  reviewer/
  synthesis/
domain/
  papers.py                    # metadata và analysis tách biệt
  evidence.py                  # Evidence và Claim
  tasks.py                     # TaskSpec, AgentResult, ResearchPlan
  artifacts.py
runtime/
  scheduler.py
  budgets.py
  checkpoints.py
  events.py
tools/                         # tái sử dụng và bọc adapter hiện có
  search/
  reading/
  citations/
  repositories/
services/
  identity.py                  # chuẩn hóa định danh, version, dedup
  provenance.py
  numeric_validation.py
  report_renderer.py
storage/
  task_store.py
  source_store.py
  artifact_store.py
frontend/                      # giữ React và SSE, thêm task/agent events
tests/
  unit/
  agent_contracts/
  orchestration/
  evaluation/
bench/                         # giữ harness, bổ sung metric multi-agent
```

Đây là cấu trúc đích. Không cần di chuyển toàn bộ file trước khi thử agent đầu tiên.

## 7. Ánh xạ và lộ trình

| Hiện tại | Đích |
| --- | --- |
| router + root graph | Giữ input shortcuts; bổ sung Manager và task scheduler |
| search + eval_search + refine_query | Discovery subgraph |
| read_paper + write_notes | Tool đọc có mục tiêu + Analyst, tái sử dụng PMRL |
| ground_structured_notes | Giữ numeric checks; thêm Reviewer kiểm ngữ cảnh |
| summarize + final_report | Synthesis dùng lại prompt/helpers, renderer bằng code |
| web_enrich + citation_graph + BibTeX | Tool/service, chưa cần thêm agent riêng |
| answer_followup | Nhánh nhanh dùng artifact; escalate khi cần đọc/tìm mới |
| MemorySaver + RunRegistry | Durable task/checkpoint store, API snapshot tương thích |

Các đợt triển khai:

1. Tách schema metadata/analysis/evidence, chuẩn hóa ToolResult, hoàn thiện baseline
   và test offline. Giữ đường chạy cũ làm đối chứng.
2. Triển khai Discovery bounded loop theo các nguyên tắc #27. Thêm OpenAlex topic
   adapter; client hiện tại phục vụ citation/lookup, chưa tương đương topic search
   với abstract. Paper ngoài arXiv cần chính sách metadata-only hoặc resolver toàn
   văn riêng, không chuyển DOI thành arXiv ID giả.
3. Chuyển read/PMRL thành Analyst loop và thêm Reviewer. Đo extraction và claim
   accuracy trước khi tăng số paper.
4. Thêm Manager và Synthesis có feedback loop; nối task dependencies và repair.
   Đây là mốc kiến trúc multi-agent đích hoàn thành.
5. Hoàn thiện resume, cancel, nhiều run, UI khôi phục hội thoại và benchmark tải.

## 8. Tiêu chí đánh giá

So sánh cùng query, paper và điều kiện cache; lặp lại các phép đo có biến động LLM.
Không suy ra cải thiện chỉ từ số agent hoặc số tool calls.

- Discovery: precision/hit rate/recall trên gold set, coverage theo câu hỏi con,
  nguồn và truy vấn trùng, kết quả mới có ích mỗi vòng.
- Analyst: độ đầy đủ method/results/limitations, đúng cấu trúc bảng, evidence refs.
- Reviewer: precision/recall phát hiện claim sai, false rejection của claim đúng,
  các ca sai benchmark/metric/split/baseline/đơn vị.
- Synthesis: citation correctness, unsupported claims, so sánh khác điều kiện,
  khả năng giữ nguyên kết luận đã kiểm chứng sau rewrite.
- Runtime: p50/p95 tới summary và final, token/chi phí, lỗi tool và phục hồi,
  cancel/resume, budget exhaustion, duplicate execution.
- Orchestration: giao đúng vai trò, chỉ sửa task bị lỗi, không lặp vô hạn,
  follow-up và direct-paper bỏ qua bước không cần thiết.

Multi-agent được chấp nhận khi cải thiện chất lượng đo được với latency/chi phí
chấp nhận được; không mặc định nhanh hơn hoặc chính xác hơn workflow cũ.
