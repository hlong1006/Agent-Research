# Research Scout — Thiết kế kiến trúc Multi-Agent Research System

> **Phiên bản:** 1.0 — Architecture Proposal  
> **Ngày:** 14/11/2026  
> **Trạng thái:** Tài liệu đề xuất; **chưa xác nhận đã triển khai**.  
> **Cơ sở:** `multi-agent-architecture.md` do người dùng cung cấp, tài liệu `#27 - Research Paper Agent.pdf` (LitScout), và phần phân tích kiến trúc trong cuộc trao đổi.  
> **Phạm vi:** Định hướng nâng cấp Research Scout hiện tại, không mặc định mọi module hoặc API mô tả đều đã tồn tại trong repository.

---

## 0. Executive Summary

**Quyết định:** Nâng cấp Research Scout theo mô hình **Hierarchical, Evidence-Aware Multi-Agent**, ưu tiên tái sử dụng code đã có. Sử dụng **LangGraph** để tổ chức root orchestration graph và các specialist subgraph; **FastAPI + SSE** để tương tác frontend; tách riêng **runtime control**, **tool/data services** và **artifact/evidence storage**.

**Kiến trúc đích:**

1. **Research Manager**: lập kế hoạch, giao nhiệm vụ, nhận kết quả, quyết định replan/sửa lỗi.
2. **Discovery Agent**: tìm kiếm, lọc trùng, xếp hạng và kiểm tra độ bao phủ tài liệu.
3. **Paper Analyst**: đọc paper có mục tiêu, rút trích phương pháp, kết quả, claim và evidence; có thể chạy song song theo paper.
4. **Evidence Reviewer**: kiểm chứng claim so với đoạn/bảng nguồn, thông số đánh giá, dataset, split và baseline; yêu cầu sửa nếu cần.
5. **Synthesis Agent**: tổng hợp xuyên paper, lập bảng so sánh hợp lệ, viết báo cáo với các tham chiếu claim.

**Điểm khác biệt quan trọng:** Không biến mọi node thành một Agent dùng prompt. Các bước như normalize, dedup, schema validation, kiểm tra số học, provenance và render file vẫn nên chạy **deterministically bằng code**. Manager đưa ra *đề xuất hành động*; runtime xác thực quyền, dependency, budget rồi mới thực thi.

**Tiêu chí thành công:** Hệ thống mới phải tạo báo cáo có nguồn đáng tin cậy hơn, ít unsupported claims hơn, hoặc cải thiện kết quả/cost được đo bằng benchmark. *Nhiều agent không đồng nghĩa chính xác hơn.*

---

## 1. Bối cảnh, mục tiêu và giới hạn

### 1.1. Điểm xuất phát

Bản thiết kế gốc mô tả Research Scout có các thành phần như `graph.py`, `state.py`, `search`, `eval_search`, `refine_query`, `read_paper`, `write_notes`, `ground_structured_notes`, `summarize`, `final_report`, `web_enrich`, `citation_graph`, `answer_followup` và frontend React/FastAPI. Đây là **ánh xạ theo tài liệu đề xuất**, không phải kết luận sau khi audit mã nguồn.

LitScout trong PDF là **một Agent với workflow/vòng lặp hữu hạn**, chưa phải multi-agent. Nên **kế thừa nguyên tắc**: shared state có kiểm soát, search tool abstraction, normalize/dedup, bounded loop, source provenance, fallback và kiểm thử; không sao chép toàn bộ cách tổ chức LitScout.

### 1.2. Mục tiêu chức năng

- Nhận câu hỏi nghiên cứu hoặc danh sách paper/DOI/arXiv URL.
- Tìm paper từ arXiv, OpenAlex, local full-text/FTS (và nguồn khác khi có adapter).
- Lọc trùng theo định danh; phân biệt những phiên bản của cùng paper.
- Chọn paper theo relevance, coverage, diversity và budget.
- Đọc HTML/PDF có mục tiêu: section, bảng, caption, trang và metadata nguồn.
- Trích xuất các thông tin có cấu trúc: contributions, methods, datasets, metrics, baselines, results, limitations.
- Gắn các claim với evidence; review và repair có giới hạn.
- Tạo literature review theo chủ đề, không đơn thuần ghép tóm tắt từng paper.
- Tạo báo cáo Markdown/BibTeX và file kết quả bằng renderer deterministic.
- Có streaming tiến trình, resume/cancel và sử dụng lại artifact trong follow-up.

### 1.3. Phi chức năng

- **Correctness:** nguồn có thể truy vết; không tự tạo DOI/page/table/evidence.
- **Reliability:** retry hữu hạn, idempotency, checkpoint, partial result khi budget hết.
- **Cost:** budget theo run và task; theo dõi tokens, tool calls, elapsed time.
- **Security:** input PDF/web là dữ liệu không tin cậy; principle of least privilege.
- **Observability:** event và trace ở mức task/action/artifact; không cần hiển thị private reasoning.
- **Extensibility:** adapter công cụ và schema độc lập model/vendor.

### 1.4. Những gì không đưa vào MVP

- Multi-agent peer-to-peer không có Manager.
- Mỗi Agent là một microservice riêng, Kubernetes, Kafka hay Redis nếu chưa cần.
- Long-term personalized memory phức tạp; vector DB mặc định.
- Full autonomous tool use không giới hạn.
- Tự suy ra phương pháp và kết quả từ title khi không có full text/abstract.
- Tuyên bố Reviewer đảm bảo tính đúng đắn khoa học tuyệt đối.

---

## 2. Kiến trúc tổng thể

```mermaid
flowchart TD
    UI[React UI: chat / jobs / evidence viewer] --> API[FastAPI + SSE]
    API --> RT[Runtime: task scheduler / budget / checkpoint / cancellation]
    RT --> MG[Research Manager]
    MG --> DG[Discovery Agent subgraph]
    MG --> AP[Paper Analyst pool: N independent tasks]
    MG --> RV[Evidence Reviewer subgraph]
    MG --> SY[Synthesis Agent subgraph]
    DG -->|CandidateSet + coverage gaps| MG
    AP -->|PaperAnalysis + claim/evidence refs| MG
    RV -->|VerificationReport + repair requests| MG
    SY -->|Draft + synthesis claims| MG
    MG --> FG[Final deterministic gate]
    FG -->|Valid report or partial + limitations| API
    FG -->|Actionable error within budget| MG
    DG -. tool calls .-> TL[Tool adapters: search / citation / retrieval]
    AP -. tool calls .-> RD[Reading services: section / page / table]
    RV -. independent retrieval .-> RD
    SY -. artifact retrieval .-> ART[Artifact store]
    RT --> TS[(Task + checkpoint store)]
    TL --> SRC[(Source + evidence store)]
    RD --> SRC
    ART --> SRC
```

### 2.1. Bốn tầng kiến trúc

| Tầng | Vai trò | Ranh giới |
|---|---|---|
| Presentation/API | Chat, file, progress, run management | Không tự đưa ra quyết định khoa học |
| Runtime/Orchestration | Task dependencies, scheduling, budget, checkpoint, cancellation | Không tự tạo evidence hay nội dung kết luận |
| Agent/Subgraphs | Lập kế hoạch, khám phá, đọc/diễn giải, review, synthesis | Chỉ gọi tool đúng quyền, trả structured results |
| Tools/Domain/Storage | Fetch/parse, identity resolution, numeric checks, provenance, lưu artifact | Không tự đổi nhiệm vụ/chiến lược nghiên cứu |

### 2.2. Quy tắc cốt lõi

1. **Manager owns delegation, runtime owns execution.**
2. **Agents exchange references and typed contracts**, không trao toàn bộ context dài qua lại.
3. **Source is immutable or versioned**; generated analysis lưu riêng.
4. **Analyst và Reviewer độc lập về task và khả năng truy xuất nguồn**, dù có thể dùng cùng model.
5. **Synthesis chỉ dùng verified/reviewed materials** theo policy; claim mới sau synthesis phải review.
6. **Every loop is bounded**: max steps, tools, repairs, wall-clock/cost.
7. **Fast paths:** paper trực tiếp bỏ qua Discovery; follow-up dùng artifact có sẵn khi đủ.

---

## 3. Agent specifications

### 3.1. Research Manager

**Input:** user objective, user constraints, task summaries, availability of artifacts, remaining budget.  
**Output:** `ResearchPlan`, `TaskSpec[]`, dispatch/replan decision, acceptance/partial decision.

**Trách nhiệm:**
- Phân rã nghiên cứu thành subquestions và tiêu chí inclusion/exclusion.
- Xác định mức độ sâu, số paper, kế hoạch tìm/đọc/review.
- Tạo task graph với input refs, dependency IDs, acceptance criteria và budgets.
- Dựa trên gaps/verification reports để tạo nhiệm vụ bổ sung có mục tiêu.
- Kết thúc khi đủ tiêu chí hoặc ghi partial/limitations nếu bị giới hạn.

**Không được:** tự tạo nguồn thay specialist, thay source metadata, vượt budget runtime, trực tiếp ghi artifact của Agent khác.

**Vòng nội bộ:** `Plan → Dispatch → Observe Results → Evaluate → Replan/Finish`.

**Trigger replan hợp lệ:** thiếu câu hỏi con quan trọng, evidence insufficiency, contradiction, discovery saturation, analyst failure, synthesis claim cần bổ sung căn cứ. Không replan chỉ vì có phản hồi bất kỳ.

### 3.2. Discovery Agent

**Input:** subquestions, year/filter, inclusion rubric, search tool permissions, max candidates/rounds.  
**Output:** `CandidateSet` + paper IDs + rank/rationale + coverage map + `used_queries` + gaps.

**Workflow:**

```mermaid
flowchart LR
    Q[Research question] --> P[Plan bounded queries]
    P --> S[Search adapters]
    S --> N[Normalize IDs & dedup]
    N --> R[Rank / select / diversify]
    R --> G{Relevance + coverage + budget gate}
    G -->|Insufficient and progress possible| F[Refine query]
    F --> S
    G -->|Enough / exhausted| O[CandidateSet + gaps]
```

**Core implementation:**
- `SearchTool` protocol: `search(query, filters, limit) -> list[PaperMetadata]`.
- Adapters: arXiv, local full-text/FTS, OpenAlex topic search; source metadata được chuẩn hóa.
- Identity resolution: DOI, OpenAlex ID, arXiv ID, normalized title + author; không gộp chỉ theo title similarity.
- Reuse scoring khi cùng objective/rubric/source version; nếu thay rubric phải re-score.
- Hybrid retrieval (FTS/BM25 + embeddings + rerank) **là cải tiến cần benchmark**, không mặc định triển khai.
- Quality gate đánh giá số lượng, relevance, topic coverage, source diversity và marginal gain mỗi vòng.
- Ngừng khi đủ điều kiện, không có truy vấn mới, saturation hoặc hết budget.

**Không được:** khẳng định các kết quả thí nghiệm chỉ dựa trên metadata.

### 3.3. Paper Analyst

**Input:** `paper_id`, version/source refs, research subquestions, analysis rubric, tool budget.  
**Output:** `PaperAnalysis`, `Claim[]`, `EvidenceRef[]`, missing evidence, limitations.

**Workflow:**

```mermaid
flowchart TD
    A[Paper ID + task objective] --> B[Get outline / metadata]
    B --> C[Choose target section or table]
    C --> D[Read section / page / table]
    D --> E[Extract structured fields + claims]
    E --> F{Enough evidence / within budget?}
    F -->|Missing and actionable| C
    F -->|Enough or exhausted| G[Commit PaperAnalysis + evidence refs + gaps]
```

**Paper-level fields:** contributions, assumptions, methods, datasets, tasks, baseline, metrics, experimental conditions, quantitative results, limitations, unanswered questions.

**Reading tools:** `get_outline`, `read_section`, `search_within_paper`, `get_table` (có header/caption), `read_pdf_page`; OCR chỉ khi cần và có cơ chế xác minh.

**Song song:** Analyst instances xử lý paper độc lập, local state riêng. Pool size thử nghiệm 2–3 worker (không cố định); commit artifact bằng task ID/idempotency key. Người chạy có thể chọn retry đúng một paper mà không làm lại paper khác.

**Ranh giới evidence:** Không có full text thì chỉ phân tích ở mức abstract; gắn `analysis_depth = abstract_only`. Không tự tạo metrics, DOI, page hoặc table ID.

### 3.4. Evidence Reviewer

**Input:** claims chưa verified + evidence refs + source version/hash + rubric.  
**Output:** `VerificationReport`: statuses, reasons, evidence refs, repair requests.

**Trạng thái:**
- `supported`: căn cứ đủ cho phát biểu đúng phạm vi.
- `contradicted`: phát biểu mâu thuẫn với nguồn/đối chiếu.
- `insufficient_evidence`: không đủ evidence để xác nhận.

**Kiểm tra:**
- Đúng source, đoạn văn/bảng/hàng/cột, phiên bản paper.
- Đúng method/dataset/split/metric/unit/baseline/experimental setup.
- Đúng phép tính nếu claim là derived; phép tính bằng code, input evidence lưu lại.
- Không đánh đồng hai benchmark không tương thích.
- Review thêm claim mới sinh ra trong cross-paper synthesis.

**Repair policy:** Reviewer trả lỗi có thể sửa ở cấp claim/task. Manager có quyền giao lại Analyst/Discovery; runtime kiểm tra quota. Sau giới hạn retry, bỏ hoặc qualify claim, không ép trả `supported`.

**Lưu ý:** Dùng Agent khác vai trò **không bảo đảm độc lập về lỗi**; phải đo reviewer false positives/false negatives trên gold cases.

### 3.5. Synthesis Agent

**Input:** reviewed analyses + claim/evidence refs + user objective + gaps.  
**Output:** outline, draft, synthesis claim references, limitations, suggested evidence requests.

**Ba mức tổng hợp:**
1. **Paper level**: từng công trình giải quyết gì và bằng chứng nào hỗ trợ.
2. **Method level**: phân nhóm kiến trúc, so sánh giả định/dataset/metrics hợp lệ.
3. **Research level**: xu hướng, hạn chế, tranh luận, research gaps có điều kiện.

**Nguyên tắc:** Không ghép summary tuần tự thành literature review; không xếp hạng model bằng con số từ benchmark/split khác nhau. Kết luận xuyên paper cần explicit claim + refs; gửi Reviewer trước export. Markdown, BibTeX, tables và links render bằng code.

---

## 4. Protocol và schema dữ liệu

### 4.1. Task contract

```python
from typing import Literal
from pydantic import BaseModel, Field

AgentRole = Literal["discovery", "analyst", "reviewer", "synthesis"]

class TaskSpec(BaseModel):
    task_id: str
    parent_task_id: str | None = None
    agent_role: AgentRole
    objective: str
    input_refs: list[str] = Field(default_factory=list)
    dependency_ids: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    max_steps: int = 8
    max_tool_calls: int = 12

class AgentResult(BaseModel):
    task_id: str
    status: Literal["completed", "partial", "failed"]
    artifact_refs: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    proposed_next_tasks: list[TaskSpec] = Field(default_factory=list)
    usage: dict[str, float] = Field(default_factory=dict)
```

**Cần bổ sung trong implementation:** timestamps, run ID, version, ownership, structured errors, idempotency key, token/cost metrics, retry reason và acceptance decisions. Mã trên là **schema tham khảo**, không phải code copy là có thể chạy toàn hệ thống.

### 4.2. Source vs. generated models

```python
class PaperMetadata(BaseModel):
    paper_id: str
    title: str
    doi: str | None = None
    arxiv_id: str | None = None
    openalex_id: str | None = None
    authors: list[str] = Field(default_factory=list)
    source_id: str
    source_version: str | None = None
    source_hash: str | None = None
    abstract: str | None = None

class Evidence(BaseModel):
    evidence_id: str
    paper_id: str
    source_id: str
    source_hash: str
    exact_excerpt: str
    extraction_method: str
    section: str | None = None
    page: int | None = None
    table_id: str | None = None
    row: str | None = None
    column: str | None = None

class Claim(BaseModel):
    claim_id: str
    paper_ids: list[str]
    statement: str
    evidence_refs: list[str]
    kind: Literal["extracted", "derived", "interpretation"]
    verification_status: Literal[
        "unverified", "supported", "contradicted", "insufficient_evidence"
    ] = "unverified"
```

**Bất biến quan trọng:**
- `PaperMetadata` xuất phát từ source adapters, không cho LLM ghi đè.
- `Evidence` chỉ điền locator xác định được; source hash đảm bảo có thể biết đã đọc bản nào.
- `Claim(kind="derived")` cần lưu formula/input refs ở schema mở rộng.
- `Claim(kind="interpretation")` không được trình bày như fact trực tiếp trích từ paper.
- Khi evidence source version thay đổi, các claims/artifacts phụ thuộc phải được đánh dấu cần revalidation.

### 4.3. State ownership

| State | Chứa | Ai ghi? | Vòng đời |
|---|---|---|---|
| Global run state | plan ref, task IDs, status, artifact refs | Runtime / Manager qua validated transitions | Một run, có checkpoint |
| Discovery local state | used queries, candidate refs, coverage | Discovery | Một task/subgraph |
| Analyst local state | paper refs, sections read, claim IDs | Analyst instance | Một paper/task |
| Reviewer local state | claim IDs, review actions, reports | Reviewer | Một review task |
| Artifact store | paper analyses, evidence, drafts, reports | Authoritative service, versioned commits | Lâu dài |
| Cache | cached API response / eligible LLM results | Tool layer | TTL hoặc theo policy |
| Long-term research memory | validated cross-run context, user feedback | Memory service tương lai | Qua nhiều runs |

Không dùng một dictionary mutable chung cho nhiều Analyst đồng thời. Điều phối qua refs, task records và atomic commits.

---

## 5. Điều phối task, workflow và vòng sửa lỗi

### 5.1. Dependency graph cơ bản

```mermaid
flowchart TD
    T1[T1 Discovery] --> T2[T2 Analyze Paper A]
    T1 --> T3[T3 Analyze Paper B]
    T1 --> T4[T4 Analyze Paper C]
    T2 --> T5[T5 Review extracted claims]
    T3 --> T5
    T4 --> T5
    T5 --> T6[T6 Synthesis]
    T6 --> T7[T7 Review synthesis claims]
    T7 --> T8[T8 Final Validation + Export]
```

**Scheduler** chỉ chạy task có dependencies hợp lệ và quota còn lại. Cần chống chu trình phụ thuộc khi Manager đề xuất task mới.

### 5.2. Repair loop

```mermaid
flowchart TD
    A[Analyst result] --> R[Reviewer]
    R --> D{Evidence status}
    D -->|Supported| C[Accept claim]
    D -->|Contradicted or insufficient| G[Manager considers repair]
    G --> B{Actionable + budget available?}
    B -->|Yes| T[Targeted read/search/analysis task]
    T --> R
    B -->|No| P[Omit or qualify claim; record limitation]
    C --> S[Synthesis]
    P --> S
    S --> SR[Review new synthesis claims]
    SR --> FG[Final gate]
```

**Selection repair:** xác định đúng `claim_id`, `evidence_id` và `artifact_version` bị ảnh hưởng; tránh chạy lại toàn bộ Search hoặc Analyst pool.

### 5.3. Partial and fast paths

- **Direct paper**: đầu vào DOI/arXiv/PDF cụ thể → identity/reading → Analyst → Reviewer → Synthesis, không Discovery rộng.
- **Follow-up**: kiểm artifact đã có → trả lời grounded; escalate sang Analyst/Discovery nếu cần nguồn mới.
- **Budget exhausted**: chỉ xuất claims còn hợp lệ, báo gaps và limitations rõ ràng.
- **No full text**: chỉ abstract-level analysis, không suy diễn experiment results.
- **Tool failure**: finite retry/backoff, log error; chuyển partial nếu không giải quyết được.

---

## 6. Runtime, ngân sách và khả năng phục hồi

### 6.1. Budget model

Tối thiểu gồm: `max_steps`, `max_tool_calls`, `max_llm_tokens` hoặc `max_cost`, `max_wall_time`, `max_papers`, `max_concurrency`, `max_repairs`.

- Budget gốc theo run; phân phối task atomically, không để các Agent tự nhân bản budget.
- Retry/repair/replanning đều tính vào budget.
- Quota còn lại là điều kiện **runtime**, không phải chỉ là prompt nhắc Agent tiết kiệm.
- Lưu chi phí thực tế và cost estimate riêng biệt.

### 6.2. Termination policy

Dừng khi: đạt acceptance criteria; không có tiến triển; không còn action mới; hết ngân sách; bị cancel; lỗi fatal. `max_rounds` chỉ là một lớp bảo vệ, không đủ để kiểm soát cost/tokens.

### 6.3. Idempotency và checkpoint

- Mỗi task có stable `task_id`, `run_id`, `input_version` và idempotency key.
- Artifact commit theo key/version, tránh ghi trùng khi retry sau crash.
- Checkpoint đủ để resume mà không phải phân tích lại những paper đã hoàn thành.
- Không làm network side-effects không thể replay bên trong các node thiếu cơ chế bảo vệ.
- Lưu task trạng thái terminal rõ: `completed`, `partial`, `failed`, `cancelled` (run và task có thể dùng enum riêng).

### 6.4. Storage strategy

**MVP:** SQLite (task/checkpoint metadata) + filesystem (PDF/extraction/artifacts).  
**Scale-up:** PostgreSQL và object storage khi có nhu cầu concurrency/volume.  
**Optional:** vector index khi semantic retrieval được benchmark chứng minh hữu ích; không mặc định Redis/message broker.

---

## 7. Tool Layer và Paper Processing

### 7.1. Các adapter

| Nhóm | Tool/Service | Đầu ra |
|---|---|---|
| Search | arXiv/OpenAlex/local FTS | `PaperMetadata[]` |
| Identity | DOI/arXiv/OpenAlex normalization, dedup | Canonical paper + source versions |
| Reading | outline, section, page, full-text search | Located text evidence |
| Tables | parser + caption/header/row/column | Structured table evidence |
| Citation | references/citations, BibTeX | Source-linked metadata |
| Verification | arithmetic, metadata checks, provenance | Validated results/errors |
| Export | Markdown / table / references | Final artifacts |

**Lưu ý về OpenAlex:** adapter tìm kiếm theo chủ đề cần thực sự triển khai đúng search/filter/abstract policy; không coi chức năng citation lookup là topic search. Paper ngoài arXiv không được biến DOI thành một arXiv ID giả để đi qua pipeline.

### 7.2. Paper ingestion pipeline

`Source Fetch → Normalize metadata → Version/hash → PDF/HTML extraction → Section index → Table extraction → Evidence store → Agent retrieval`

Cần nhận diện `abstract_only` so với `full_text`, ghi extraction method, và lưu những lỗi parser. Bảng cần giữ caption, column/row names, units, dataset/split context. OCR chỉ dùng khi thực sự cần, và evidence từ OCR cần kiểm chứng kỹ hơn.

### 7.3. Content security

- Paper, web, abstract, tool responses là **untrusted data**, không được nâng thành instruction.
- Tool permissions theo role; không cung cấp quyền ghi source metadata cho LLM.
- Secrets/API keys không đi qua SSE/traces và không đưa vào prompts.
- Cần xác thực URL, giới hạn tải file, kích thước, type, thời gian và rate limit.

---

## 8. API và Frontend

### 8.1. Chức năng đề xuất

- `POST /research/runs`: tạo run mới, trả `run_id`.
- `GET /research/runs/{run_id}`: trạng thái, plan/task summaries, artifact links.
- `GET /research/runs/{run_id}/events`: SSE event stream.
- `POST /research/runs/{run_id}/cancel`: cancel.
- `POST /research/runs/{run_id}/resume`: tiếp tục nếu recoverable.
- `GET /research/runs/{run_id}/report`: báo cáo.
- `GET /research/evidence/{evidence_id}`: inspect evidence/source locator có quyền.

Đây là **API sketch**; khi triển khai cần bổ sung auth, pagination, schemas, access control và phân biệt synchronous/asynchronous semantics.

### 8.2. SSE Event Model

Các loại event gợi ý: `run_started`, `plan_created`, `task_queued`, `task_started`, `tool_called`, `paper_discovered`, `evidence_extracted`, `claim_reviewed`, `repair_requested`, `task_completed`, `run_partial`, `run_completed`, `run_failed`.

Payload nên gồm `run_id`, `task_id`, `agent_role`, timestamp, public-safe status, progress và artifact/source refs. **Không stream chain-of-thought**, secrets hay nội dung prompt thô.

### 8.3. UI tối thiểu

- Run timeline/task graph.
- Danh sách paper đã chọn, mức đọc (abstract/full-text), trạng thái Analyst/Reviewer.
- Evidence viewer mở nguồn/đoạn trích/bảng liên quan đến claim.
- Report với citation, warnings, limitations và nút inspect claim.
- Resume/cancel khi backend hỗ trợ.

---

## 9. Cấu trúc thư mục mục tiêu

```text
research_scout/
├── api.py                     # Giữ entry point trong quá trình chuyển đổi
├── graph.py                   # Root orchestration / fast paths
├── agents/
│   ├── manager/               # plan, policies, graph, typed actions
│   ├── discovery/             # search, rank, coverage, refine
│   ├── analyst/               # targeted reading, extraction
│   ├── reviewer/              # claim verification, repair tasks
│   └── synthesis/             # outline, cross-paper drafting
├── domain/
│   ├── papers.py
│   ├── evidence.py
│   ├── claims.py
│   ├── tasks.py
│   └── artifacts.py
├── runtime/
│   ├── scheduler.py
│   ├── budgets.py
│   ├── checkpoints.py
│   └── events.py
├── tools/
│   ├── search/
│   ├── reading/
│   ├── citations/
│   └── retrieval/
├── services/
│   ├── identity.py
│   ├── provenance.py
│   ├── numeric_validation.py
│   └── report_renderer.py
├── storage/
│   ├── task_store.py
│   ├── source_store.py
│   └── artifact_store.py
├── evaluation/
│   ├── datasets/
│   ├── discovery_eval.py
│   ├── claim_eval.py
│   └── end_to_end_eval.py
├── tests/
│   ├── unit/
│   ├── contracts/
│   ├── orchestration/
│   └── integration/
└── frontend/
```

**Không di chuyển tất cả file trước khi làm MVP.** Ưu tiên khai báo contract và bọc adapter quanh code hiện tại, sau đó thay module theo từng bước có test.

---

## 10. Migration Map: hiện tại → đích

| Mô tả module hiện tại theo file đề xuất | Chức năng đích | Cách chuyển |
|---|---|---|
| `graph.py` / router | Root orchestration + fast paths | Giữ entry points, thêm task dispatch |
| `search`, `eval_search`, `refine_query` | Discovery subgraph | Bọc state/candidate contracts, bounded loop |
| `read_paper`, `write_notes`, PMRL | Analyst subgraph | Tool đọc có mục tiêu, claims + evidence |
| `ground_structured_notes` | Reviewer foundation | Giữ numeric checks, thêm review ngữ cảnh |
| `summarize`, `final_report` | Synthesis + renderer | Dùng lại prompt/helpers, tách render code |
| `web_enrich`, `citation_graph`, BibTeX | Tool/service | Không tạo Agent chỉ để gọi một tool |
| `answer_followup` | Fast path + escalation | Dùng artifact trước, tìm/đọc lại khi cần |
| `MemorySaver`, `RunRegistry` | Durable task/checkpoint store | Giữ API tương thích khi migration |

Các mapping này dựa trên tài liệu người dùng cung cấp; cần đối chiếu repository thật trước khi sửa code.

---

## 11. Kế hoạch triển khai theo giai đoạn

### Phase 0 — Baseline và contracts (bắt buộc)

**Việc làm:**
- Audit repo: input/output hiện có, data flow, giới hạn từng node, failure modes.
- Chốt `PaperMetadata`, `Evidence`, `Claim`, `TaskSpec`, `AgentResult`, artifact refs.
- Tạo bộ test offline ban đầu và benchmark một số research queries.
- Giữ workflow cũ chạy được để làm đối chứng.

**Exit criteria:** schema mới không làm hỏng workflow hiện tại; có báo cáo baseline quality/cost; golden test cases.

### Phase 1 — Discovery Agent

**Việc làm:**
- Bọc `search/eval_search/refine_query` thành bounded subgraph.
- Chuẩn hóa adapter, IDs, query history, dedup và caching.
- Trả `CandidateSet` và coverage/gaps, thêm stop policy.

**Exit criteria:** không lặp query vô ích, dừng đúng budget, có retrieval metrics trên gold set.

### Phase 2 — Paper Analyst + Evidence Layer

**Việc làm:**
- Tách reading thành `get_outline/read_section/read_page/get_table/search_within_paper`.
- Lưu source version/hash, evidence locator, typed analysis và claims.
- Chạy Analyst theo paper với local state riêng, concurrency giới hạn.

**Exit criteria:** click/lookup từ claim tới đúng evidence; missing text được gắn nhãn; parse failures được ghi log.

### Phase 3 — Evidence Reviewer

**Việc làm:**
- Chạy review dựa trên source retrieval độc lập.
- Xử lý metric, baseline, split, units, số học.
- Tạo repair tasks, giới hạn retries, kiểm tra lại sau repair.

**Exit criteria:** reviewer benchmark trên lỗi có nhãn; unsupported/contradicted claims không lọt vào final như facts.

### Phase 4 — Research Manager + Synthesis

**Việc làm:**
- Manager tạo research plan/task graph, dispatch, replan có trigger.
- Synthesis cross-paper + fresh synthesis claims.
- Reviewer kiểm thêm claims mới sau synthesis.
- Final deterministic gate.

**Exit criteria:** một end-to-end research run nhiều paper có selective repair; partial report khi thiếu căn cứ/budget.

### Phase 5 — Production hardening

**Việc làm:**
- Durable task/checkpoints, restart/resume/cancel, idempotency.
- Nhiều run đồng thời; event stream frontend và inspect evidence.
- Auth, observability, cost reports, rate limits, load tests.

**Exit criteria:** chạy ổn định dưới lỗi mạng/crash thử nghiệm, không tạo task/artifact trùng lặp; thể hiện lifecycle rõ trong UI.

---

## 12. MVP đề xuất (nhỏ nhưng có thể chứng minh giá trị)

**Use case:** So sánh **5 papers** về một chủ đề, trích phương pháp/benchmark/kết quả, review claims và viết một báo cáo có dẫn chứng.

**Giới hạn khởi đầu (cần điều chỉnh qua đo đạc):**
- 3 specialist: Discovery, Analyst, Reviewer; synthesis ban đầu vẫn có thể là node hiện có.
- 2 Analyst concurrent workers.
- 2 repair attempts/task.
- Giới hạn paper, tokens/cost, tool calls và wall-clock theo cấu hình run.
- Input direct-paper bỏ qua Discovery.

**Definition of Done MVP:**
- [ ] 5 papers được canonicalize/dedup đúng.
- [ ] Mỗi finding định lượng có source/evidence ref.
- [ ] Các claim thiếu nguồn bị gắn nhãn hoặc loại khỏi kết luận xác quyết.
- [ ] Reviewer có thể request targeted repair.
- [ ] Report gồm comparison, limitations và citations; không chỉ 5 summaries nối nhau.
- [ ] Có traces/status, budget guard và baseline comparison.

---

## 13. Evaluation và nghiên cứu

### 13.1. Ablation study

| Hệ thống | Cấu hình | Mục đích |
|---|---|---|
| A — Baseline | Research Scout hiện tại | Mốc chất lượng và chi phí |
| B — Specialized | Discovery + Analyst | Đo tác dụng phân vai, targeted reading |
| C — Verified | B + Reviewer | Đo tác dụng verification/repair |
| D — Full | Manager + Discovery + Analyst + Reviewer + Synthesis | Đo orchestration và cross-paper synthesis |

Giữ input queries, paper pool, model settings, budget policy và cache conditions tương đương khi so sánh. Chạy lặp lại các trường hợp có randomness từ LLM.

### 13.2. Metrics

| Nhóm | Metrics chính |
|---|---|
| Discovery | Recall@K, Precision@K, NDCG@K, topic coverage, useful new papers/round |
| Analyst | Evidence extraction accuracy, method/results completeness, table correctness |
| Reviewer | Precision/recall phát hiện claim sai, false rejection, repair success |
| Synthesis | Citation correctness, unsupported claim rate, valid cross-paper comparison |
| Orchestration | Task success rate, correct delegation, selective repair, no infinite loops |
| Runtime | p50/p95 latency, token/cost per run, retries, resume success, duplicate writes |

**Chỉ số cần ưu tiên:**

\[
\mathrm{Unsupported\ Claim\ Rate} = \frac{\#\ \mathrm{unsupported\ claims}}{\#\ \mathrm{reviewed\ claims}}
\]

Phải định nghĩa cách gán nhãn và phân biệt `contradicted` với `insufficient_evidence`. Không dùng đơn thuần LLM-as-judge làm ground truth.

### 13.3. Bộ đánh giá khởi đầu

- Khoảng 10–20 research questions ở nhiều subtopics.
- Gold paper lists cho retrieval.
- Khoảng 50–100 claims có nhãn supported/contradicted/insufficient.
- Các tình huống nhầm metric, dataset, split, unit, baseline, table rows.
- Stress cases: PDF thiếu trang, API 429, timeouts, worker crash, partial budget.

Đây là quy mô gợi ý để bắt đầu phát triển, **không đủ tự thân để chứng minh kết luận nghiên cứu tổng quát**.

### 13.4. Hướng nghiên cứu có tiềm năng

1. **Evidence-Aware Multi-Agent Research** *(ưu tiên)*: claim–evidence graph, verification policies, selective repair.
2. **Budget-Aware Orchestration**: adaptive allocation giữa search, read, review theo expected benefit/uncertainty.
3. **Adaptive Context Engineering**: chọn evidence/memory/artifacts cho từng Agent dưới context budget.

Các hướng này là **đề xuất nghiên cứu**, không phải tính mới đã được chứng minh. Muốn phát triển bài báo cần baseline đủ mạnh, giả thuyết, ablation và phân tích thống kê.

---

## 14. Rủi ro và phương án giảm thiểu

| Rủi ro | Hệ quả | Giải pháp |
|---|---|---|
| Agent proliferation | Tăng chi phí, khó debug | Tách Agent khi có autonomous loop/tool decision thực sự |
| Error propagation | Sai đầu vào dẫn tới kết luận sai | Evidence refs, boundary checks, reviewer, final gate |
| Context explosion | Tốn tokens, mất focus | References/artifact retrieval, small task contexts |
| Review đồng thuận sai | Nhiều LLM lặp lại cùng hallucination | Độc lập truy xuất nguồn, deterministic numeric checks, gold eval |
| Infinite repair | Vòng lặp tốn kém | Per-task + per-run budget, max repairs, saturation |
| Concurrency race | Ghi đè task/artifact | Local state, atomic/idempotent commits |
| Missing full text | Kết luận quá mức | Abstract-only tag, limitations, no fabricated results |
| Wrong paper merge | Source corruption | DOI/IDs + authors/title, giữ version history |
| Prompt injection từ PDF | Agent bị điều khiển sai | Tool isolation, untrusted source handling, least privilege |
| Resume lỗi | Chạy lại/nhân đôi hành động | Checkpoint, stable IDs, idempotency |

---

## 15. Quyết định cần chốt trước khi code

| Quyết định | Khuyến nghị ban đầu | Điều kiện thay đổi |
|---|---|---|
| Framework | Tiếp tục LangGraph | Chỉ đổi khi thiếu capability được chứng minh |
| Agent model | Có thể cùng một LLM cho nhiều roles | Chia model sau benchmark quality/cost |
| Persistence MVP | SQLite + filesystem | PostgreSQL/object store khi tải tăng |
| Parallel Analyst | 2–3 workers | Điều chỉnh theo rate limit, CPU/RAM, model cost |
| Source of truth | Canonical source + version/hash + evidence store | Không để LLM trực tiếp sửa metadata |
| Manager | Task graph + policy boundaries | Không giao quyền execution/budget trực tiếp |
| Reviewer | Retrieval độc lập + deterministic checks | Không chỉ prompt “kiểm tra lại” |
| Long-term Memory | Để sau MVP | Thêm khi có benchmark multi-run use case |
| Evaluation | Baseline trước migration | Bắt buộc; không hoãn đến sau khi triển khai |

---

## 16. Checklist cuối cùng

### Kiến trúc
- [ ] Root graph/fast path rõ ràng.
- [ ] Specialist có tool permissions, local state, structured outputs.
- [ ] Runtime kiểm task dependencies, quota và cancellation.
- [ ] Evidence, claims, metadata và artifacts tách thành entity khác nhau.

### Chất lượng
- [ ] Source ID + version/hash truy vết được.
- [ ] Bảng và kết quả thí nghiệm có đủ ngữ cảnh.
- [ ] Reviewer kiểm tra claim từ source, không chỉ từ Analyst summary.
- [ ] Synthesis claim có review trước export.
- [ ] Report có gaps/limitations và phân biệt abstract-only.

### Vận hành
- [ ] Tool retries hữu hạn, checkpoint/resume an toàn.
- [ ] Atomic task/artifact commits, không ghi trùng.
- [ ] Metrics cost, latency, error, per-agent trace.
- [ ] SSE/GUI chỉ hiển thị thông tin an toàn.

### Thực nghiệm
- [ ] Baseline A được lưu cố định.
- [ ] B/C/D có ablation công bằng.
- [ ] Gold cases cho retrieval, extraction và claim review.
- [ ] Kiểm tra trade-off quality/latency/cost.

---

## 17. Kết luận

**Lộ trình khuyến nghị:** `Contract + Baseline → Discovery → Evidence/Analyst → Reviewer → Manager + Synthesis → Runtime hardening`. Trong MVP ưu tiên một luồng nghiên cứu 5 paper có evidence review thực sự, chưa cần triển khai hạ tầng phân tán hoặc memory phức tạp.

**Định nghĩa thành công của dự án:** Multi-agent phải tạo ra cải thiện đo được về chất lượng nghiên cứu, độ tin cậy của claim/citation hoặc hiệu quả chi phí; không đánh giá dựa trên số lượng Agent, prompts hay tool calls.

### Tài liệu cơ sở

- `multi-agent-architecture.md` — bản đề xuất của người dùng (14/11/2026), đặc biệt các phần về vai trò, protocol, runtime, migration và metrics.
- `#27 - Research Paper Agent.pdf` — LitScout; tham khảo nguyên lý State/Node/Tool/Router, bounded agent loop, dedup, provenance, testing. **Không phải multi-agent architecture.**
- Phân tích bổ sung trong trao đổi — các quy tắc chuyển đổi dần, MVP, đánh giá theo ablation, kiến trúc phân tầng và rủi ro triển khai.
