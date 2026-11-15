# 03. State, task, evidence và storage contracts

[Mục lục](README.md) | [Policy](02-execution-policy.md) | [Runtime](05-runtime-api-ui.md)

Các schema dưới đây là contract mục tiêu; phần M1 đã có trong `domain/` và `storage/`,
không thay trực tiếp các class legacy trong `state.py`. Chi tiết phạm vi thực tế ở
[09](09-m1-m2-implementation.md). ID do runtime/store cấp, không lấy ID mới do LLM bịa.

## 1. Global và local state

| State | Trường tối thiểu | Writer |
| --- | --- | --- |
| Run | run_id, thread_id, owner_scope, query, intent, profile, plan_ref, task_refs, artifact_refs, status, budget_ledger_ref, policy_version | Runtime |
| Discovery local | task_id, query history theo nguồn, candidate refs, scores, coverage, round/no-progress | Discovery executor |
| Analyst local | task_id, paper/source version, question, sections/tables read, claim/evidence refs, gaps | Analyst executor |
| Reviewer local | task_id, claim versions, evidence refs, validation checks, verdicts, missing context | Reviewer executor |
| Synthesis local | task_id, analysis/review refs, outline, draft version, new/changed claim refs | Synthesis executor |
| Manager local | task_id, plan version, result summaries, gap list, proposed plan patch | Manager executor |

Budget trong global state chỉ là projection; ledger là nguồn có thẩm quyền. Local
state ghi theo task attempt/checkpoint, không cho agent khác sửa. Global state
không chứa toàn bộ extracted text hoặc transcript hội thoại nội bộ giữa các agent.

## 2. TaskSpec và TaskResult

| TaskSpec field | Ý nghĩa |
| --- | --- |
| task_id, run_id, parent_task_id | Định danh và quan hệ task |
| role, task_kind, objective | Vai trò, handler family và mục tiêu cụ thể |
| input_refs, dependency_ids | Input có version và dependency execution |
| acceptance_criteria | Tiêu chí kiểm được; gồm tiêu chí ngữ nghĩa khi cần |
| scope, allowed_capabilities | Paper, nguồn, loại thao tác được phép |
| limits_ref, policy_version | Budget/profile đã resolved |
| repair_of, claim_lineage_ids | Liên hệ repair, chống reset counter bằng task ID mới |
| idempotency_key, schema_version | Khóa chống commit lặp và version contract |

TaskResult chứa `task_id`, `attempt_id`, `status`, `artifact_refs`, `evidence_refs`,
`structured_summary`, `gaps`, `proposed_tasks`, `usage`, `error` và `schema_version`.
Status result: completed/partial/failed/cancelled. Completed về execution chưa đủ
để publish: acceptance và review quality được kiểm riêng.

Gap có `code`, `affected_refs`, `required_evidence`, `severity`, `suggested_action`.
Free text chỉ giải thích; policy dispatch dựa vào code và refs đã validate.

### Ví dụ task sửa cụ thể

```json
{
  "task_id": "repair-002",
  "run_id": "run-001",
  "parent_task_id": "review-001",
  "role": "analyst",
  "task_kind": "retrieve_known_table",
  "objective": "Lấy Table 3 kèm caption, header và điều kiện đánh giá",
  "input_refs": ["source:paper-a:v1", "claim:17:v1"],
  "dependency_ids": ["review-001"],
  "acceptance_criteria": ["SOURCE_VERSION_MATCH", "TABLE_CONTEXT_PRESENT"],
  "repair_of": "analysis-001",
  "claim_lineage_ids": ["claim:17"]
}
```

Đây là payload rút gọn, runtime bổ sung scope/limits/idempotency trước khi commit.

## 3. Metadata và paper identity

`PaperMetadata`: internal paper_id; external IDs (arXiv/DOI/OpenAlex); title,
authors, dates, abstract, URLs; field-level provenance và missing/conflict markers.
Mỗi observation metadata là dữ liệu nguồn; LLM chỉ đề xuất match hoặc cảnh báo.

Identity service chuẩn hóa DOI/ID, dùng match chính xác trước. Title/author là tín
hiệu bổ sung; match mơ hồ không tự gộp. Lưu quan hệ preprint/published/revision thay
vì xóa phiên bản. Trường API thiếu giữ null; label UI không được giả thành title nguồn.

`SourceDocument`: source_id, paper_id, source_type, source_url hoặc private blob ref,
external_version, content_hash, fetched_at, extractor_version, extraction_quality.
Hash bytes gốc và hash representation đã parse được tách riêng. Locator evidence
phụ thuộc cả source bytes lẫn extraction version. File upload dùng content hash;
không dùng tên file và kích thước như bằng chứng duy nhất cho identity/cache.

## 4. Evidence, Claim và Review

| Entity | Trường tối thiểu |
| --- | --- |
| Evidence | evidence_id, paper_id, source_ref/version/hash, extraction_ref, locator, exact_excerpt hoặc structured_cells, captured_at |
| Claim | claim_id, version, lineage_id, statement, kind, paper_ids, evidence_refs, structured_facts, derived_from, content_hash |
| Review | review_id, claim_ref/version/hash, evidence_refs/hashes, validation_checks, semantic_verdict, rationale, reviewer/prompt/policy versions |

Claim kind: `extracted`, `derived`, `interpretation`. Derived lưu input claim/evidence,
phép tính hoặc quy tắc suy ra. Structured facts cho kết quả thực nghiệm gồm method,
benchmark, metric, unit, split, configuration, baseline và giá trị khi có trong nguồn.

Locator gồm section_id, page, table_id, row, column và offset nếu xác định được.
Không xác định thì null; không cho model đoán. Table evidence giữ caption, header,
footnotes và setup liên quan; excerpt số trần không đủ cho so sánh benchmark.

`semantic_verdict`: `unverified`, `supported`, `contradicted`, `insufficient_evidence`.
`validation_checks` có trạng thái độc lập như `refs_exist`, `excerpt_present`,
`numbers_match`, `arithmetic_valid`. Lỗi tool/schema không tạo verdict supported.
Review được reuse khi mọi dependency còn hiệu lực và scope/rubric phù hợp.

Người đọc UI cần xem được claim -> evidence -> nguồn và giới hạn. Nội dung nguồn
chỉ trả qua DTO có kiểm quyền, không public raw file path, secrets hoặc full PDF text.

## 5. Artifacts và invalidation

Artifact envelope: artifact_id, kind, version, run/owner scope, producer task/attempt,
input_refs, content_hash, schema_version, quality, created_at và payload/blob_ref.
Các loại chính: ResearchPlan, CandidateSet, SourcePacket, PaperAnalysis,
VerificationReport, SynthesisDraft, PublishedReport.

1. Task tạo artifact immutable mới; không sửa payload của version cũ.
2. Runtime validate và commit task result + artifact refs + event nguyên tử.
3. Dependency index lưu `derived_from` giữa source/evidence/claim/review/report.
4. Khi input thay đổi, đánh dấu downstream stale bằng code.
5. Chỉ task chịu ảnh hưởng phải chạy lại; report đã xuất giữ nguyên snapshot lịch sử,
   lần tái xuất tạo version mới và chỉ rõ evidence snapshot được dùng.

Hash giống chưa đủ cho reuse nếu objective, permissions hoặc policy đã thay đổi.
Exact supported claim có thể render từ structured data; text LLM paraphrase mới
được coi là changed claim và phải kiểm lại ngữ nghĩa.

## 6. Storage vật lý v1

| Kho | Nội dung |
| --- | --- |
| SQLite transactional store | runs, plans, tasks, attempts, policy_decisions, budget_ledger, reservations, events, artifact manifests, dependency edges, idempotency keys |
| Checkpoint adapter | Local state và vị trí thực thi có thể phục hồi; version/checkpoint_ref liên kết attempt |
| Filesystem content-addressed store | Raw HTML/PDF, parsed representation, evidence packet, analysis/draft/report payload |
| Cache | API response hoặc generation có key đầy đủ, TTL với dữ liệu dễ thay đổi |

Filesystem write theo temp + atomic rename; manifest chỉ commit sau khi blob đã
hoàn tất. Crash sau blob write trước manifest có thể để blob mồ côi, không tạo result
hợp lệ giả. Cleanup sau retention window và chỉ xóa blob không có ref/active lease.
Checkpoint store và task DB cần recovery reconciliation nếu không chung transaction.

## 7. Lifecycle và memory

Run/task lifecycle do [05](05-runtime-api-ui.md) quản lý. Schema evolution có
`schema_version`, migration idempotent và backup trước nâng cấp. Không đổi format
đã persist mà chỉ sửa Pydantic class rồi kỳ vọng dữ liệu cũ tự hợp lệ.

Long-term memory chưa thuộc v1. Lưu report không có nghĩa model đã có trí nhớ.
Tái sử dụng qua session cần access scope, retrieval, expiry/staleness và source
version validation. Cache, checkpoint và artifact store không thay thế nhau.

## 8. ToolResult và error taxonomy

ToolResult gồm tool/request ID, status (`ok`, `partial`, `not_found`, `error`), data
refs, source provenance, warnings, timing/usage và optional typed error. Empty list
do không có hit khác với API unavailable. Adapter giữ raw provider data private,
normalize thành domain objects trước khi agent dùng.

| Error code family | Cách xử lý mặc định |
| --- | --- |
| TIMEOUT, RATE_LIMIT, UPSTREAM_5XX | Bounded retry/backoff hoặc source fallback |
| INVALID_INPUT, UNSUPPORTED_SOURCE | Sửa input/scope; không retry mù |
| INVALID_OUTPUT_SCHEMA | Attempt retry giới hạn; không chấp nhận payload lỗi |
| SOURCE_INCOMPLETE, MISSING_TABLE_CONTEXT | Retrieval/extraction bổ sung hoặc partial |
| EVIDENCE_MISMATCH, CLAIM_CONTRADICTED | Review/repair theo claim lineage |
| STALE_DEPENDENCY | Invalidate và chạy lại task bị ảnh hưởng |
| BUDGET_EXHAUSTED, DEADLINE_EXCEEDED, CANCELLED | Ngừng dispatch và xử lý terminal theo policy |
| PERMISSION_DENIED | Từ chối; không thử tool khác để vượt scope |

Typed error có retryable flag từ adapter/runtime, private diagnostics và public
summary riêng. Không để LLM tự đánh dấu một lỗi quyền hoặc budget là retryable.
