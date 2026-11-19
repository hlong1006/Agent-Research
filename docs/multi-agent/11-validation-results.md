# 11. Bằng chứng kiểm tra và các gate còn mở

Ngày 2026-11-18. [Runbook/kiến trúc thực tế](10-hybrid-local-v1.md) ·
[Acceptance matrix mục tiêu](07-validation-operations.md).

## Phạm vi kết luận

Đã kiểm tra engine mới bằng source/model fixtures, API/SSE, SQLite, browser và
Gemini thật trên **synthetic supplied-source fixture** và một case kiến trúc trên
**Attention Is All You Need** đã qua extraction/review thành công. Các lượt timeout,
schema400 và canonical-filter failure trước đó được giữ trong artifacts. Chưa đánh giá chất lượng
nghiên cứu trên gold corpus paper thật; chưa có non-inferiority margin đăng ký
trước. Vì vậy trạng thái release M7 là **NOT_ESTABLISHED**.

Không có tuyên bố tiết kiệm tiền hay SLA. Provider usage có số token tổng;
currency cost chưa biết. Offline fixture token là đơn vị giả lập, không đổi ra tiền.

## Kiểm tra tự động

Hiện tại: **374 backend tests đạt** (32,22s), frontend build đạt, **3 browser tests
đạt** (20,6s). Có một deprecation warning từ Google SDK trên Python3.14. Test mới
bao phủ title aliases, metadata id/title/version, resolver khi query API hỏng,
JSON transport giữ domain limits, technical-error presentation và canonical scope review.

Browser kiểm trong cùng thread: Transformer → lý thuyết/paper ứng dụng → multi-agent
→ so sánh các bài trên → reload. Kiểm phần định nghĩa, tên/vai trò và các bước xử
lý có nội dung trước bibliography, thay bộ paper khi đổi topic, rich follow-up giữ
sections/comparison. Tests backend chặn facet label rỗng, variant bị nâng thành
general, và popularity/benchmark thay thế explanation. Xem
[12 - Concept contract](12-concept-explanation.md).

[13 - Foundation/Gemini](13-foundation-resolution.md) ghi root causes và proof live:
paper gốc, status success, ba required facets đủ,3 model calls/11823 tokens/17,04s,
không task error hoặc unknown reservation. Chỉ là single-source check trên nguồn
đã cache, không đại diện gold-set/full multi-paper retrieval benchmark.

Các mốc trước (328/334/348 tests) được giữ trong manifests lịch sử; không dùng số
đo live trước thay đổi prompt/contracts làm bằng chứng cho code hiện tại.

| Nhóm | Bằng chứng trong repository |
| --- | --- |
| Domain/version/evidence | `tests/test_domain_storage.py` |
| Policy/executors/budget/lease | `tests/test_runtime_policy.py`, `test_runtime_execution.py`, `test_runtime_checkpoints.py` |
| Direct/topic/follow-up/review/cache | `tests/test_hybrid_research.py` |
| Concept, roles/steps, scope và foundation selection | `tests/test_concept_explanation.py` |
| Discovery adapters/history/dedup | `tests/test_hybrid_discovery.py` |
| API/SSE/reopen/cancel/continuation/scoping | `tests/test_hybrid_api.py` và các contract API legacy |
| Backup/restore/cleanup/process lock | `tests/test_hybrid_operations.py` |
| Gemini bounded request/accounting/errors | `tests/test_gemini_gateway.py` |
| Ablation runner | `tests/test_hybrid_benchmark.py` |
| UI evidence, reload, mobile | `frontend/e2e/hybrid.spec.ts` |

Các manifests ở `bench/results/hybrid/2026-11-18/`; `concept-regression.json` là
kết quả mới nhất, `validation.json` ghi mốc bàn giao đầu tiên. CI workflow được thêm nhưng chưa
chạy remote; không xem cấu hình workflow là một lần CI pass.

Hai lỗi test legacy được sửa ở fixture: PMRL cache-hit mock khởi tạo provider;
test baseline reconstruct các note từ đúng PMRL text trong frozen report vào temp
copy. Không phục hồi/đổi bản archive baseline gốc và không tuyên bố tái tạo benchmark
951s trước đây. Bản archive đó vẫn thiếu cache nguồn ban đầu.

## Acceptance matrix as-built

PASS dưới đây là fixture/integration được test, không phải bảo đảm mọi output LLM.

| ID | Trạng thái | Bằng chứng / giới hạn |
| --- | --- | --- |
| P01 | PASS | Code không có model handle; policy decision table |
| P02 | PASS | Direct path hai model calls, gateway một request/call; JSON schema |
| P03 | PASS | Known section repair chạy code trước; không Analyst loop vô cớ |
| P04 | PASS offline | Candidate history/dedup/coverage; bounded rounds/replan |
| P05 | PASS offline | Network failure không refine relevance; error/fallback có nhãn |
| Q01/Q02 | PASS offline | Wrong benchmark/baseline bị code gate chặn dù fake reviewer đồng ý; numeric token khớp chính xác |
| Q03 | PASS | Abstract-only trả partial, không fabricated findings |
| Q04 | PASS | New synthesis claims link evidence, review trước publication |
| Q05 | PASS | Unsupported claims bị loại, giới hạn sửa theo budget/lineage |
| Q06 | PASS | Source/hash đổi invalidates cached accepted analysis/downstream |
| R01 | PASS | Runtime reservation race và provider slot tests |
| R02 | PASS offline | Commit fencing và blob orphan retention; chưa có OS kill ở mọi instruction boundary |
| R03 | PASS integration | Durable committed result/publication; reopen API snapshot/cursor; subprocess thoát86 giữa extraction/review rồi startup resume chỉ gọi lại review |
| R04 | PASS | Lease-expiry late commit bị fence |
| R05 | PASS | Cancel trong model call, late result không publish; continuation mới |
| R06 | PASS runtime | Lineage/no-progress bounds; chưa có corpus live repair dài |
| U01 | PASS | Snapshot/reopen và browser reload; chưa soak test mạng chập chờn dài |
| U02 | PASS | Direct/follow-up bypass; follow-up vẫn review câu trả lời mới |
| S01 | PASS fixture | DTO mask/path allowlist; evidence table/locator cũng sanitize |
| S02 | PASS scope | Tool allowlist/executor guards; không phải prompt-injection certification live |
| S03 | OUT OF SCOPE local | HTTP remote bị chặn; chưa có shared ownership/auth implementation |

M4 retrieval **gold-set quality gate còn mở**: chưa có gold paper labels thật dưới
cùng budget. M5 selective rerun được xây trên dependency/cache/repair lineage, chưa
được đo trên corpus mâu thuẫn học thuật thật. M6 vẫn giữ active-run gate mặc định1;
multi-run API load, shared-user isolation và distributed worker không được release.

## Số đo exploratory

Artifacts JSON đã sanitize trong `bench/results/hybrid/2026-11-18/`:

- `offline-comparison.json`: năm lượt mỗi strategy, cold isolated store cùng source
  synthetic. Legacy dùng graph thật với acquisition/enrichment injected fixture;
  fixed gọi thêm các vai trò không cần thiết; hybrid direct bypass. LLM calls mỗi
  lượt: legacy3, fixed6, hybrid2. Usage30/call là **giả lập**. Legacy degraded vì
  các enrichment bị loại khỏi scope; finding kiểm tra vẫn có. Không so latency
  fixture để kết luận tốc độ provider hoặc chất lượng tương đương.
- `gemini-smoke.json`: smoke Gemini thật, hai calls, 3270 tokens, 14,595 giây,
  một claim verified, không còn reservation. Đây là bản trước reviewer batching
  cuối lượt triển khai; không gắn số này với binary/revision release mới.
- `gemini-comparison.json`: live interleaved comparison đã yêu cầu5 lượt/strategy,
  thực tế chỉ có5 rows tổng. Legacy1:4664 tokens/3 calls/8,216s; fixed thành công1:
  5406/6/9,862s; hybrid2:3273 và3268 tokens, mỗi lượt2 calls/5,812 và6,161s.
  Fixed lượt2 timeout khoảng59,825s, thiếu finding, **0 known tokens không phải
  zero cost**; reservation30000 tokens chưa biết usage. Dừng toàn experiment sau
  unknown usage. Failure được giữ trong manifest, không tính như thành công.

Live comparison còn thiếu10/15 rows dự kiến; không đủ n5. Các lượt đó dùng engine
trước reviewer batching/DAG final task, được ghi rõ revision scope trong manifest.
Không loại failure để quảng bá hybrid nhanh hơn, không suy ra p95 hay quality margin.

## Drills và checklist bàn giao

| Việc | Trạng thái |
| --- | --- |
| Backup/restore giữ published report và blobs | Test đạt trên temporary store |
| Orphan cleanup giữ referenced blobs, dry-run trước delete | Test đạt |
| Process lock và late-result fencing | Test đạt |
| Legacy contract vẫn chạy sau thêm facade | Full suite kiểm tra |
| Rollback flag/schema thực tế trên deployment | Test rollback legacy vẫn tải published report đạt; chưa staged deployment drill |
| Frontend gửi paper, evidence table, reload, mobile | Browser fixture test đạt |
| Gemini authentication + bounded structured extraction/review | Smoke thật đạt |
| Real arXiv/DOI corpus retrieval + human gold labels | Còn mở |
| Semantic/adversarial live acceptance, quality margin | Còn mở |
| Complete interleaved benchmark cùng budget | Còn mở sau provider timeout |
| Chốt profile tối ưu và local release sign-off | Chưa đủ bằng chứng |

Bước tiếp theo để đóng M7: khóa source snapshots và gold labels; preregister margins;
chạy direct/topic/table-heavy/abstract/failure/follow-up trên ba strategies cùng
budget, giữ mọi lỗi và unknown usage; đánh giá false acceptance/citation/setup;
hiệu chuẩn policy trên development set rồi đo holdout. Chỉ sau khi đạt quality gate
mới kết luận lợi ích token/latency và chuyển rollout khỏi thử nghiệm local.
