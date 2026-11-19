# 10. Hybrid local: kiến trúc đã triển khai và runbook

Cập nhật 2026-11-18. [Mục lục](README.md) · [Bằng chứng kiểm tra](11-validation-results.md).

M3–M6 đã có mã tích hợp cho local single-user; M7 có benchmark runner, CI và
drills offline. **Chưa đạt release gate về chất lượng/hiệu suất trên paper thật.**
Không xem số call giảm trên fixture là chứng nhận chất lượng nghiên cứu tương đương.

## Setup và chạy

Máy phát triển đã kiểm tra Python 3.14, Node 24, Windows/Edge. CI được khai báo cho
Python 3.12/3.14 trên Linux, chưa có kết quả remote CI trong lần bàn giao này.
`requirements-hybrid.txt` pin nhóm runtime/Gemini đã kiểm tra; chưa phải lockfile
toàn bộ transitive dependencies. Môi trường mới vẫn cần cài dependencies.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-hybrid.txt
Copy-Item .env.example .env
# Điền GEMINI_API_KEY vào .env trên máy của bạn; không commit file này.
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Nếu đã có `.env`, sửa file hiện có thay vì chép đè. Với môi trường hiện tại đã cài
dependencies, chỉ cần cấu hình rồi chạy lệnh uvicorn. Mở <http://127.0.0.1:8000>.
Chạy Vite riêng bằng `npm.cmd --prefix frontend run dev` nếu cần hot reload.
CLI `main.py` vẫn dùng graph legacy; lựa chọn engine mới áp dụng cho API server.

```env
GEMINI_API_KEY=replace_locally
DEFAULT_PROVIDER=gemini
DEFAULT_MODEL=gemini-3.1-flash-lite
RESEARCH_ENGINE=hybrid
HYBRID_DIR=data/hybrid
HYBRID_MAX_PAPERS=3
HYBRID_MAX_TOKENS=100000
HYBRID_MAX_ACTIVE=1
HYBRID_DEADLINE_SEC=600
```

Hybrid live gateway hiện chỉ hỗ trợ Gemini; cấu hình provider khác bị từ chối.
OpenAlex cần key riêng; thiếu key/index local được ghi thành tình trạng nguồn không
khả dụng, arXiv vẫn có thể được dùng. Token cap áp dụng theo run và reservation;
chi phí tiền chưa có pricing adapter nên luôn ghi **unknown**, không coi là miễn phí.
Key nằm phía server. `.env`, SQLite, blobs và output thử nghiệm được gitignore.

## Kiến trúc thực tế

```mermaid
flowchart TD
  UI[React: hội thoại, task modes, evidence] --> API[FastAPI + SSE / durable DTO]
  API --> F[HybridGraph: facade cho contract cũ]
  F --> E[HybridEngine: workflow và specialist handlers]
  E --> P[Pure execution policy]
  P --> R[Scheduler: dependency, lease, reserve, commit]
  R --> C[Code executor]
  R --> L[Single LLM executor]
  R --> A[Bounded analyst loop]
  C --> T[Parser / HTML / local FTS / arXiv / OpenAlex]
  L --> G[Gemini gateway]
  A --> G
  A --> T
  R --> S[SQLite schema 3 + content-addressed blobs]
  E --> V[Code final gate + atomic publication]
  V --> S
```

| Thành phần | File chính | Hành vi |
| --- | --- | --- |
| Contracts | `domain/`, `agents/contracts.py` | Metadata tách analysis; source/extraction/evidence/claim/review có identity riêng |
| Reading | `services/reading.py` | Acquire, outline, section/table/page/search; packet bounded và locator thật |
| Discovery | `services/discovery.py` | Protocol chung, precise-ID dedup, history, candidate accumulation, batch score/coverage |
| Năm vai trò | `agents/hybrid.py` | Manager, Discovery, Analyst pool, Reviewer, Synthesis; mỗi vai trò dùng mode phù hợp |
| Thực thi | `runtime/` | Policy, task/attempt, bounded loop, heartbeat, usage, idempotent commit |
| Provider | `services/gemini_gateway.py` | JSON schema, preflight context bound, một request, không automatic tool calling |
| API projection | `services/durable_registry.py`, `services/hybrid_api.py` | Snapshot/event durable, execution DTO, evidence allowlist, cancel/continuation |
| Vận hành | `services/maintenance.py`, `services/process_lock.py` | Exclusive local process, backup/restore, orphan cleanup |

LangGraph legacy vẫn tồn tại. Hybrid dùng task scheduler và SQLite làm authority;
`HybridGraph` chỉ đáp ứng `.stream()`/`.get_state()` cho API cũ. Checkpoint adapter M2
vẫn được test với dependency đã pin; hybrid phục hồi bằng persisted task/result,
acquisition snapshot và input, không bắt buộc chạy LangGraph bên trong mỗi specialist.

## Execution policy và luồng

**Direct paper:** code router → acquire/parse → code SourcePacket → Analyst một
call → numeric/setup checks + semantic Reviewer theo nhóm evidence → code render
→ final gate → publish. Fast path không có Discovery/Manager call. PMRL prompt và
schema được dùng lại, metadata không lấy từ nội dung LLM sinh. Một paper đủ nguồn
thường cần hai model calls; đây là cấu trúc fast path, không phải SLA token/latency.

SourcePacket mặc định tối đa 16.000 ký tự; mỗi section tối đa 5.000, có table setup
và cờ truncation. Reviewer dedup evidence và chia nhóm tối đa bốn claim/nhóm;
gateway còn kiểm budget trước dispatch. PDF raw bytes có SHA-256; khi parser HTML
chỉ cung cấp extracted text thì lưu **extracted_snapshot**, không giả là raw HTML
đầy đủ. Source và parsed representation có hash/version độc lập. PDF pages tối đa
50 trang trong representation hiện tại; OCR chưa hỗ trợ.

**Repair:** section ID đã biết → code đọc thêm → một extraction sửa phần thiếu.
Chỉ mở Analyst loop khi phải chọn hướng đọc; tool allowlist, tối đa ba bước, một
repair theo lineage. Claim không được chấp nhận bị loại khỏi factual report;
original gaps vẫn có thể làm run partial dù có kết quả sửa hữu ích. Semantic
Reviewer là model call độc lập cùng provider, không phải chứng minh toán học.

**Topic:** Manager tạo plan có giới hạn → Discovery bounded search/scoring → pool
Analyst/Reviewer theo paper → Synthesis → review claim tổng hợp mới → publish.
Mỗi paper review ngay khi đọc xong; không chờ toàn pool. Manager có tối đa một
coverage replan; model không tự tạo/chạy task ngoài workflow/runtime. Search lỗi
mạng không bị diễn giải thành relevance gap để tự refine vô hạn. Không có resolver
full-text tùy ý cho DOI ngoài arXiv; metadata/abstract-only được ghi partial.

**Synthesis:** chỉ dùng accepted claims/reviews. Bảng mô tả chỉ hiện khi benchmark,
metric, unit và split đều có và khớp; không tự kết luận hơn/kém từ bảng này. Ranking
khác setup bị loại. Mọi kết luận mới phải qua semantic review với evidence gốc.

**Câu trả lời tổng quan:** extraction phân loại claim theo overview/problem/method/
application/result/limitation. API dựng các mục từ accepted claims; nhiều paper có
card mở sẵn, link nguồn và tổng hợp chung ở đầu. Không dùng claim đầu của paper đầu
làm đại diện cho cả topic; không đưa raw PMRL chưa review ra UI. Cache analysis dùng
version `verified-analysis-v6-canonical-review` cùng schema hash để không dùng lại bản
extraction chỉ có số liệu. [Concept contract](12-concept-explanation.md) yêu cầu
definition, component/role và các bước input/operation/output trước phần paper.
Discovery chấm batch tối đa15 ứng viên/lượt, tối đa60 ứng viên mới/vòng, trong budget
chung; chọn bài có tính đến primary subquestion và lexical redundancy. Đây là heuristic
đa dạng hóa, không bảo đảm mọi trường ứng dụng đều được bao phủ.
Sau thay đổi prompt/presentation, restart backend và tạo run mới; published report
cũ là snapshot bất biến, không được viết lại ngầm.

**Follow-up:** chỉ câu hỏi có tham chiếu rõ như “các bài trên”, “bài thứ hai”,
“reported method” mới được xét reuse → single synthesis + semantic review. Chỉ có
history/report trước đó không đủ để chọn follow-up. Câu hỏi độc lập, yêu cầu paper
mới hoặc chuyển chủ đề đi nhánh topic; không bắt người dùng mở thread mới. Quyết
định reuse/reason lưu ở binding `context-decision:<run>`, public `execution.contextMode`
cho biết `new_research` hoặc `report_followup`. Routing hiện là heuristic bảo thủ:
câu hỏi mơ hồ mặc định tìm mới, có thể tốn thêm một lượt research thay vì dùng sai scope.
Verified analysis cache phụ thuộc objective, source, extraction, model,
temperature và review version; thay source làm downstream stale. Continuation có
run/budget mới và liên kết parent; không làm mất accounting của lượt cũ.

Rich follow-up vẫn hiện toàn bộ `answerSummary.blocks`, card paper và bảng so sánh;
chỉ legacy follow-up không có structured blocks mới dùng QuickAnswer chỉ có text.
Synthesis phân mục overview/theory/applications/comparison/limitations. Khi người
dùng yêu cầu lý thuyết nhưng chưa có theory claim được review, UI nói rõ thiếu nguồn.
Bảng so sánh định tính được dựng bằng code từ accepted claims theo từng paper;
không cần chung benchmark để mô tả, nhưng không được dùng nó để xếp hạng hiệu suất.

## API và SSE

Các endpoint thread/run/report cũ được giữ. Snapshot hybrid có `schemaVersion: 2`
và `execution`; OpenAPI thực tế ở `/openapi.json`, snapshot bàn giao ở
[api-hybrid.openapi.json](api-hybrid.openapi.json). Các endpoint mới:

| Method/path | Kết quả |
| --- | --- |
| `GET /api/runs/{id}/tasks` | domainStatus, tasks(role/kind/status/mode), budget, managerInvocations/managerReasons |
| `POST /api/runs/{id}/cancel` | Fencing domain run; late provider result không publish |
| `POST /api/runs/{id}/resume` | 202, tạo continuation ID mới; running/success trả 409 |
| `GET /api/runs/{id}/claims` | Claim ref, safe statement, verdict, evidence refs |
| `GET /api/runs/{id}/claims/{claim_ref}` | Claim thuộc đúng run/context được phép |
| `GET /api/runs/{id}/evidence/{evidence_ref}` | Source hash, locator, safe excerpt/table; không có local path |

API SSE giữ semantics **authoritative snapshot rồi tail sau snapshot seq**. Client
thay state theo snapshot, không append lại các event đã nằm trong snapshot. SQLite
lưu API snapshot + cursor/event list cùng một transaction binding; domain event
log riêng lưu policy/task transitions. Không phải giao thức exactly-once network
delivery. Client dedup theo sequence và reload không tạo run mới.

Chỉ report có published manifest + accepted artifact mới tải được qua route hybrid;
file draft có tên đúng cũng bị từ chối. Hybrid không phát summary chưa review;
summary hiện tại được phát khi verified report publish. Đây là lựa chọn bảo thủ,
chưa stream verified subsets trước toàn bộ report.

## Recovery, giới hạn và vận hành

Chỉ chạy **một uvicorn process**, bind loopback, không `--workers 2`. Exclusive OS
lock chặn hai owner process mở cùng store. HTTP remote bị chặn ở chế độ local;
đây không phải authentication/authorization cho shared deployment. Không public
qua proxy/tunnel. Shared release còn cần auth, quota, ownership và isolation gates.

Mặc định giữ `HYBRID_MAX_ACTIVE=1`. Scheduler có reservation/concurrency tests,
nhưng chưa đủ multi-run API load evidence để gỡ gate. Deadline chặn dispatch và
commit mới; request HTTP provider đang chạy có thể cần đợi timeout, không hứa hard
interrupt. Khi restart, startup fence attempt của process cũ, giữ unknown reservation
và chạy lại workflow từ immutable input, reuse committed task results. Không đổi
model/prompt/code giữa một lần crash và recovery; upgrade chỉ khi quiescent.

Timeout không có usage giữ reservation unknown; kiểm provider trước khi reconcile
bằng `SQLiteStore.reconcile_unknown(attempt_id, actual_usage)`. Không tự trả quota
về zero. Tiếp tục bằng run mới có thể dùng thêm ngân sách; tổng chi phí tài khoản
provider không được cap xuyên mọi continuation. Theo dõi cap ở provider nếu cần.

Maintenance phải dừng server, kết thúc/cancel run active trước:

```powershell
python -m bench.hybrid_ops backup --root data/hybrid --destination tmp/backup-20261118
python -m bench.hybrid_ops restore --root tmp/backup-20261118 --destination tmp/restored-20261118
python -m bench.hybrid_ops orphans --root data/hybrid
# Sau khi xem dry-run, thêm --apply nếu muốn xóa blob mồ côi quá hạn.
```

Restore yêu cầu thư mục mới, kiểm SQLite integrity + hash blobs. Chạy bản restore
bằng `HYBRID_DIR=tmp/restored-20261118`; thread snapshot cũng có trong DB. Report
Markdown có thể materialize lại từ published manifest khi truy workflow; backup
DB/blobs là nguồn authoritative, không phụ thuộc bản Markdown export.
Retention mặc định giữ mọi artifact/event còn tham chiếu; cleanup chỉ xóa orphan
blob quá 24h, không prune run/claim đang được report dùng. Backup `.env` riêng bằng
cách bảo mật phù hợp; lệnh backup không copy credentials.

Migration tự nâng schema 1 → 2(bindings) → 3(worker fencing). Backup trước khi nâng.
Rollback engine: chờ run xong/cancel, dừng server, đặt `RESEARCH_ENGINE=legacy`,
restart để **run mới** dùng legacy. Không downgrade DB schema bằng code cũ; phục
hồi backup vào directory mới khi rollback schema. Giữ dữ liệu hybrid để kiểm tra
report cũ. Chỉ rollback flag không tự phục hồi feature của runtime mới.

## Kiểm tra và rollout

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
python -m pytest -q
python -m bench.check_docs
python -m bench.hybrid_compare --out tmp/comparison --runs 5
npm.cmd --prefix frontend run build
npm.cmd --prefix frontend run test:e2e
# Opt-in: có phí, dùng Gemini thật trên synthetic fixture, không đo retrieval.
python -m bench.live_hybrid --out tmp/live-smoke --max-tokens 40000
```

Windows nếu Playwright quản lý uvicorn cleanup lâu: tự chạy
`python -m uvicorn bench.fixture_server:app --host 127.0.0.1 --port 8018`, đặt
`PLAYWRIGHT_EXTERNAL_SERVER=1`, chạy test rồi dừng server fixture. Linux CI cài
Chromium bằng Playwright. Fixture server chỉ dành test, không được dùng làm app thật.

Rollout đề xuất: fixture offline → bounded provider smoke → canary direct paper
thật → topic/follow-up holdout có nguồn gold → local release. Hiện mới đạt hai bước
đầu và integration UI. Chưa chốt SLA, quality margin hay profile “tối ưu”. Các mục
chưa đạt được ghi riêng trong [11](11-validation-results.md).
