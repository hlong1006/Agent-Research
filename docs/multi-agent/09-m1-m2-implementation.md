# 09. M1/M2 đã triển khai: chạy và kiểm chứng offline

Ngày: 2026-11-16. Phạm vi: domain/evidence foundation và runtime độc lập. Chưa nối
runtime mới vào API/graph production, chưa triển khai research agents của M3-M5.

## Môi trường

Máy hiện tại đã có dependencies cần thiết; lần triển khai này không cài thêm package,
không đọc API key và không gọi provider hoặc mạng để thử agent.

`requirements-runtime.txt` pin bộ phiên bản đã kiểm tương thích. SQLite, hashing,
filesystem và scheduler dùng thư viện chuẩn Python. Adapter LangGraph checkpoint
đã được kiểm với `langgraph==1.2.11`, `langgraph-checkpoint==4.2.0`.

Nếu tạo môi trường mới trên PowerShell, chạy từ repo root:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
.venv\Scripts\python.exe -m pytest -q tests/test_domain_storage.py tests/test_runtime_policy.py tests/test_runtime_execution.py tests/test_runtime_checkpoints.py
.venv\Scripts\python.exe -m bench.runtime_demo --out tmp/runtime-demo
```

Cài dependencies cần registry access. Sau khi đã cài, các lệnh test/demo ở trên
không cần mạng hay API key. Bộ runtime dependency không thay `requirements.txt`
cho toàn ứng dụng cũ. Phiên bản Python đã chạy ở máy này: 3.14.6; chưa tuyên bố đã
kiểm toàn bộ ma trận Python/OS. Máy dùng Python khác cần chạy lại compatibility suite.

## Những gì đã có

| Phần | Mã |
| --- | --- |
| Contracts frozen/extra-forbid | `domain/base.py`, `tasks.py`, `papers.py`, `evidence.py`, `artifacts.py`, `events.py`, `tools.py` |
| Adapter PaperItem | `domain/papers.py`: `from_legacy`, `apply_analysis`; chỉ cập nhật PMRL, không metadata |
| Blob theo SHA-256 | `storage/blobs.py`: atomic publish, kiểm hash khi đọc, chống path traversal |
| SQLite/migration | `storage/sqlite.py`, `storage/migrations/001_initial.sql` |
| Pure policy | `runtime/policy.py`: decision table, guards, reason codes |
| Registry/executors | `runtime/executors.py`: code context không được cấp model, single-call và bounded loop |
| Scheduler/budget | `runtime/scheduler.py`, SQLite reservation/lease/attempt/event transactions |
| Templates | `runtime/templates.py`: direct paper và follow-up, không tự gọi Manager/Discovery |
| Checkpoint | `storage/checkpoints.py`: sync/async LangGraph saver qua SQLite store |
| Demo | `bench/runtime_demo.py`: fake model/tool chạy ba execution mode |

M1 còn sửa `tools/cache_manager.py` và đường chọn key trong `tools/pdf_parser.py`
để local PDF dùng SHA-256 bytes, không dùng tên/kích thước. Local file có tên giống
arXiv ID vẫn được xử lý như local bytes, không bị arXiv metadata key che mất.
Cache key arXiv cũ được giữ để không đổi semantics node legacy. Source versioning
mới chỉ có trong foundation, chưa migrate toàn bộ cache arXiv cũ.

## Demo chứng minh điều gì?

```powershell
python -m bench.runtime_demo --out tmp/runtime-demo
```

Tạo một run, blob fixture và ba task dependency; policy chọn lần lượt `code`,
`single_llm`, `agent_loop`. Fake model/tool trả fixture, SQLite lưu quyết định,
usage, event và task result. Output dự kiến có ba task completed, 3 fake model calls,
1 tool call và không còn reservation. Đây không phải report khoa học đã được review.

Mỗi lần demo tạo run mới; không tự xóa database cũ. Dữ liệu demo ở `tmp/` được
git-ignore. Không dùng demo DB cho report production.

## Contract tích hợp provider sau này

Implement `ModelGateway.generate(request, limit=Resources) -> ModelResponse` và
inject vào Scheduler. Runtime không khởi tạo model mặc định. Live adapter cần:

- Token/pricing bounds trước dispatch, tắt SDK retry ẩn; mỗi request có usage rõ.
- Tuân thủ budget input/output; accounting reasoning không đếm trùng output.
- Credentials lấy phía server, không để trong TaskSpec/artifact/public events.
- Timeout không coi là miễn phí: unknown usage giữ reservation, operator/provider
  reconciliation qua `reconcile_unknown` mới giải phóng.
- `generation_fingerprint` bao gồm model, prompt/schema/extractor/review policy
  liên quan; fingerprint mặc định `offline-v1` chỉ dành scaffold/fake integration.

Tool callable trả ToolResult, không giả lỗi thành empty success. Registered Python
handlers là mã tin cậy, không phải sandbox; code context không cấp model giúp tránh
gọi nhầm, không ngăn một handler độc hại tự import network client. Model action chỉ
được chọn tool qua allowlist và `allowed_capabilities` đã cấu hình phía server.

`Handler.criteria` map acceptance code sang validator. Không đăng ký validator cho
criteria bắt buộc thì task fail acceptance, không bỏ qua âm thầm. Artifact executor
tạo luôn unverified; task completed không phải semantic supported hay report published.

## Coverage nghiệm thu

Suite mới kiểm persist/restore metadata/source/extraction/evidence/claim/review,
invalidation theo source/claim version, wrong-source/hash/excerpt/locator, table
context, immutable artifact và owner scope. Gate PDF đổi bytes cùng tên/kích thước
được kiểm cho cả blob store và local cache legacy.

Runtime tests kiểm decision table bằng fake executors, không gọi model ở code
path, single call không chạy tool, agent allowlist/step/no-progress, acceptance,
retry usage, reservation race với nhiều connection, provider concurrency qua nhiều
run, unknown usage reconciliation, lease expiry/reopen, stale commit fencing,
atomic rollback, cancelled late result và input invalidation khi model đang chạy.
LangGraph thật được invoke/ainvoke, interrupt, mở lại saver và resume mà không
chạy lại node đã hoàn thành.

Kết quả chạy ngày 2026-11-16 trên môi trường nêu trên:

| Kiểm tra | Kết quả |
| --- | --- |
| Test mới M1/M2 trong bốn file test | 63 passed |
| M1/M2 cùng tools, HTML extraction và local-path regression liên quan | 147 passed |
| Toàn bộ suite sau thay đổi | 288 passed, 2 failed legacy, 1 dependency warning |
| Demo ba execution mode | 3 task completed, 3 fake LLM calls, 1 tool call, reservation còn 0 |
| Python syntax, liên kết tài liệu và git diff whitespace | Đạt |

Hai failure toàn suite là `test_real_baseline_verifies_against_itself` (thiếu
`cache/pmrl_3a3159af7c1f48f3.json`) và `test_pmrl_cache_hit_skips_llm_call` (test chưa
fake `get_llm`, dẫn đến thiếu provider key). Các lỗi này đã tồn tại trước M1/M2;
chúng không chứng minh runtime mới cần API key và cũng chưa được che bằng skip.

## Giới hạn và bước tiếp theo

- API hiện tại vẫn dùng legacy RunRegistry/graph; bật runtime production thuộc M3/M6.
- Templates chỉ tạo task plan; research handlers, dependency output binding,
  SourcePacket builders, semantic Reviewer và final publish gate thuộc M3-M5.
- Scheduler `tick()` là pump đồng bộ; caller có thể dispatch `run_task` qua pool.
  Store giới hạn concurrency nguyên tử, chưa có distributed worker daemon.
- Technical retry được đưa về retry_wait, caller điều khiển thời điểm tick/backoff;
  không có polling/sleep vô hạn. Các nguồn live cần backoff theo adapter.
- Deadline/cancel kiểm trước/sau call; không hứa hủy ngay request remote đang chạy.
- Crash có thể khiến remote request lặp; chỉ commit artifact/result idempotent.
- Reservation của attempt timeout/crash giữ unknown cho tới khi reconcile; không
  tự bịa token usage để retry tiếp. Usage provider vượt cap được ghi và fail run.
- Run không tự được đánh dấu completed/published khi hết task; M3 final gate sẽ
  quyết định run/report quality. Không dùng task success làm final research success.
- Checkpoint graph store và task state tách bảng; application root graph phải dùng
  idempotency/task reconciliation khi nối ở M3, không chạy cùng một generation ở
  cả node legacy và runtime.

M0 có hai lỗi legacy đã biết (baseline thiếu PMRL cache, test cache chưa fake
khởi tạo provider). Chúng không được skip hoặc biến thành pass trong thay đổi này;
cần xử lý M0 trước khi tuyên bố toàn bộ ứng dụng đã xanh.
