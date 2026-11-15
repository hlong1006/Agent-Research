# 05. Runtime, recovery, API và UI

[Mục lục](README.md) | [Policy](02-execution-policy.md) | [Data](03-data-contracts.md)

## 1. Trách nhiệm runtime

Scheduler dispatch task đã đủ dependency. Policy chọn executor. Budget ledger cấp
reservation. Executor trả result. Acceptance service kiểm chất lượng rồi commit
artifact/result/event. Manager chỉ tham gia khi cần quyết định chuyên môn.

Không xây thêm một distributed scheduler song song với LangGraph trong MVP. Root
graph dùng task services làm nguồn quản lý task; subgraph giữ local loop/checkpoint.
Task store là nguồn có thẩm quyền về ownership/attempt/commit, graph checkpoint là
vị trí tiếp tục tính toán. Reconciliation xử lý khác biệt sau crash.

## 2. Lifecycle

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> ready: dependencies accepted
    ready --> running: lease and reservation acquired
    running --> completed: validated commit
    running --> partial: useful accepted subset
    running --> failed: unrecoverable or attempts exhausted
    running --> retry_wait: retryable technical failure
    retry_wait --> ready: bounded backoff
    pending --> cancelled
    ready --> cancelled
    retry_wait --> cancelled
    running --> cancelled: cooperative stop
```

Runtime thêm `blocked` khi dependency không đáp ứng; không để task chờ vô hạn khi
dependency failed. Partial dependency chỉ cho downstream chạy nếu criteria của task
đó cho phép dùng subset. Retry tạo attempt mới; task hoàn tất không quay về running.
Repair tạo task mới có parent/lineage, không reset repair budget.

Run status: pending/running/completed/partial/failed/cancelled. Chỉ completed khi
mọi acceptance bắt buộc và final gate đạt; partial khi có report hữu ích nhưng còn
gap đã công bố. Cancel không tự tạo completed report từ draft chưa kiểm.

## 3. Dispatch và commit

1. Transaction kiểm run status, dependencies, idempotency và lease.
2. Policy ghi decision; ledger reserve giới hạn attempt, claim lease có expiry.
3. Executor đọc snapshot input có version, chạy ngoài transaction dài.
4. Heartbeat cập nhật lease; cancellation được kiểm trước mỗi external call.
5. Validate output, evidence refs và quality; ghi payload blob hoàn chỉnh.
6. Transaction compare lease owner/attempt/version; commit result, artifact manifest,
   budget reconciliation và event/outbox. Attempt cũ không được ghi đè attempt mới.
7. Materialize snapshot và schedule dependency ready; phát event đã commit.

External API có thể đã được gọi dù app crash trước commit. Bảo đảm idempotent
artifact/result commit, không tuyên bố exactly-once cho external request. Persist
request fingerprint và kết quả sớm để giảm gọi lặp; không reuse output không đủ refs.

## 4. Budget, quota và concurrency

Ledger tách `spent`, `reserved`, `remaining`, theo token/currency/tool requests và
deadline. Mọi attempt gồm retry/repair đều có entry. Reserve atomically trước call,
reconcile sau usage thực tế; task khác không được tiêu phần đang reserved.

LLM adapter phải đặt output cap nếu provider hỗ trợ và kiểm context trước request.
Nếu không có upper bound đáng tin hoặc usage chưa biết, đánh dấu unknown và giữ
reservation bảo thủ cho tới reconciliation; strict cost mode từ chối call không
thể bound. Không giải phóng reservation chỉ vì client timeout khi provider có thể
vẫn xử lý. Giá provider không hard-code vào tài liệu; version pricing config khi dùng.

Pool riêng cho network reading, LLM và background enrichment, có global per-provider
cap tránh nhân concurrency qua nested pools. Rate limiter theo source được tái sử
dụng. Tăng concurrency dựa trên benchmark quota/429, không dựa vào số paper.

## 5. Recovery, cancel và resume

- Startup tìm lease expired/running attempts, xác định output đã commit hay chưa.
- Có result commit hợp lệ: mark/rebuild projection, không chạy lại generation.
- Chưa commit: retry theo idempotency/checkpoint; tính cả khả năng call cũ đã tiêu phí.
- Cancel: ghi cancel_requested, ngừng dispatch, kiểm tra giữa các bước; external
  call đang chạy có thể không hủy được ngay. Late result không được publish vào run
  cancelled, usage vẫn được ghi nếu nhận được.
- Resume cancelled/partial tạo continuation run có parent_run_id, reuse artifact
  hợp lệ và resolved budget mới. Không reset lịch sử hay mở lại run terminal.
- Recovery sau crash tiếp tục cùng run, không đồng nhất với user resume terminal run.

## 6. API migration

Giữ `/api/threads`, `/api/runs`, snapshot/events và report download trong giai đoạn
đầu. `api.py` vẫn là entry point, dần tách DTO/projection khỏi scheduler.

| Đề xuất mới, chưa có | Mục đích |
| --- | --- |
| `GET /api/runs/{run_id}/tasks` | Task list và execution decision công khai |
| `POST /api/runs/{run_id}/cancel` | Yêu cầu hủy idempotent, trả snapshot trạng thái |
| `POST /api/runs/{run_id}/resume` | Tạo continuation, response có run mới |
| `GET /api/runs/{run_id}/claims/{claim_id}` | Claim version, verdict, evidence refs |
| `GET /api/runs/{run_id}/evidence/{evidence_id}` | Evidence DTO có kiểm scope |

POST tạo run nhận thêm profile và optional budget override đã giới hạn phía server;
client không được tự đặt capabilities hoặc bỏ review. Multipart cũ vẫn hoạt động
qua adapter. Run snapshot có `schemaVersion` và `execution` v2, giữ các field cũ.

| Domain status | Legacy projection |
| --- | --- |
| pending/running | running |
| completed | success |
| partial | degraded |
| failed | error |
| cancelled | error kèm cancellation reason cho client cũ |

Client v2 đọc domain status trực tiếp. Event terminal của client cũ dùng contract
thực tế đã kiểm trong tests: completed/partial phát `run.completed`, failed/cancelled
phát `run.failed`; payload v2 giữ distinction. Không đổi event cũ trước khi kiểm
`frontend/src/lib/run.ts`, `types.ts` và contract tests.

## 7. SSE và public events

Event envelope gồm schemaVersion, runId, seq, type, taskId, role, executionMode,
status, summary, artifactRefs, measuredUsage, timestamp. Redaction/allowlist theo DTO.

Event mới: task.queued, task.started, task.completed, task.failed, policy.selected,
review.completed, repair.requested, budget.updated. Các event này được thêm cùng
event cũ; frontend cũ được phép bỏ qua type chưa biết.

Seq tăng nguyên tử theo run, event bền vững trước khi phát. SSE reconnect nhận
authoritative snapshot tại seq S, sau đó chỉ event > S; snapshot và cursor phải
đồng bộ, không làm mất event do đọc hai thời điểm khác nhau. Heartbeat không tăng
seq nghiệp vụ. Event retention hết hạn thì reconnect rebuild từ snapshot.

## 8. UI cần hoàn thiện

- Thread ID lưu phù hợp và tải lại history qua API sau reload.
- Run view hiển thị task/role, mode và lý do ngắn, thời gian đo thật, usage đã biết.
- Không gắn chữ “agent đang suy nghĩ” cho code task; không hiển thị prompt nội bộ.
- Evidence panel mở claim, excerpt/table context, nguồn/version và review limitations.
- Hiển thị partial/cancelled/failed khác nhau, cho phép continuation khi phù hợp.
- Report download chỉ bật khi published artifact đã qua final gate; preview có nhãn.
- Chi phí unknown phải hiển thị chưa xác định, không mặc định 0. Progress theo task
  và stage, khi replan đổi mẫu số phải giải thích, không tạo phần trăm chính xác giả.

## 9. Final gate

Gate bằng code kiểm schema, source scope/version, refs, dependency freshness,
required semantic review, absence of contradicted factual claims, disclosure của
gaps và report manifest. Không tự suy ra scientific correctness từ schema/provenance.

Report hữu ích có thể partial dù các claim được giữ đều supported: gap về coverage
khác với claim sai. Claim thiếu evidence chỉ được nêu như unresolved question/hạn
chế, không trình bày như kết quả thực nghiệm đã đúng. Gate fail repair theo policy,
hết khả năng sửa thì partial hợp lệ hoặc failed; không cho Manager override.
