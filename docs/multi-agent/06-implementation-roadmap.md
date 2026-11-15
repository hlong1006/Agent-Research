# 06. Lộ trình hoàn thiện

[Mục lục](README.md) | [Release gates](07-validation-operations.md)

Mỗi milestone gồm PR nhỏ có thể review, có artifact nghiệm thu. M1/M2 đã có nghiệm
thu targeted offline; các milestone khác **chưa nghiệm thu**. Không ước lượng thời gian cố định khi
chưa đo baseline và chưa chốt provider/quota. Không đổi toàn repo sang layout mới
trước khi có một lát cắt end-to-end hoạt động.

> Cập nhật 2026-11-16: M1/M2 đã có implementation độc lập và targeted offline
> coverage, mô tả ở [09](09-m1-m2-implementation.md). M0 và nghiệm thu end-to-end
> toàn ứng dụng vẫn chưa hoàn tất. Checklist M1/M2 dưới đây phản ánh phạm vi scaffold.

```text
M0 baseline -> M1 contracts -> M2 runtime/policy -> M3 direct-paper vertical slice
            -> M4 Discovery -> M5 Manager/Synthesis integration -> M6 product/recovery
            -> M7 evaluation and release
```

## M0. Baseline và môi trường tái lập

**Việc làm**

- [ ] Tạo branch/checkpoint Git cho mã hiện tại; kiểm trạng thái user changes.
- [ ] Chốt Python/Node hỗ trợ, dependency versions và installation procedure tái lập.
- [ ] Chạy lại backend tests; sửa test PMRL để fake provider thật sự offline.
- [ ] Khôi phục hoặc tái tạo baseline artifact cache có nguồn gốc; không skip test để xanh giả.
- [ ] Cài frontend dependencies, chạy build/type checks thực sự trên các project TS.
- [ ] Ghi scenario topic, direct paper, multi-paper, follow-up và source failure.
- [ ] Đo code hiện tại với provider/model/prompt/source/cache manifest rõ ràng.

**File chính:** requirements/lock hoặc pyproject theo packaging được chọn;
`tests/test_nodes.py`, `tests/test_bench_verify.py`, `bench/`, frontend config.

**Gate:** suite offline không gọi mạng/credential, build sạch; baseline chạy lại được
với cùng input. Lưu token/calls/quality/latency, không chỉ một con số tổng thời gian.

## M1. Domain contracts và evidence foundation

- [x] Tạo `domain/tasks.py`, `papers.py`, `evidence.py`, `artifacts.py`, `events.py`.
- [x] Metadata/analysis tách biệt; adapter `PaperItem` giữ tương thích node cũ.
- [x] Source bytes/hash/version và parsed representation có identity riêng.
- [x] Xây storage interfaces và SQLite/filesystem implementation, migration đầu tiên.
- [x] Evidence locator/table context và dependency edges; mark downstream stale.
- [x] ToolResult chung và error taxonomy, không biến lỗi thành empty success.

**Gate:** round-trip persist/restore, version invalidation, wrong-source refs bị chặn,
PDF cùng tên/kích thước khác bytes không reuse nhầm, metadata không bị LLM ghi đè.

## M2. Runtime tối thiểu và execution policy

- [x] Tạo pure `runtime/policy.py`, handler registry, code/single_llm/agent_loop executors.
- [x] Task/attempt state machine, dependency scheduler, lease/idempotent commit.
- [x] Budget ledger reserve/reconcile và giới hạn toàn run/provider.
- [x] PolicyDecision/events lưu bền vững; cancellation/deadline và no-progress guards.
- [x] Tạo deterministic workflow templates cho direct paper/follow-up rõ ràng.
- [x] Chọn/check checkpoint adapter dựa trên dependency version đã pin, qua storage interface.

**Gate:** toàn decision table test bằng fake executors; code task không gọi LLM;
single LLM không mở hidden loop; task success không kích hoạt Manager call; retry
có usage accounting; concurrency không vượt reservation; crash không commit trùng.

## M3. Lát cắt paper trực tiếp có kiểm chứng

- [ ] Bọc parser/HTML tools thành outline/sections/tables/pages retrieval.
- [ ] Chuẩn bị SourcePacket đủ context bằng code, không gửi full paper mặc định.
- [ ] Analyst single extraction tái sử dụng PMRL; tạo claims/evidence refs có version.
- [ ] Reviewer code checks + semantic review theo source group.
- [ ] Repair theo known-gap handler trước; Analyst loop chỉ khi cần chọn hướng đọc.
- [ ] Synthesis single LLM/template + renderer và final gate.
- [ ] Bật đường hybrid bằng config engine phía server cho scenario direct paper.

**Gate:** một paper từ input tới report qua runtime mới; wrong benchmark/baseline
case bị chặn; source thiếu trả partial minh bạch; fast path không gọi Discovery hay
Manager LLM. Contract API/SSE cũ vẫn qua tests.

## M4. Discovery đa nguồn có điều kiện

- [ ] Search protocol chung cho arXiv/local FTS/OpenAlex topic search.
- [ ] Chuẩn hóa abstract, field provenance, identity và version relations.
- [ ] Accumulate candidates, query history, batch scoring và coverage mapping.
- [ ] Tách network errors khỏi relevance gaps; score fallback có nhãn degraded.
- [ ] Discovery bounded loop, stop/no-progress và search budget.
- [ ] Paper ngoài arXiv: metadata/abstract path trước; toàn văn chỉ khi resolver được hỗ trợ.

**Gate:** dùng lại candidate cũ, không query/source lặp vô ích, API hỏng có fallback
đúng, score cache invalidates theo objective. So gold set cùng retrieval budget;
không đánh đồng số lượng lớn hơn với chất lượng tốt hơn.

## M5. Manager và Synthesis đa paper hoàn chỉnh

- [ ] Manager plan/patch contracts, template bypass và trigger chuyên môn.
- [ ] Runtime validate task DAG, scope, budget; không để Manager tự chạy task.
- [ ] Analyst pool và review theo paper, không có global barrier không cần thiết.
- [ ] Cross-paper synthesis theo accepted artifacts; bảng so sánh kiểm setup.
- [ ] Review new/changed synthesis claims, dependency invalidation và selective repair.
- [ ] Giới hạn repair theo lineage và Manager replans theo run; no-progress fingerprint.

**Gate:** full topic research có năm vai trò; bài dễ vẫn dùng fast path; chỉ task
cần thiết chạy lại khi một claim sai; mâu thuẫn không giải được không lan thành kết
luận mạnh. Manager invocation count và reason được đo.

## M6. API, UI và vận hành local

- [ ] Tách API projection/DTO khỏi runtime, bổ sung v2 execution/task fields.
- [ ] Durable event log + snapshot reconnect không mất/trùng event nghiệp vụ.
- [ ] Cancel, crash recovery, continuation/resume theo lifecycle đã định nghĩa.
- [ ] UI khôi phục thread sau reload, task/mode view, evidence panel, partial state.
- [ ] Chỉ cho tải published report; summary sớm dùng verified subset hoặc preview rõ ràng.
- [ ] Backup/restore, retention, orphan blob cleanup, migration và config validation.
- [ ] Kiểm nhiều run có giới hạn trong một process trước khi gỡ single-run gate.

**Gate:** reload/reconnect/restart phục hồi đúng, late result không publish sau
cancel, evidence không lộ path/secret. Local single-user được release riêng; deploy
chia sẻ cần authentication/authorization/quota, kiểm cross-owner isolation.

## M7. Benchmark, rollout và tài liệu bàn giao

- [ ] So legacy, fixed multi-agent và hybrid policy trên cùng scenarios/budget.
- [ ] Hoàn tất quality/adversarial/recovery acceptance matrix ở 07.
- [ ] Chốt profile config sau phép đo; không quảng bá SLA chưa có bằng chứng.
- [ ] Thêm CI offline/build và manual opt-in live bench không lộ key.
- [ ] Cập nhật README setup, architecture-as-built, API schema và vận hành.
- [ ] Chạy backup/restore drill, staged rollout, rollback drill và release checklist.

**Gate:** tất cả invariant bắt buộc đạt; không hồi quy chất lượng vượt margin đã
đăng ký trước; hybrid có lợi ích đo được về chi phí/latency với workload mục tiêu.
Nếu chưa có lợi ích thì điều chỉnh policy, không gọi release tối ưu chỉ vì đã có nhiều agent.

## Chiến lược migration và PR

1. Thêm contracts/adapters và tests, giữ behavior cũ.
2. Thêm executors/policy/store với fake handlers; chưa đổi route production.
3. Thay từng cụm chức năng qua facade; chạy contract test hai engine.
4. Chỉ enable hybrid cho scenario đã đạt gate, giữ manifest `engine_version`.
5. Không đổi engine giữa run đang chạy. Rollback áp dụng new runs; run đang chạy
   tiếp tục bằng version phù hợp hoặc dừng có lý do.

Tên đề xuất: `RESEARCH_ENGINE=legacy|hybrid`, `EXECUTION_POLICY_VERSION=policy-v1`.
Đây là config cần xây, chưa được khai báo trong `.env.example`. Không thêm cờ rời
rạc cho từng agent nếu đã biểu diễn được bằng resolved policy/profile.

## Definition of Done cho dự án local v1

- [ ] M0-M7 có bằng chứng nghiệm thu; direct/topic/follow-up chạy end-to-end.
- [ ] Execution mode chọn bằng policy có reason/version và không tự vượt budget.
- [ ] Cả local state, task result, evidence và report phục hồi/tái truy xuất được.
- [ ] Không xuất claim contradicted hoặc review stale thành factual conclusion.
- [ ] Partial/cancel/failure hiển thị và không giả thành success hoàn chỉnh.
- [ ] Test offline, build, benchmark và runbook tái lập trên máy khác.
- [ ] Người bảo trì lần đầu có thể setup, chạy, điều tra lỗi và rollback theo tài liệu.
