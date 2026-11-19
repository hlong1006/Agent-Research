# Research Scout: bộ tài liệu triển khai multi-agent

Ngày cập nhật: 2026-11-18. Trạng thái: M1–M6 có implementation tích hợp local;
M7 có tooling và kiểm tra sơ bộ, chưa đạt release gate trên paper thật.

> Bắt đầu ở [10 - Hybrid local đã triển khai](10-hybrid-local-v1.md) để chạy app;
> xem [11 - Kết quả và gate còn mở](11-validation-results.md) để phân biệt test
> đạt với mục tiêu release. Tài liệu 01–08 mô tả kiến trúc mục tiêu; 09 ghi mốc M1/M2.

Mục tiêu là hoàn thiện **Hierarchical Multi-Agent Research System**: Research Manager
điều phối chuyên môn; runtime thực thi task, chọn execution mode, kiểm soát budget,
checkpoint và chất lượng. Một nhiệm vụ rõ ràng được chạy bằng code hoặc một LLM call;
agent loop chỉ được mở khi cần lựa chọn hành động dựa trên kết quả quan sát.

## Thứ tự đọc

| Tài liệu | Trả lời câu hỏi |
| --- | --- |
| [01 - Kiến trúc](01-architecture.md) | Thành phần nào làm gì? Luồng chính và cấu trúc mã đích? |
| [02 - Execution policy](02-execution-policy.md) | Task chạy code, single LLM hay agent loop? Khi nào escalation? |
| [03 - Data contracts](03-data-contracts.md) | State, task, evidence, claim, artifact và memory được lưu thế nào? |
| [04 - Agent contracts](04-agent-contracts.md) | Mỗi vai trò có input, action, output và acceptance criteria gì? |
| [05 - Runtime, API và UI](05-runtime-api-ui.md) | Scheduler, recovery, budget, event và giao diện phối hợp ra sao? |
| [06 - Lộ trình](06-implementation-roadmap.md) | Thứ tự triển khai, file cần thay đổi và gate từng mốc? |
| [07 - Kiểm chứng và vận hành](07-validation-operations.md) | Đo hiệu quả, kiểm chất lượng, rollout và rollback như thế nào? |
| [08 - Quyết định kiến trúc](08-architecture-decisions.md) | Quyết định nào đã chốt và điều kiện nào cho phép thay đổi? |
| [09 - M1/M2 đã triển khai](09-m1-m2-implementation.md) | Chạy offline, inject provider và kiểm nghiệm thu phần đã có? |
| [10 - Hybrid local as-built](10-hybrid-local-v1.md) | Setup Gemini, kiến trúc thực tế, API v2, backup/restore/rollback? |
| [11 - Kết quả kiểm chứng](11-validation-results.md) | Test nào đạt, benchmark đo gì và gate nào còn mở? |
| [12 - Giải thích kiến trúc](12-concept-explanation.md) | Làm sao giải thích khái niệm, thành phần và luồng trước khi liệt kê paper? |
| [13 - Nguồn nền tảng/Gemini](13-foundation-resolution.md) | Vì sao paper gốc từng không được đọc và cách kiểm chứng đường sửa thật? |

Các quy tắc chi tiết có một nơi quản lý: execution mode ở 02, schema ở 03,
trách nhiệm vai trò ở 04, lifecycle ở 05, release gate ở 07. Khi sửa một quy tắc,
cập nhật tài liệu chủ quản rồi kiểm lại các tài liệu dẫn chiếu.

## Phạm vi hoàn thiện

Phiên bản local hoàn thiện phải xử lý được topic search, paper trực tiếp và follow-up;
có năm vai trò chuyên môn, ba execution mode, evidence có version, selective repair,
checkpoint, cancel/resume, report có nguồn và UI khôi phục hội thoại.

Hoàn thiện không đồng nghĩa mọi run phải gọi đủ năm agent. Direct paper được bỏ
Discovery; follow-up đủ nguồn có thể dùng một LLM call; nhiệm vụ thường lệ không gọi
Manager LLM. Tên vai trò biểu thị trách nhiệm, execution mode biểu thị cách thực thi.

Chưa đưa vào v1: tự sinh code để chạy tùy ý, tự động thực nghiệm ML, tải nguồn bị
giới hạn truy cập, OCR toàn diện, distributed worker cluster và long-term memory
tự học. Những phần này không bắt buộc để đạt kiến trúc đích.

## Hiện trạng trước M3 (lịch sử)

Phần sau ghi mốc thiết kế 2026-11-16, không phản ánh bản tích hợp 2026-11-18.
Hiện trạng mới và kết quả chạy lại nằm ở 10–11.

| Hiện có | Cần bổ sung hoặc sửa |
| --- | --- |
| LangGraph routing, search/refine, nhánh notes, citation và enrichment | Task contracts, execution policy, Manager và specialist loops |
| HTML/PDF parsing, bảng, PMRL, report | Source/evidence store có version, đọc có mục tiêu, claim-level review |
| FastAPI/SSE, JSON lưu hội thoại hoàn tất | Durable task state, event log, cancel/resume và task UI |
| Local FTS và OpenAlex citation client | Search adapter chung; OpenAlex topic search/abstract riêng |
| Cache và benchmark | Key theo source version, invalidation dependency, benchmark hybrid |
| Global active-run gate trong một process | Giữ trong MVP; chỉ bỏ khi concurrency/recovery đã qua gate |

Trong lần review trước có 225 test đạt, 2 test lỗi: baseline thiếu artifact cache và
test PMRL chưa mock khởi tạo provider. M0 phải chạy lại để xác định hiện trạng mới.
Không dùng số đo latency của topology cũ làm baseline cho hệ thống mới.

## Bắt đầu triển khai

1. Hoàn thành M0: môi trường tái lập, test offline và baseline hiện tại.
2. Chốt schema M1, rồi xây runtime/policy M2 trước khi nhân số agent.
3. Làm một lát cắt end-to-end với paper trực tiếp: extraction, review, report, trace.
4. Thêm Discovery, Manager, selective repair và hardening theo [lộ trình](06-implementation-roadmap.md).

Mọi checklist trong bộ tài liệu là công việc cần làm; chỉ đánh dấu hoàn thành khi có
bằng chứng test/artifact. Các con số cấu hình khởi điểm là đề xuất để hiệu chuẩn,
không phải cam kết tiết kiệm token, giá dịch vụ hoặc SLA.

## Nguồn và quan hệ với tài liệu cũ

- [Đề xuất ban đầu](../plans/multi-agent-architecture.md) giữ bối cảnh và ánh xạ từ PDF #27.
- [Kiến trúc backend hiện tại](../architecture.md) mô tả hệ thống đang chạy, không phải đích mới.
- PDF #27, trang 11-24: state tích lũy, tool interface, metadata/analysis tách biệt,
  bounded loop, dedup và provenance; chưa phải thiết kế multi-agent toàn văn.
- Các thiết kế agent/state/memory người dùng cung cấp được tích hợp vào 03-05.

Bộ tài liệu 01–08 là thiết kế đích. Dùng 10–11 làm mô tả module/endpoint và phạm vi
đã kiểm tra của bản hiện tại; không suy ra mọi release gate đã đạt từ checklist mã.
