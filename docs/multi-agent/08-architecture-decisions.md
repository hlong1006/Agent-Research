# 08. Quyết định kiến trúc

[Mục lục](README.md)

Trạng thái các quyết định dưới đây: **đã chọn cho thiết kế, chờ triển khai và nghiệm
thu**. Thay đổi phải ghi lý do, tác động, migration và benchmark liên quan.

> Trạng thái triển khai mới ở [10](10-hybrid-local-v1.md) và [11](11-validation-results.md).
> Bổ sung 2026-11-18: ADR-15/16 đã có mã và regression tests cho câu hỏi tổng quan;
> không thay thế gold-set quality gate.

| ID | Quyết định | Lý do và giới hạn |
| --- | --- | --- |
| ADR-01 | Hierarchical multi-agent, Manager + 4 specialist roles | Có trách nhiệm riêng; không thêm một agent cho mỗi tool |
| ADR-02 | Execution policy bằng code, 3 mode | Giảm overhead thường lệ, decision test được và có version |
| ADR-03 | Runtime tự chuyển bước theo dependency | Manager chỉ xử lý planning/replanning chuyên môn |
| ADR-04 | Giữ LangGraph, không đổi framework trong migration | Tái sử dụng graph/tools/UI; pin và kiểm API cụ thể khi triển khai |
| ADR-05 | Một process + transactional store cho MVP | Không cần distributed orchestration để chứng minh giá trị |
| ADR-06 | Global refs, local state, immutable artifacts | Giảm context và ghi đè, hỗ trợ invalidation và recovery |
| ADR-07 | Metadata nguồn tách khỏi analysis LLM | Kế thừa #27, chống sinh DOI/title/author giả |
| ADR-08 | Numeric validation khác semantic review | Số xuất hiện trong paper chưa đủ chứng minh quan hệ claim |
| ADR-09 | Selective repair theo claim lineage/version | Giảm chạy lại, vẫn giới hạn số lần sửa và review stale |
| ADR-10 | Final gate bằng code, không Manager override | Kiểm schema/refs/required reviews nhất quán; không thay scientific review |
| ADR-11 | Long-term memory và vector DB không bắt buộc v1 | Hoàn thiện evidence/retrieval trước, thêm khi có phép đo |
| ADR-12 | Legacy/hybrid coexist qua facade | Migration từng lát cắt, rollback cho new runs |
| ADR-13 | Không tự giảm reasoning effort để đạt tốc độ | Tối ưu orchestration/context/reuse trước; đổi model config chỉ sau evaluation và chấp thuận yêu cầu chất lượng |
| ADR-14 | Chi phí/usage unknown phải biểu diễn rõ | Không tính timeout là miễn phí hoặc công bố cost = 0 khi thiếu usage |
| ADR-15 | Tổng quan được tạo từ accepted claims theo khía cạnh | Problem/method/application/result/limitation đều cần evidence/review; không bỏ phần tổng quan để chỉ xuất số benchmark, không hiển thị raw PMRL chưa kiểm chứng |
| ADR-16 | Chọn tập bài theo relevance, trọng tâm và độ phủ | Survey nhắc đến NLP không thay bài chuyên về NLP; chấm các batch trước khi chọn, giữ relevance floor và giảm trùng lặp. Coverage từ metadata vẫn là ước lượng |
| ADR-17 | History không đồng nghĩa follow-up | Chỉ tái dùng report khi có tham chiếu rõ và scope phù hợp; standalone/new-topic đi Discovery. Rich follow-up không bị UI rút thành lead-only |
| ADR-18 | Concept explanation là content contract riêng | Topic research giải thích định nghĩa, phần/vai trò và luồng trước bibliography; general/variant scope và từng chi tiết cần review. Popularity/benchmark không thay thế kiến trúc. Xem [12](12-concept-explanation.md) |
| ADR-19 | Resolver nguồn nền tảng và provider transport độc lập domain | ID/title hints cần kiểm chứng; canonical architecture phải review scope. Schema Gemini chọn transport trước dispatch; domain/evidence validation không giảm. Xem [13](13-foundation-resolution.md) |

## Khi nào xem lại quyết định?

- ADR-04: chỉ khi hạn chế framework đã được tái lập và chi phí đổi thấp hơn giải pháp hiện tại.
- ADR-05: khi tải thực tế cần worker độc lập; phải có store/lease/quota/SSE đa process.
- ADR-11: khi retrieval trên kho artifact lớn không đạt chất lượng hoặc latency; so
  FTS, embedding và rerank bằng gold set trước khi thêm database mới.
- ADR-13: người dùng hiện ưu tiên giữ chất lượng reasoning; không dùng giảm effort
  làm đường tắt ngầm. Một model/profile khác là thí nghiệm có cấu hình riêng.

## Quy tắc bảo trì tài liệu

1. [02](02-execution-policy.md) quản lý modes, escalation và budget policy.
2. [03](03-data-contracts.md) quản lý contract/version và quan hệ lưu trữ.
3. [04](04-agent-contracts.md) quản lý trách nhiệm và quyền hành động.
4. [05](05-runtime-api-ui.md) quản lý lifecycle và API/SSE migration.
5. [06](06-implementation-roadmap.md) quản lý checklist triển khai.
6. [07](07-validation-operations.md) quản lý bằng chứng nghiệm thu/release.

Sau mỗi milestone, thêm commit, test report, benchmark manifest và hạn chế còn mở
vào PR/tài liệu as-built. Không đổi chữ “đề xuất” thành “đã hỗ trợ” nếu thiếu mã và test.
