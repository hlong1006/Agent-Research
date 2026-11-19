# 12. Giải thích khái niệm và kiến trúc trước phần paper

[Mục lục](README.md) · [As-built](10-hybrid-local-v1.md) · [Kiểm chứng](11-validation-results.md).

Một literature summary không thay thế lời giải thích về kiến trúc. Câu “công nghệ
này quan trọng/đạt kết quả tốt” không trả lời được hệ thống là gì, gồm những phần
nào hoặc hoạt động ra sao. Topic research hiện yêu cầu phần giải thích trước card
paper; direct-paper review và follow-up thông thường giữ fast path, trừ khi người
dùng hỏi kiến trúc/cơ chế/lý thuyết rõ ràng.

## Content contract

| Facet | Nội dung cần có | Điều kiện |
| --- | --- | --- |
| definition | Khái niệm là gì, mục đích của nó | General hoặc canonical-scope claim được review |
| components | Tên các phần và vai trò | Ít nhất hai `concept_parts`, có name/role |
| data_flow | Đầu vào, các bước xử lý/tương tác, đầu ra | Ít nhất hai `concept_steps`, mỗi bước có input/operation/output |
| mechanism | Vì sao/cách các phần phối hợp xử lý | Claim có nguồn; không dùng popularity/benchmark thay thế |
| variants | Những cách triển khai và phạm vi khác nhau | Phân biệt kiến trúc chung với trường hợp riêng |

Ba facet đầu là bắt buộc để coi phần giải thích đầy đủ. Đây là kiểm tra cấu trúc
kết hợp semantic review, không chứng minh mọi diễn giải live đều đúng. Reviewer
phải xác nhận `concept_scope_supported=true` và kiểm cả nội dung name/role/steps,
không chỉ câu tổng kết. Chi tiết được lưu trong claim và hash/version của review.
Synthesis không được tự gắn một result claim thành architecture claim hoặc dùng
kiến trúc biến thể để định nghĩa cả họ mô hình. Scope `canonical` cho phép giải
thích cấu trúc gốc của nguồn nền tảng đã xác minh identity, có chú thích phạm vi.
Đề xuất canonical vẫn phải qua independent scope review; không phải bypass gate.

## Nguồn và thực thi

Manager dành subquestion/query cho nguồn nền tảng/tutorial. Candidate scorer có
`foundation_relevance`; selector giữ ít nhất một nguồn đủ relevance khi có nguồn
phù hợp, trong cùng giới hạn số paper. Nếu chưa có, Discovery/Manager dùng bounded
refine/replan hiện có; không thêm agent hay vòng model vô hạn.

Reading ưu tiên methodology/architecture/background/introduction. Packet khái niệm
giới hạn12.000 ký tự, chọn cửa sổ liên tục mô tả components/input/output thay vì
chỉ phần mở đầu nói về tầm quan trọng. Evidence vẫn là excerpt thực, không ghép
nhiều đoạn rời thành quote giả. Analyst extraction hiện có tạo các facet; Synthesis
và Reviewer hiện có xử lý tiếp, không bắt buộc thêm LLM call ở single-paper path.

API/UI/Markdown cùng dựng mục định nghĩa → thành phần/vai trò → luồng hoạt động →
cơ chế/biến thể → paper → so sánh. Khi Synthesis thiếu một facet, có thể dùng trực
tiếp accepted general-scope claim đúng facet. Mục không có nguồn/review được ghi
thiếu và run partial. Không dùng kiến thức tự do để lấp chỗ trống.

Cache dùng `verified-analysis-v6-canonical-review`, có schema extraction/review và chế
độ concept trong key; không reuse analysis chỉ có kết quả benchmark cho yêu cầu
kiến trúc. Incomplete concept extraction không được cache thành complete analysis.
Published report cũ là snapshot, không tự viết lại; gửi run mới sau khi restart.

## Bằng chứng hiện có

- Tests trong `tests/test_concept_explanation.py` kiểm nội dung/roles/flow, nguồn
  vượt đoạn mở đầu, variant scope, thiếu rubric và label rỗng.
- Browser kiểm các câu mô tả vai trò và luồng thật xuất hiện trước card paper,
  đồng thời giữ scenario chuyển topic/follow-up/reload.
- Lượt Gemini trước sửa transport trên paper thật đã cache có5275 tokens được báo cáo; request review
  timeout, giữ30000 tokens reservation unknown. Không đạt concept smoke; không
  tính là zero cost hay quality pass. Lượt này diễn ra trước bổ sung cuối cùng về
  cấu trúc parts/steps. Lượt đó không đạt; các lượt kiểm tra tiếp theo sau khi phát
  hiện schema400 và lỗi canonical được ghi riêng ở [13](13-foundation-resolution.md).
- Kết quả và giới hạn ở `bench/results/hybrid/2026-11-18/concept-regression.json`.

`bench.concept_smoke --help` cung cấp kiểm tra opt-in dùng lại source snapshot thật,
mở source DB read-only và ghi kết quả vào thư mục riêng. Không đánh giá Discovery
hay thay thế gold-set acceptance ở M7.
