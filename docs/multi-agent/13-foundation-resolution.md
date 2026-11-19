# 13. Nguồn nền tảng và tương thích Gemini

[Mục lục](README.md) · [Concept contract](12-concept-explanation.md).

## Vì sao run Transformer từng chỉ báo thiếu bằng chứng?

Đối chiếu run `3ec76dcd-b1eb-4ea7-ab1b-1d561d6dad9e`:

1. Planner dùng `intitle:Attention Is All You Need`; adapter chưa dịch sang cú pháp
   phrase query `ti:"Attention Is All You Need"` của arXiv. Bài gốc không vào31
   candidates; hệ thống chọn tutorial time-series, CV review và compression survey.
2. Cả ba task Analyst thất bại với `PROVIDER_REQUEST_REJECTED`. Probe thật xác nhận
   AnalysisOutput nguyên bản bị Gemini trả400 vì schema constraint quá phức tạp.
3. UI gộp lỗi thực thi vào thiếu evidence, khiến người dùng hiểu rằng tài liệu
   không có nội dung cần thiết. Đây không phải kết luận khoa học hợp lệ về nguồn.

Sau khi đọc được bài gốc, một lỗi phạm vi cũng được tái lập: các claim encoder/
decoder và data flow được reviewer hỗ trợ nhưng bị loại vì mang `specific_variant`.
Cấu trúc gốc cần được trình bày như một **reference architecture**, có chú thích
phạm vi; không cần tuyên bố rằng mọi biến thể Transformer đều giống cấu trúc đó.

## Đường thực thi hiện tại

- `intitle:`, `title:` và title-only `ti:` được chuẩn hóa thành phrase query;
  alias tương đương có cùng fingerprint, không query lại vô ích.
- Plan có `foundations` tối đa2 id/title hints. ID do model đề xuất chưa phải
  metadata thật: resolver đối chiếu title, identity và version với metadata nguồn.
- Resolver dùng metadata cache hoặc citation metadata trên `arxiv.org/abs/<id>`;
  không phụ thuộc query endpoint `export.arxiv.org` khi đã biết ID. Request chỉ
  đến HTTPS arxiv.org, không follow redirect, giới hạn body2MiB và có host pacing.
- Exact-title/id match được ưu tiên trong slot nguồn nền tảng, vẫn giữ relevance
  floor. Không nhúng sẵn nội dung Transformer hoặc một đáp án vào output.
- Reader/extraction/review vẫn chạy qua runtime. Các phần từ nguồn nền tảng được
  đề xuất phạm vi `canonical` trước review; independent reviewer phải xác nhận.
  Code không tự đổi một review sai thành supported. Generic claim và canonical
  baseline được phân biệt với application variant; UI/Markdown ghi rõ phạm vi.

## Gemini transport và validation

Gemini có thể từ chối schema rất lớn/nhiều nhánh; xem
[tài liệu structured output chính thức](https://ai.google.dev/gemini-api/docs/structured-output).
Domain schema đầy đủ vẫn là authority. Adapter chọn trước dispatch:

- Contract nhỏ: JSON schema rút metadata/default và bounded-array grammar hints.
- Contract extraction nhiều nested arrays/optional fields: JSON mode, schema đầy
  đủ trong instruction, validation Pydantic đầy đủ trước commit.

Không có fallback request ẩn sau400. Cardinality, evidence refs, concept parts/
steps và review gates vẫn giữ nguyên. Output vượt domain limits bị từ chối với
usage accounting bình thường. Probe so sánh: original schema400; compact-only
probe504; adaptive JSON + local validation thành công,1570 tokens. Thử compact
không được tính là thành công hay miễn phí khi thiếu usage.

Schema rejection, timeout và budget failure được hiển thị là phân tích/kiểm chứng
chưa hoàn tất. Không đưa ba câu “nguồn thiếu bằng chứng” thay cho lỗi provider.
Hybrid cũng bỏ chỉ dẫn English-only/field legacy không tương thích khỏi PMRL
adapter, và yêu cầu ngôn ngữ phù hợp với câu hỏi.

## Bằng chứng live

Lượt cuối dùng resolver ID/title của `1706.03762`, real reader và Gemini thật:

| Chỉ số | Kết quả |
| --- | --- |
| Source | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) |
| Runtime status | success |
| Required concept facets missing | Không có |
| Model calls / reported tokens | 3 / 11823 |
| Thời gian một lượt | 17,04s |
| Task errors / outstanding reservation | Không có /0 |

Định nghĩa, thành phần/vai trò, các bước input/operation/output và cơ chế đều có
accepted claims/reviews; bản tiếng Việt ghi rõ kiến trúc gốc. Đây là single-source
integration check, không phải SLA hoặc chứng nhận full multi-paper topic search.
Query API đã timeout trong một lượt khác; đường ID/title resolver được kiểm tra
riêng, không quảng bá lượt query timeout thành retrieval pass.

Artifacts giữ cả các lượt thất bại và thành công trong
`bench/results/hybrid/2026-11-18/`; xem `foundation-resolution-regression.json` và
`foundation-attention-live.json`. Lệnh tái lập có phí:

```powershell
python -m bench.foundation_smoke --title "Attention Is All You Need" --arxiv-id 1706.03762 --query "Giải thích kiến trúc tổng quát của Transformer" --out tmp/foundation-check --max-tokens 60000
```

Sau cập nhật, restart backend và gửi run mới trong thread hiện tại. Published
reports cũ không tự viết lại. Cache `verified-analysis-v6-canonical-review` tách
khỏi extraction cũ và vẫn invalidates theo source/schema versions.
