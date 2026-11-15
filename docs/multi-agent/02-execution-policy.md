# 02. Execution policy

[Mục lục](README.md) | [Schema](03-data-contracts.md) | [Runtime](05-runtime-api-ui.md)

## 1. Policy là code

`runtime/policy.py` là hàm quyết định bằng quy tắc, không gọi LLM để quyết định có
cần gọi LLM. Task facts đến từ input, tool status, artifact quality và review reports.
Manager có thể đề xuất cách làm, nhưng policy kiểm lại capability, budget và scope.
Không dựa duy nhất vào confidence do model tự chấm.

| Mode | Hành vi | Ví dụ |
| --- | --- | --- |
| `code` | Chạy handler đã đăng ký; không dùng LLM | Dedup, parse, render, resolve refs, kiểm số |
| `single_llm` | Một lần gọi generation cho một attempt, output có schema; không có tool loop | Batch relevance, PMRL extraction, semantic review, draft |
| `agent_loop` | Model chọn action trong allowlist; runtime chạy tool rồi quan sát lại | Chọn query mới, đọc thêm section, điều tra mâu thuẫn |

Một task có handler và các mode được hỗ trợ. Không chọn code chỉ vì hết token cho
một tác vụ cần ngữ nghĩa. Nếu không có executor đủ khả năng hoặc không đủ budget,
policy trả `defer`, `partial` hoặc `fail`, không giả lập kết quả đúng.

## 2. Decision contract

```json
{
  "task_id": "analysis-001",
  "policy_version": "policy-v1",
  "disposition": "execute",
  "mode": "single_llm",
  "reason_codes": ["INPUT_SUFFICIENT", "REGISTERED_EXTRACTOR"],
  "executor": "analyst.extract.v1",
  "input_refs": ["source:paper-a:v1", "packet:paper-a:v1"],
  "limits": {"max_llm_calls": 1, "max_tool_calls": 0, "max_steps": 1},
  "on_gap": "request_policy_reevaluation"
}
```

Disposition còn gồm `reuse`, `defer`, `partial`, `fail`; khi không execute, mode
có thể null và phải có reason. Ví dụ trên minh họa schema, không phải config đã chạy.

## 3. Thứ tự quyết định bắt buộc

1. Kiểm run cancellation/deadline, quyền truy cập, input refs và task dependencies.
2. Kiểm artifact/cache có đủ dependency version, scope và quality để reuse không.
3. Tìm handler phù hợp: code cho tác vụ xác định; single LLM khi source packet đủ;
   agent loop khi có gap và hành động khả thi cần lựa chọn.
4. Kiểm giới hạn profile, số attempt/repair và no-progress fingerprint.
5. Ước lượng chi phí tối đa của attempt, đặt reservation nguyên tử ở budget ledger.
6. Ghi PolicyDecision và TaskAttempt trước khi dispatch.
7. Kiểm output; nếu có gap thì tạo yêu cầu đánh giá policy mới. Executor không tự
   đổi mode, tự mở vòng mới hoặc tăng giới hạn.

Budget/time không đủ cho mode hợp lệ: trả phần đã xác minh nếu có; nếu chưa có kết
quả hữu ích thì trả failed có lý do. Không hạ tiêu chuẩn review để tiết kiệm token.

## 4. Decision table theo task

| Task/facts | Mode thông thường | Escalation hoặc kết thúc |
| --- | --- | --- |
| Resolve ID, normalize, dedup, parse, cache lookup | code | Tool hỏng: bounded retry/fallback có sẵn; không gọi Manager để retry HTTP |
| Query gốc rõ, template đáp ứng | code tạo task/template | Câu hỏi nhiều mục tiêu/tiêu chí mơ hồ: Manager single LLM planning |
| Candidate mới đủ metadata | code prefilter + single LLM batch scoring | Thiếu coverage và còn strategy: Discovery loop |
| Chỉ API lỗi/429 | code retry/fallback | Hết nguồn khả dụng: partial/error; không refine query vì lỗi mạng |
| Section/table packet đủ cho extraction | single LLM | Missing evidence cụ thể: code retrieval; cần chọn nhiều hướng đọc: Analyst loop |
| Excerpt, refs, phép tính | code | Code pass không tự thành semantic supported |
| Claim thực nghiệm, so sánh hoặc diễn giải | single LLM review theo source group | Thiếu context và có tool phù hợp: Reviewer loop |
| Draft từ verified analyses đủ input | single LLM | Gap ngữ nghĩa cụ thể: task bổ sung; cần chọn hướng tổng hợp: Synthesis loop |
| Claim/nguồn không đổi, review còn hiệu lực | code reuse | Source/claim/review policy đổi: invalidation và review lại |
| Renderer, links, BibTeX, final gate | code | Gate fail theo error taxonomy; không cho LLM override |

Mỗi hàng có thể gồm nhiều task nhỏ: prefilter code và scoring single LLM không
được tính thành một single LLM task có tool loop ẩn.

## 5. Khi nào gọi Manager LLM?

Chỉ gọi khi cần lập kế hoạch không có template phù hợp, thay đổi câu hỏi con,
coverage gap cần đổi phạm vi tìm, hoặc mâu thuẫn ảnh hưởng kết luận nghiên cứu.
Gom các gap có liên quan thành một checkpoint thay vì gọi từng paper một.

Không gọi cho task success, dependency ready, retry HTTP, schema validation, lấy
một table đã biết ID, tính số hoặc budget exhausted. Runtime xử lý theo policy.

Manager single LLM trả `PlanProposal` hoặc `PlanPatch`. Chuỗi tương tác replan tạo
thành hành vi Manager loop ở cấp run, mỗi lần kích hoạt vẫn có task và budget riêng.

## 6. Repair và invalidation

| Kết quả | Hành động |
| --- | --- |
| `supported` còn hiệu lực | Chấp nhận đúng version đã review |
| `contradicted` | Sửa hoặc loại claim; không giữ nguyên dưới dạng caveat |
| `insufficient_evidence` | Lấy thêm nguồn nếu khả thi, nếu không thì loại kết luận hoặc trình bày rõ chưa xác định |
| Tool/schema lỗi | Retry kỹ thuật theo giới hạn; không ghi semantic verdict |

Repair task chứa claim IDs, lỗi, evidence cần lấy, acceptance criteria, parent và
số lần đã sửa. Chỉ review delta và dependency bị ảnh hưởng. Thay nguồn hoặc đổi ý
nghĩa claim làm review cũ stale; paraphrase được coi là thay đổi trừ khi kiểm chứng
được nội dung tương đương. Không sử dụng review của claim cũ cho text mới một cách ngầm định.

## 7. Profile khởi điểm để hiệu chuẩn

Các giá trị dưới đây là đề xuất thử nghiệm, không phải default đang tồn tại hoặc SLA.
Mỗi counter tính trên cả run, bao gồm retry và repair.

| Giới hạn | Quick | Standard | Deep |
| --- | ---: | ---: | ---: |
| Paper đọc sâu tối đa | 1 | 5 | 12 |
| Search round tối đa | 1 | 3 | 4 |
| Analyst concurrency | 1 | 3 | 3 |
| Specialist loop steps / attempt | 3 | 6 | 8 |
| Repair attempts / claim lineage | 1 | 2 | 2 |
| Manager replan sau initial plan | 0 | 1 | 2 |

Quick chỉ nhận scope phù hợp (paper trực tiếp hoặc câu hỏi hẹp); scope rộng hơn phải
báo giới hạn hoặc chọn profile khác trước khi chạy. Các mức giữ cùng gate nguồn và
ngữ nghĩa bắt buộc; Deep tăng phạm vi, không cấp quyền chấp nhận claim sai.

Token cap, monetary cap, deadline, tool request cap, source size và context cap là
các trường bắt buộc của resolved config từng run; phải chọn sau M0 theo provider
và workload. Không coi bảng trên là budget hoàn chỉnh. Một loop step là một quyết
định model; mọi tool/LLM call phát sinh còn bị đếm riêng.

## 8. Tối ưu context và cache

- Chuẩn bị source packet theo câu hỏi, có section và bảng kèm header/caption;
  đọc bổ sung theo batch để tránh nhiều call quá nhỏ.
- Manager nhận TaskResult summary/gaps/refs, không nhận full PDF hoặc lịch sử tool dài.
- Key reuse bao gồm objective/rubric, source hash/version, prompt/schema/model,
  generation config, extractor và review policy liên quan.
- Discovery chấm ứng viên mới; đổi objective/rubric hoặc nội dung thì score stale.
- Giới hạn output bằng schema và loại việc thừa; đo riêng output/reasoning token
  khi provider cung cấp. Không mặc định prompt ngắn sẽ nhanh hơn.
- Runtime ghi reason code và decision version để đo escalation đúng/sai.

## 9. Acceptance của policy

Pure policy unit tests phải bao phủ từng hàng bảng, thứ tự guard và các mode không
được executor hỗ trợ. Cùng facts/config/version cho cùng decision. Mode bị từ chối
không được gọi provider/tool. Không có đường vượt review qua cache, fallback hoặc
budget exhausted. Kiểm riêng việc retry single LLM được tạo thành attempt có tính phí.

## 10. Ví dụ resolved policy và trace

Đây là cấu hình thử nghiệm cho một run paper trực tiếp, không phải production default
hay file config đã được ứng dụng đọc. Chỉ dùng các mức này nếu provider/context và
pricing adapter đã được kiểm. Token budget bao gồm cả input/output và reasoning
theo semantics usage của provider, tránh đếm reasoning hai lần nếu đã nằm trong output.

```yaml
policy_version: policy-v1
intent: direct_paper
profile: quick
limits:
  max_papers: 1
  max_total_tokens: 40000
  max_llm_calls: 8
  max_tool_calls: 20
  deadline_seconds: 300
  max_output_tokens_per_call: 4000
  max_context_tokens_per_call: 12000
  max_repair_attempts_per_claim_lineage: 1
  max_manager_replans: 0
  max_loop_steps_per_attempt: 3
  analyst_concurrency: 1
  max_source_bytes: 26214400
strict_currency_cap: false
pricing_config_ref: null
```

Currency cap tùy chọn trong token-bounded mode này; muốn strict currency phải có
giá và accounting adapter đủ khả năng trước khi enable. Source size là cap tiếp nhận
theo policy, không chứng minh PDF parse sẽ an toàn trong RAM; parser vẫn cần resource
limits. Deadline không bảo đảm provider đang chạy có thể bị hủy tại đúng giây đó.

Trace dự kiến cho một case thiếu bảng nhưng biết table ID:

| Task | Decision | Kết quả tiếp theo |
| --- | --- | --- |
| Chọn direct-paper template | code | Bỏ Manager/Discovery LLM |
| Acquire/parse/prepare packet | code | Artifact nguồn có version |
| Extract PMRL và claims | single_llm | Có gap thiếu Table 3 |
| Lấy Table 3 và context | code | Packet bổ sung, không Manager replan |
| Sửa phần claim bị ảnh hưởng | single_llm | Claim version mới |
| Check refs/số và review nghĩa | code task + single_llm task | Chấp nhận hoặc unresolved |
| Draft và review claim mới | single_llm tasks nếu cần | Accepted draft |
| Render/publish | code | Gate pass hoặc partial/failed |

Nếu analyst chưa biết cần đọc đâu và có nhiều hướng khả thi, policy có thể chọn
agent_loop thay cho known-table code path, nhưng vẫn nằm trong tổng cap của run.
Số call thực tế không được đảm bảo bằng bảng minh họa; scheduler phải từ chối task
mới khi không còn budget thay vì cố hoàn thành đủ các hàng.
