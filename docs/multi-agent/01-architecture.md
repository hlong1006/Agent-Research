# 01. Kiến trúc tổng thể

[Mục lục](README.md) | [Execution policy](02-execution-policy.md)

## 1. Nguyên tắc và ranh giới

- Giữ React, FastAPI/SSE và LangGraph, tái sử dụng tool/node có giá trị.
- Research Manager lập hoặc điều chỉnh kế hoạch chuyên môn. Scheduler quản lý
  dependency, retry, budget và chuyển bước thường lệ bằng code.
- Mỗi vai trò có thể thực thi bằng `code`, `single_llm` hoặc `agent_loop` tùy task.
- Chất lượng nguồn, trạng thái review và trạng thái thực thi là các trục độc lập.
- Một lượt gọi model hoặc một subgraph không mặc nhiên trở thành agent tự chủ.
- Các agent không tự tăng budget, đổi quyền tool hoặc chấp nhận claim sai.

## 2. Sơ đồ hệ thống

```mermaid
flowchart TD
    UI[React: chat, task status, evidence viewer] --> API[FastAPI + SSE]
    API --> RT[Runtime / Orchestrator]
    subgraph R[Runtime boundary]
        RT --> P[Execution Policy]
        RT --> M[Research Manager]
        RT --> D[Discovery]
        RT --> A[Paper Analysts x N]
        RT --> E[Evidence Reviewer]
        RT --> S[Synthesis]
        RT --> G[Deterministic Final Validation]
        M -.->|Plan and replan proposals| RT
        P --> C[Code executor]
        P --> L[Single LLM executor]
        P --> AL[Bounded agent-loop executor]
    end
    C --> T[Tool adapters and deterministic services]
    L --> LP[LLM provider adapter]
    AL --> LP
    AL --> T
    RT --> ST[Task, event and checkpoint store]
    T --> AS[Source, evidence and artifact store]
    L --> AS
    AL --> AS
    G --> OUT[Validated report and limitations]
    OUT --> API
```

Các cạnh thể hiện trách nhiệm và truy cập, không phải thứ tự chạy cố định. Manager
chỉ nhận tóm tắt kết quả, gap và artifact refs. Task graph đã hợp lệ được runtime
tiếp tục chạy mà không hỏi Manager sau mỗi task.

## 3. Luồng nghiệp vụ

### Topic research

`classify -> plan/template -> discover -> select -> acquire -> analyze -> review`
`-> synthesize -> review new/changed synthesis claims -> final gate -> publish`.

Các Analyst chạy theo paper. Review có thể bắt đầu ngay khi một analysis hoàn tất;
không buộc chờ paper chậm nhất. Synthesis cuối dùng tập artifact đã được chấp nhận.
Summary sớm chỉ chứa claim đã đủ review; nếu chỉ là preview chưa review phải hiển
thị rõ và không cho phép tải như report đã kiểm chứng.

### Paper trực tiếp

Runtime chọn template `direct_paper`; bỏ Discovery và thường bỏ Manager LLM. Luồng
acquire/analyze/review/synthesize vẫn giữ evidence contract. Nếu user không yêu cầu
đặt paper trong bối cảnh rộng thì không tự mở thêm search tốn budget.

### Follow-up

Kiểm quyền truy cập và truy xuất artifact của thread trước. Nếu có đủ nguồn,
trả lời bằng single LLM và tái dùng review còn hiệu lực. Claim mới vẫn phải review
theo loại claim; thiếu nguồn mới mở Analyst hoặc Discovery task. Phạm vi search
mới phải phù hợp câu hỏi của user, không tự biến câu hỏi nhỏ thành full review.

## 4. Task graph mẫu

```mermaid
flowchart LR
    P[Plan] --> D[Discovery]
    D --> A1[Analyze paper 1]
    D --> A2[Analyze paper 2]
    A1 --> R1[Review paper 1]
    A2 --> R2[Review paper 2]
    R1 --> S[Synthesis]
    R2 --> S
    S --> RS[Review synthesis delta]
    RS --> F[Final gate]
```

Repair tạo task/version mới trỏ về task gốc. Không sửa task đã hoàn thành thành
running hoặc tạo vòng dependency ngược vào DAG cũ. Runtime lưu quan hệ repair riêng.

## 5. Module và phần tái sử dụng

```text
api.py, main.py                 entry points, giữ tương thích trong migration
graph.py                       facade chọn legacy/hybrid graph
agents/{manager,discovery,analyst,reviewer,synthesis}/
  graph.py, actions.py, prompts.py
domain/{tasks,papers,evidence,artifacts,events}.py
runtime/{policy,scheduler,executors,budgets,recovery}.py
storage/{task_store,event_store,source_store,artifact_store}.py
services/{identity,provenance,numeric_validation,report_renderer}.py
tools/                         adapters hiện có và adapters bổ sung
frontend/                      React/SSE và task/evidence views
tests/, bench/                 giữ harness, thêm contract/orchestration/evaluation
```

| Mã hiện tại | Đích và lưu ý |
| --- | --- |
| `nodes/router.py` | Giữ shortcut ID/PDF; bổ sung template/intent và policy facts |
| `search`, `eval_search`, `refine_query` | Discovery; fallback lỗi evaluator phải ghi degraded/unscored, không coi là đã đánh giá đạt |
| `read_paper`, `tools/pdf_parser.py` | Acquisition bằng code, section/table/page retrieval có locator |
| `write_notes.py` | Tái dùng PMRL extraction và numeric checks; tách evidence refs |
| `summarize`, `final_report` | Tái sử dụng generation/helpers; tách synthesis khỏi renderer và publish gate |
| `citation_graph`, `web_enrich` | Tool/service; không thêm agent chỉ để bọc một API call |
| `tools/openalex.py` | Giữ citation/lookup; bổ sung topic search, abstract và ToolResult riêng |
| `state.py` | Adapter legacy giữ `PaperItem`; domain mới tách metadata/analysis |
| `RunRegistry`, MemorySaver | Projection tương thích và checkpoint adapter; không dùng làm durable source of truth |

## 6. Nền tảng triển khai v1

Một backend process, root graph và task services; SQLite lưu metadata/task/event,
filesystem lưu source/artifact theo hash. Giao diện storage phải thay được backend.
Không cần broker hay worker cluster trong v1. Chỉ công bố multi-process khi store,
lease, checkpoint và SSE đều qua kiểm tra tương ứng.

Muốn nhiều người dùng qua mạng, phải bổ sung identity, authorization theo run/thread,
quota và kiểm tra file/network như release gate ở [07](07-validation-operations.md).
