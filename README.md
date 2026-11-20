# Research Scout

Trợ lý nghiên cứu khoa học dạng chat. Hỏi một khái niệm, tìm bài báo theo chủ đề hoặc gửi arXiv ID, URL arXiv hay PDF để đọc trực tiếp. Kết quả có thể gồm giải thích, tổng quan từng paper, benchmark có bằng chứng và báo cáo Markdown.

**React + TypeScript** · **FastAPI + SSE** · **Gemini** · **SQLite**

## Bạn có thể hỏi gì?

| Nhu cầu | Ví dụ | Kết quả |
| --- | --- | --- |
| Giải thích khái niệm | “ReAct là gì và hoạt động thế nào trong LLM Agent?” | Câu trả lời trực tiếp trong chat. |
| Giải thích và tìm paper | “Giải thích ReAct, cho ví dụ ứng dụng và tìm các paper liên quan.” | Phần giải thích và phần paper. Nếu tìm kiếm thất bại, chat vẫn có thể trả phần giải thích và báo rõ mục paper còn thiếu. |
| Tìm paper theo chủ đề | “Tìm paper về Transformer và các ứng dụng trong thị giác máy tính.” | Tổng quan chủ đề, đóng góp từng bài và bảng đối chiếu khi có đủ dữ liệu. |
| Đọc paper trực tiếp | Gửi `1706.03762`, URL arXiv hoặc tải PDF lên. | Phân tích theo vấn đề, phương pháp, kết quả và giới hạn. Có thể mở bằng chứng và tải báo cáo đã xuất bản. |

## Kiến trúc hybrid

```mermaid
flowchart TD
    UI["React · Chat, tiến độ, bằng chứng"] --> API["FastAPI · Thread, run, SSE"]
    API --> Route{"Loại yêu cầu"}
    Route -->|"Hỏi đáp"| Chat["Trả lời chat"]
    Route -->|"Paper được cung cấp"| Analyst["Paper Analyst"]
    Route -->|"Tìm paper theo chủ đề"| Manager["Research Manager"]
    Manager --> Discovery["Discovery · arXiv, chỉ mục local, OpenAlex"]
    Discovery --> Analyst
    Analyst --> Review["Evidence Reviewer"]
    Review -->|"Cần bổ sung bằng chứng"| Analyst
    Review -->|"Nhiều paper có kết quả"| Synthesis["Synthesis"]
    Synthesis -->|"Kiểm tra claim mới"| Gate["Review và kiểm tra cuối"]
    Review -->|"Đọc một paper"| Gate
    Gate --> Report["Báo cáo Markdown + bằng chứng trong chat"]
    Chat --> API
    Report --> API
    Policy["Runtime · Execution policy, ngân sách, retry, hủy"] -.-> Manager
    Policy -.-> Analyst
    Policy -.-> Chat
    Policy --> Store["SQLite + tệp nguồn · Task, sự kiện, bằng chứng"]
```

- **Research Manager** lập kế hoạch theo câu hỏi và có thể điều chỉnh khi độ phủ nguồn còn thiếu. Khi người dùng đã cung cấp paper, hybrid đi thẳng vào phân tích.
- **Discovery** tổng hợp ứng viên từ arXiv, chỉ mục local và OpenAlex, rồi chọn theo mức liên quan và độ phủ. Với nguồn ngoài arXiv, hệ thống dùng metadata và abstract trước khi có thể lấy toàn văn.
- **Paper Analyst và Evidence Reviewer** đọc các đoạn nguồn liên quan, trích claim kèm vị trí bằng chứng, rồi kiểm tra quan hệ claim–nguồn và ngữ cảnh benchmark. Các paper có thể được phân tích song song và review theo từng paper.
- **Synthesis** tổng hợp các kết quả đã qua review. Claim tổng hợp mới được kiểm tra trước khi xuất báo cáo. Bảng benchmark hiển thị theo bằng chứng có sẵn, còn việc xếp hạng cần thiết lập đánh giá tương thích.

[runtime/policy.py](runtime/policy.py) chọn chế độ thực thi dựa trên dữ liệu đầu vào, loại task và ngân sách:

| Chế độ | Khi dùng |
| --- | --- |
| `code` | Lấy nguồn, xử lý cấu trúc, kiểm tra tham chiếu hoặc dựng kết quả theo quy tắc. |
| `single_llm` | Trả lời, trích xuất, review ngữ nghĩa hoặc tổng hợp khi đã có đủ đầu vào cho một lượt gọi. |
| `agent_loop` | Bổ sung có giới hạn khi cần chọn bước đọc tiếp để xử lý khoảng trống bằng chứng. |

Runtime lưu trạng thái và quyết định thực thi để hỗ trợ theo dõi tiến độ, tải lại cuộc hội thoại, hủy và tiếp tục các lượt được hỗ trợ. Phần giải thích dựa trên kiến thức mô hình được ghi nhãn riêng với kết quả đã kiểm chứng từ paper.

## Chạy trên máy

Dùng Python **3.12 hoặc 3.14**, Node.js **24** theo cấu hình CI, và một Gemini API key cho lượt chạy thật. Các lệnh dưới đây dùng PowerShell tại thư mục gốc của repo.

Trên macOS hoặc Linux, dùng `.venv/bin/python`, `npm` và sao chép `.env.example` thành `.env` nếu chưa có.

**1. Cài dependencies và tạo cấu hình**

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-hybrid.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
npm.cmd --prefix frontend ci
~~~

**2. Điền cấu hình hybrid trong `.env`**

~~~dotenv
RESEARCH_ENGINE=hybrid
DEFAULT_PROVIDER=gemini
DEFAULT_MODEL=gemini-3.1-flash-lite
GEMINI_API_KEY=
~~~

Điền key trên máy. Xem [.env.example](.env.example) để chỉnh số paper tối đa, ngân sách token và thời hạn mỗi lượt.

**3. Build giao diện và khởi động**

~~~powershell
npm.cmd --prefix frontend run build
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
~~~

Mở <http://127.0.0.1:8000>. FastAPI phục vụ cả giao diện đã build và API. Khi sửa frontend, có thể chạy `npm.cmd --prefix frontend run dev` ở terminal riêng và mở <http://localhost:5173>. Vite chuyển tiếp `/api` sang backend cổng 8000.

Hybrid hiện phục vụ **một người dùng local**, mặc định một lượt đang chạy. Dùng một Uvicorn worker cho SQLite store. SQLite và dữ liệu nguồn nằm trong `data/hybrid/` theo mặc định, còn báo cáo xuất ra `reports/`.

## Kiểm thử và CI

Chạy demo runtime và benchmark trên dữ liệu giả lập, không cần API key. Dùng thư mục đầu ra mới cho mỗi lần chạy benchmark.

~~~powershell
.\.venv\Scripts\python.exe -m bench.runtime_demo --out tmp/runtime-demo
.\.venv\Scripts\python.exe -m bench.hybrid_compare --out tmp/fixture-comparison --runs 2
~~~

[GitHub Actions](.github/workflows/hybrid.yml) chạy benchmark backend trên Python 3.12 và 3.14, cùng build và kiểm thử trình duyệt cho frontend. Benchmark so sánh ba chế độ `legacy`, `fixed` và `hybrid` trên cùng fixture. Kết quả phản ánh luồng thực thi trên dữ liệu mô phỏng. Live smoke test dùng Gemini chỉ chạy khi được bật thủ công.

Bộ pytest đầy đủ và tài liệu nội bộ được giữ local. Nếu máy có các thư mục tương ứng, chạy:

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m bench.check_docs
~~~

## API và mã nguồn

FastAPI cung cấp Swagger UI tại <http://127.0.0.1:8000/docs> khi server đang chạy.

| API chính | Chức năng |
| --- | --- |
| `POST /api/threads`, `POST /api/threads/{thread_id}/messages` | Tạo cuộc hội thoại và gửi yêu cầu. |
| `POST /api/runs`, `GET /api/runs/{run_id}`, `GET /api/runs/{run_id}/events` | Tạo run, đọc snapshot và nhận sự kiện SSE. |
| `GET /api/runs/{run_id}/tasks`, `POST /api/runs/{run_id}/cancel`, `POST /api/runs/{run_id}/resume` | Xem task, hủy hoặc tiếp tục trong hybrid. |
| `GET /api/runs/{run_id}/claims`, `GET /api/runs/{run_id}/evidence/{evidence_id}` | Xem claim và bằng chứng trong hybrid. |
| `GET /api/reports`, `GET /api/reports/{report_id}/download` | Liệt kê và tải báo cáo đã xuất bản. |

| Đường dẫn | Vai trò |
| --- | --- |
| [frontend/](frontend/) · [api.py](api.py) | Giao diện React, API, thread và SSE. |
| [agents/](agents/) · [runtime/](runtime/) | Điều phối các vai trò research, execution policy, scheduler và executor. |
| [domain/](domain/) · [storage/](storage/) | Contract cho task, paper và evidence. SQLite, checkpoint và tệp nguồn. |
| [services/](services/) · [tools/](tools/) | Routing, discovery, đọc paper, Gemini gateway và các công cụ tích hợp. |
| [graph.py](graph.py) · [nodes/](nodes/) · [main.py](main.py) | Workflow LangGraph legacy và CLI legacy. |
| [bench/](bench/) | Demo, fixture, benchmark và tiện ích vận hành. |

`RESEARCH_ENGINE=hybrid` chọn runtime hiện tại cho API. `RESEARCH_ENGINE=legacy` chọn LangGraph cho lượt mới sau khi khởi động lại backend. CLI `main.py` gọi LangGraph trực tiếp.
