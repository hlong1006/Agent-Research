# Research Scout

## Hybrid multi-agent runtime

[Bộ tài liệu kiến trúc và lộ trình triển khai](docs/multi-agent/README.md) mô tả
Hierarchical Multi-Agent Research System với execution policy chọn code, một LLM
call hoặc agent loop cho từng task. Tài liệu gồm data contracts, thiết kế agent,
runtime/API/UI, milestone và tiêu chí nghiệm thu. M1–M6 hiện có mã tích hợp qua
`RESEARCH_ENGINE=hybrid`; M7 có test/benchmark/CI, còn mở gate chất lượng và hiệu
suất trên tập paper thật. Xem [kiến trúc đã triển khai và cách chạy](docs/multi-agent/10-hybrid-local-v1.md)
và [bằng chứng kiểm tra](docs/multi-agent/11-validation-results.md).

Hybrid dùng code cho acquisition/validation/rendering, single LLM cho extraction,
review và synthesis; chỉ mở agent loop khi phải chọn hướng đọc. Direct paper bỏ
Discovery/Manager. SQLite lưu task/evidence/event; UI hỗ trợ reload, cancel,
continuation và evidence viewer. Live gateway hiện dùng Gemini, local single-user.
Không cần API key để chạy demo runtime/offline tests:

```powershell
python -m bench.runtime_demo --out tmp/runtime-demo
```

## Chạy hybrid với Gemini

```powershell
python -m pip install -r requirements-hybrid.txt
# Tạo .env từ .env.example nếu chưa có; điền GEMINI_API_KEY ở máy local.
# DEFAULT_PROVIDER=gemini, DEFAULT_MODEL=gemini-3.1-flash-lite, RESEARCH_ENGINE=hybrid
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Mở <http://127.0.0.1:8000>. Không commit `.env`; không chạy nhiều uvicorn workers
với cùng SQLite store. Mặc định một active run. Đặt `RESEARCH_ENGINE=legacy` và
restart sau khi run xong để rollback cho lượt mới. Chi tiết backup/restore và
unknown token reservation ở [runbook](docs/multi-agent/10-hybrid-local-v1.md).

## Ứng dụng legacy

Research Scout là research assistant dạng chat chạy trên một LangGraph. React là giao diện chính; FastAPI quản lý thread trong RAM, SSE trace/answer và thư viện report. CLI (`main.py`) vẫn được giữ. [FEPlan.md](FEPlan.md) ghi các quyết định, tiến độ đã kiểm chứng và acceptance gate còn mở.

## Workflow legacy

```text
query / ArXiv / PDF
        │
        ▼
      Router ───────────── direct paper ────────────────┐
        │ search                                        │
        ▼                                                │
  ArXiv search → relevance evaluation → refine query  ─┐ │
        │                         ▲                    │ │
        └─────────────────────────┴────────────────────┘ │
                                                         ▼
PDF parsing → GitHub + BibTeX → PMRL notes → final report
```

Graph chỉ chạy một workflow tại một thời điểm. Run đang chạy được giữ trong memory của FastAPI; Markdown report hoàn tất được lưu dưới `reports/`.

## Chạy React + FastAPI legacy

Yêu cầu khuyến nghị: Python 3.11/3.12 và Node.js 20+.
Các lệnh sau giả định bạn đang ở thư mục gốc của repository, không phải trong `frontend/`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cd frontend
npm ci
```

Cấu hình `.env` từ `.env.example`. Ví dụ Z.AI:

```env
ZAI_API_KEY=your_key
ZAI_API_BASE=https://api.z.ai/api/paas/v4/
DEFAULT_PROVIDER=zai
DEFAULT_MODEL=glm-5.3-flash
```

Chạy backend ở terminal thứ nhất:

```bash
source .venv/bin/activate
uvicorn api:app --reload --port 8000
```

Chạy frontend ở terminal thứ hai:

```bash
cd frontend
npm run dev
```

Mở <http://localhost:5173>. Vite proxy `/api` sang `localhost:8000`.

Sau khi build, FastAPI có thể serve cả bundle tại `localhost:8000`:

```bash
cd frontend
npm run build
cd ..
uvicorn api:app --port 8000
```

## UI

Một màn hình chat duy nhất (spec ngắn trong [`DESIGN.md`](DESIGN.md)):

- Landing "Bạn muốn hiểu điều gì?" với một composer nhận topic, ArXiv ID/URL hoặc PDF; khi gửi, composer chuyển xuống thanh chat.
- Mỗi run có một dòng tiến độ mở rộng được: 6 stage với mô tả, facts đo thật, thời gian đếm từng giây khi đang chạy và dòng số đo LLM (thời gian, token); bốn stage phân tích chạy "song song".
- Câu trả lời hiện ngay khi "Tóm tắt nhanh" xong (SSE `answer.summary`), trong lúc báo cáo đầy đủ còn được viết nền. Nút Tải `report.md` màu xám, không bấm được, đến khi `reportReady`; hỏi tiếp bị khóa cùng lúc. Bài nền tảng và bản đồ hiện khi dữ liệu có.
- Câu trả lời dựng từ `result.answerSummary` (các block); có nút Tải `report.md`, Sao chép BibTeX, Bản đồ liên quan.
- Panel bên phải hiện đồ thị bài liên quan (`citationGraph.similarity`) với tab Tương tự / Nền tảng / Kế thừa; từ một bài có thể "Hỏi về bài này" hoặc "Phân tích bài này".
- Xem UI không cần backend: `cd frontend && npm run dev`, mở <http://localhost:5173/?mock=1> (dữ liệu mẫu, chỉ có ở dev server).

Trace chỉ chứa operational metadata và summary đã có trong state; API không trả raw prompt, credential, local PDF path, extracted PDF text hoặc chain-of-thought.

## API

| Endpoint | Mục đích |
| --- | --- |
| `GET /api/config` | Provider/model và configured status công khai |
| `POST /api/threads` | Tạo thread trong RAM |
| `GET /api/threads` và `GET /api/threads/{id}` | Danh sách và nội dung thread trong phiên |
| `POST /api/threads/{id}/messages` | Gửi tin nhắn và bắt đầu LangGraph run |
| `POST /api/runs` | Tạo run multipart; trả `409` nếu đã có run active |
| `GET /api/runs/{id}` | Snapshot hiện tại |
| `GET /api/runs/{id}/events` | SSE snapshot authoritative, rồi tiếp tục từ sequence mới |
| `GET /api/reports` | Danh sách Markdown report |
| `GET /api/reports/{id}` | Nội dung report |
| `GET /api/reports/{id}/download` | Tải report |

Upload chỉ nhận PDF có magic bytes hợp lệ, giới hạn 25 MB, được đổi sang UUID phía server. Client không thể gửi filesystem path làm paper input.

## Provider

Các provider hiện có: `gemini`, `zai`, `openai`, `openrouter`, `anthropic`.

Z.AI dùng `ChatOpenAI` với `ZAI_API_BASE` tường minh. Các call có Pydantic output dùng JSON mode rồi validate locally. Cấu hình cũ `DEFAULT_PROVIDER=openai` + `OPENAI_API_BASE` trỏ tới Z.AI vẫn được nhận diện như một migration alias; cấu hình mới nên dùng `ZAI_*`.

Frontend không nhận hoặc lưu API key.

## CLI

```bash
python main.py --query "Mixture of Experts in Large Language Models"
python main.py --inputs "1706.03762"
python main.py --inputs "1706.03762" "2005.14165"
```

## Kiểm thử

Bộ kiểm thử Python đầy đủ và bước kiểm tra tài liệu chạy trên máy có `tests/` và `docs/`. Hai thư mục này được giữ local.

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m bench.check_docs

cd frontend
npm run typecheck
npm run build
```

Backend tests dùng fake graph để kiểm event order/reconnect, single-run gate, upload validation, DTO masking, report traversal và Z.AI JSON validation.

GitHub Actions cài dependencies và chạy benchmark backend offline trên Python 3.12 và 3.14. Benchmark dùng dữ liệu giả lập của repo để kiểm tra cả ba chế độ `legacy`, `fixed` và `hybrid`. Workflow cũng chạy build và test trình duyệt cho frontend.

## Cấu trúc chính

```text
api.py                 FastAPI bridge, registry và SSE
graph.py               LangGraph StateGraph
state.py               ResearchState và Pydantic models
nodes/                 10 workflow nodes
tools/                 ArXiv, PDF, GitHub, BibTeX, LLM adapters
frontend/              React/Vite + TypeScript
main.py                CLI
reports/               Markdown reports đã tạo
tests/                 Backend tests
```
