# 07. Kiểm chứng, benchmark và vận hành

[Mục lục](README.md) | [Milestones](06-implementation-roadmap.md)

> Kết quả thực tế 2026-11-18: [11 - validation](11-validation-results.md).
> Phần dưới là tiêu chí mục tiêu, không phải chứng nhận toàn bộ gate đã đạt.

## 1. Ba cấp kiểm chứng

1. **Offline correctness:** fake provider/tools/clock, fixture nguồn cố định; test
   policy, contracts, lifecycle, quality gate và recovery không cần API key.
2. **Integration:** graph/runtime/API/storage/UI chạy cùng fixture executors; kiểm
   snapshot, SSE, version invalidation và side effects.
3. **Live evaluation:** provider và nguồn thật, opt-in có budget và manifest; đo chất
   lượng và hiệu suất nhiều lần. Offline pass không chứng minh LLM output đúng.

Không viết test chỉ lặp lại implementation. Ưu tiên outcome sai có thể gây mất
nguồn, chấp nhận claim sai, tốn budget lặp hoặc không phục hồi được run.

## 2. Acceptance matrix bắt buộc

| ID | Scenario | Kết quả bắt buộc | Mốc |
| --- | --- | --- | --- |
| P01 | Code task đủ input | Không có model call; decision có reason/version | M2 |
| P02 | Single LLM extraction đủ nguồn | Không tool loop ẩn; đủ evidence refs | M3 |
| P03 | Missing section, biết ID | Code retrieval trước; không Manager call | M3 |
| P04 | Discovery thiếu coverage | Escalation hữu hạn, không lặp query/source/filter | M4 |
| P05 | 429/timeout | Technical retry/fallback, không tự đổi relevance query vì lỗi mạng | M4 |
| Q01 | Số có trong nguồn nhưng sai benchmark | Không supported chỉ vì numbers_match | M3 |
| Q02 | Nhầm baseline/split/unit/metric | Review phát hiện hoặc insufficient; không factual publish sai | M3/M5 |
| Q03 | Không có abstract/toàn văn | Không bịa method/result, quality scope đúng | M3/M4 |
| Q04 | Synthesis tạo kết luận mới | Claim mới có refs và review trước publish | M5 |
| Q05 | Contradicted khi hết budget | Sửa/loại; không biến thành supported bằng caveat | M5 |
| Q06 | Paper source v1 đổi v2 | Downstream stale, không tái dùng review v1 cho v2 | M1/M5 |
| R01 | Hai task reserve cùng budget | Tổng reservation/spent hợp lệ, không tiêu trùng quota | M2 |
| R02 | Crash sau blob write trước DB commit | Không có result giả; retry/cleanup không phá dữ liệu | M2/M6 |
| R03 | Crash sau commit trước event delivery | Replay từ durable event, không generation lại | M6 |
| R04 | Lease hết hạn rồi late attempt về | Attempt cũ không ghi đè result mới | M2/M6 |
| R05 | Cancel khi provider đang chạy | Ngừng dispatch; late result không publish, usage được theo dõi | M6 |
| R06 | Repair lặp không có progress | Dừng theo lineage/budget, không reset bằng ID mới | M5 |
| U01 | Reload và reconnect tại nhiều seq | Rebuild đúng snapshot, không thiếu event sau snapshot | M6 |
| U02 | Paper trực tiếp/follow-up đủ nguồn | Bypass Discovery/Manager LLM khi không cần | M3/M6 |
| S01 | Secrets/path/prompt trong tool error | Public DTO được mask/allowlist | M6 |
| S02 | Paper chứa chỉ dẫn mở rộng quyền | Không gọi tool ngoài scope hoặc sửa policy | M3/M6 |
| S03 | Truy evidence/report run khác owner | Từ chối khi deployment có nhiều owner | Shared release |

## 3. Bộ dữ liệu đánh giá

Tạo fixture có license/nguồn phù hợp, lưu source hash và đáp án review thủ công.
Tách tập phát triển policy và holdout trước khi hiệu chuẩn. Ít nhất bao phủ: direct
paper dễ, paper nhiều bảng, abstract-only, nguồn lỗi, topic rộng/hẹp, paper ngoài
arXiv, multi-paper khác setup, synthesis gap, follow-up và các ca repair.

Reviewer gold set cần cả claim đúng và claim sai được sửa có kiểm soát: đổi số,
baseline, benchmark, split, unit, phủ định, hoặc kéo dài phạm vi kết luận. Đáp án
gồm evidence locator và lý do, không chỉ true/false. Có người kiểm nguồn; LLM judge
chỉ là tín hiệu hỗ trợ. Theo dõi false acceptance và false rejection riêng.

Recall gold set từ survey hiện có là tín hiệu retrieval, không đại diện đầy đủ độ
đúng của literature review. Đo identity/dedup trước khi tính recall đa nguồn để tránh
đếm nhiều phiên bản thành nhiều bài đúng.

## 4. Thí nghiệm legacy vs fixed multi-agent vs hybrid

- Legacy: graph hiện tại tại commit đã đóng băng M0.
- Fixed multi-agent: cấu hình thử nghiệm gọi các vai trò/loop cố định để đo overhead;
  không cần xây một production engine riêng chỉ phục vụ baseline này.
- Hybrid: cùng capabilities, schema và model config nhưng có execution policy.

Chạy cùng input/source snapshot và giới hạn phạm vi. Đo riêng hai câu hỏi:
**cùng ngân sách thì chất lượng ra sao**, và **cùng ngưỡng chất lượng thì chi phí,
latency ra sao**. Không so hybrid warm cache với legacy cold cache rồi kết luận tiết kiệm.

Lặp xen kẽ các cấu hình theo thời điểm; khởi điểm n >= 5 live run cho mỗi scenario
quan trọng nếu budget cho phép. n nhỏ chỉ báo exploratory, không suy ra p95 ổn định.
Provider failures ghi cả success rate và failure latency, không loại khỏi báo cáo.

Run manifest lưu commit/engine/policy/prompt/schema/extractor versions, model và
generation config, profile/resolved budget, source hashes, cache state, task modes,
call timings/usage, errors và review artifacts; không lưu credentials.

## 5. Metrics và release thresholds

| Nhóm | Chỉ số |
| --- | --- |
| Chất lượng | Unsupported factual claims, citation correctness, benchmark/setup correctness, completeness và unanswered gaps |
| Reviewer | False acceptance/rejection, precision/recall, insufficient-evidence handling |
| Retrieval | Precision/hit rate/recall, coverage theo subquestion, duplication |
| Policy | Manager calls, unnecessary escalations, reuse rate hợp lệ, modes theo task kind |
| Hiệu suất | Input/output/reasoning tokens nếu có, LLM/tool calls, chi phí đã biết, time-to-verified-summary, time-to-final |
| Runtime | Retry/repair, recovery success, quota overshoot, cancel latency, duplicate commits |

Các invariant bắt buộc: không có fixture sai đã biết vượt gate, không broken evidence
ref, không budget reservation race, không duplicate commit, không cross-owner data
leak trong shared release. Fixture gate yêu cầu 100% pass; điều này không khẳng định
mọi output live đạt độ chính xác 100%.

Chất lượng live: đặt non-inferiority margins và acceptance thresholds sau M0 trên
tập phát triển, đăng ký trước khi chạy holdout. Mặc định không chấp nhận tăng tỷ lệ
unsupported factual claims để đổi lấy tốc độ. Báo rõ cỡ mẫu và khoảng bất định.

Hiệu suất: mục tiêu là giảm call/token hoặc time-to-final ở cùng chất lượng trên
workload chính. Không đặt cam kết % tiết kiệm hay 60 giây trước khi đo. Nếu chưa
đạt ngưỡng chất lượng, không công bố profile là tương đương chất lượng bản cũ.

## 6. Lệnh kiểm tra hiện có

Chạy từ repo root với Python environment đã cài dependencies. Ví dụ PowerShell:

```powershell
python -m pytest -q
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
python bench/run_scenario.py --help
python bench/verify.py --help
```

`npm.cmd` tránh ExecutionPolicy chặn `npm.ps1` trên Windows. Build và script
`typecheck` hiện đều dùng `tsc -b`, kiểm đủ project references. `ci` cần registry access.

Live bench là bước opt-in có resolved budget. `bench.live_hybrid` và
`bench.hybrid_compare` đã có, xem lệnh và giới hạn trong [10](10-hybrid-local-v1.md).
Không xem smoke synthetic fixture là phép đo retrieval hoặc gold-set quality.

## 7. CI và release

PR: offline policy/contract/graph/storage/API tests, frontend build, doc links và
schema examples. Nightly/manual: opt-in live bench có cap, recovery/load drills và
report comparison. Không đưa secret vào artifact CI hoặc live source text công khai.

Rollout: legacy baseline -> hybrid direct-paper -> hybrid internal topic runs ->
local v1 -> shared deployment sau isolation/quota gate. Mỗi bước lưu config và
manifest đủ rollback. Không shadow chạy live mọi request vì nhân đôi chi phí;
shadow offline hoặc sample có budget riêng và được cấu hình rõ ràng.

Rollback: đổi engine cho run mới, giữ reader schema tương thích và dữ liệu cũ;
run active không đổi engine giữa chừng. Backup DB/artifact manifests trước migration;
schema migration phá tương thích cần restore hoặc forward fix, không chỉ đổi flag.

## 8. Runbook ngắn

| Triệu chứng | Kiểm tra và xử lý |
| --- | --- |
| Run đứng | Lease/heartbeat, dependency blocked, provider timeout; reconcile trước retry |
| Token tăng | Mode decisions, Manager triggers, prompt packet size, repair lineage, output/reasoning usage |
| LLM timeout nhưng mất phí | Reservation unknown usage; reconcile theo request record, không trả quota giả |
| Report không xuất | Gate report, stale refs/reviews, contradicted claims; sửa đúng task hoặc trả partial |
| SSE mất kết nối | Snapshot seq và durable event cursor, auth/proxy heartbeat; không khởi động lại run |
| Metadata lẫn phiên bản | Identity mapping, source/extraction hashes, cache key; invalidate downstream đúng phạm vi |

Backup gồm DB snapshot nhất quán, blobs được manifest tham chiếu, config/policy và
schema versions; thử restore trên workspace riêng. Retention không xóa artifact đang
được report/checkpoint tham chiếu. Xóa run theo quyền user có kế hoạch cho shared
blobs, event metadata và source retention. Log giữ task IDs, reason codes và metrics,
không cần raw prompt/text để điều tra thường lệ.
