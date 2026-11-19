import { useEffect, useState } from 'react'
import type { ClaimView, EvidenceView, ExecutionView, RunView } from '../types'
import { transport } from '../lib/transport'

const roles: Record<string, string> = { runtime: 'Chuẩn bị nguồn', manager: 'Lập kế hoạch', discovery: 'Tìm tài liệu', analyst: 'Phân tích', reviewer: 'Kiểm chứng', synthesis: 'Tổng hợp' }
const modes: Record<string, string> = { code: 'Tự động', single_llm: 'Một lượt phân tích', agent_loop: 'Đọc bổ sung', reuse: 'Dùng lại kết quả' }
const statuses: Record<string, string> = { pending: 'Đang chờ', running: 'Đang chạy', completed: 'Hoàn tất', partial: 'Kết quả một phần', cancelled: 'Đã hủy', failed: 'Thất bại', blocked: 'Đang bị chặn' }
const verdicts: Record<string, string> = { supported: 'Có bằng chứng', contradicted: 'Mâu thuẫn nguồn', insufficient_evidence: 'Chưa đủ bằng chứng', unverified: 'Chưa kiểm chứng' }

export function ExecutionPanel({ run, onResume }: { run: RunView; onResume: (runId: string) => Promise<void> }) {
  const [execution, setExecution] = useState<ExecutionView | null>(run.execution ?? null)
  const [claims, setClaims] = useState<ClaimView[]>([])
  const [evidence, setEvidence] = useState<EvidenceView | null>(null)
  const [error, setError] = useState('')
  const [working, setWorking] = useState(false)
  useEffect(() => {
    if (!run.execution || !transport.getExecution) return
    let active = true
    const load = async () => {
      try { const data = await transport.getExecution!(run.runId); if (active) setExecution(data) } catch { /* previous snapshot remains visible */ }
    }
    void load()
    const timer = run.status === 'running' ? window.setInterval(() => void load(), 1500) : undefined
    return () => { active = false; window.clearInterval(timer) }
  }, [run.runId, run.status, run.execution])
  if (!execution) return null
  const action = async (fn: () => Promise<unknown>) => {
    setWorking(true); setError('')
    try { await fn() } catch (e) { setError(e instanceof Error ? e.message : 'Không thực hiện được thao tác.') } finally { setWorking(false) }
  }
  const loadClaims = () => action(async () => setClaims(await transport.getClaims!(run.runId)))
  return <details className="execution-panel">
    <summary>Tiến trình và nguồn · {statuses[execution.domainStatus] ?? execution.domainStatus}</summary>
    {execution.contextMode && <p>{execution.contextMode === 'new_research' ? 'Lượt này tìm tài liệu cho câu hỏi mới.' : 'Lượt này trả lời từ các tài liệu đã kiểm chứng trong báo cáo trước.'}</p>}
    <p>{execution.budget?.spent?.tokens?.toLocaleString() ?? 'Chưa có'} token đã ghi nhận. Chi phí tiền chưa xác định.</p>
    <ul className="execution-tasks">{execution.tasks.map((t) => <li key={t.taskId}>
      <span>{roles[t.role] ?? t.role}</span><span>{modes[t.mode ?? ''] ?? 'Đang chọn cách xử lý'}</span><span>{statuses[t.status] ?? t.status}</span>
    </li>)}</ul>
    <div className="execution-actions">
      {execution.domainStatus === 'running' && transport.cancelRun && <button disabled={working} onClick={() => void action(() => transport.cancelRun!(run.runId))}>Hủy lượt này</button>}
      {['partial', 'cancelled', 'failed'].includes(execution.domainStatus) && transport.resumeRun && <button disabled={working} onClick={() => void action(() => onResume(run.runId))}>Tiếp tục</button>}
      {transport.getClaims && <button disabled={working} onClick={() => void loadClaims()}>Xem bằng chứng</button>}
    </div>
    {error && <p role="alert">{error}</p>}
    {claims.map((c) => <article key={c.claimRef} className="evidence-claim"><p>{c.statement}</p><small>{verdicts[c.verdict] ?? c.verdict}</small>
      {c.evidenceRefs.map((ref, i) => <button key={ref} onClick={() => void action(async () => setEvidence(await transport.getEvidence!(run.runId, ref)))}>Nguồn {i + 1}</button>)}
    </article>)}
    {evidence && <aside className="evidence-detail"><button onClick={() => setEvidence(null)}>Đóng nguồn</button>
      <p>Phiên bản nguồn: {evidence.sourceHash.slice(0, 12)} · {evidence.locator.table_id ?? evidence.locator.section_id ?? `Trang ${evidence.locator.page ?? '?'}`}</p>
      <blockquote>{evidence.excerpt}</blockquote>
      {evidence.table && <div className="evidence-table"><p>{evidence.table.caption}</p><table><thead><tr>{evidence.table.headers.map((h, i) => <th key={i}>{h}</th>)}</tr></thead>
        <tbody>{evidence.table.rows.map((r, i) => <tr key={i}>{r.map((v, j) => <td key={j}>{v}</td>)}</tr>)}</tbody></table><p>{evidence.table.setup}</p></div>}
    </aside>}
  </details>
}
