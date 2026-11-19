import { useCallback, useEffect, useReducer, useRef, useState } from 'react'
import type { RunSnapshot, RunView, TraceEvent, Turn } from '../types'
import { ApiError, normalizeSnapshot } from './api'
import { applyEvent, runFromSnapshot } from './run'
import { transport, isMock } from './transport'

type Action =
  | { type: 'restore'; turns: Turn[] }
  | { type: 'add'; turn: Turn }
  | { type: 'run'; turnId: string; run: RunView }
  | { type: 'event'; turnId: string; event: TraceEvent; receivedMs: number }
  | { type: 'fail'; turnId: string; message: string }
  | { type: 'reset' }

function reducer(turns: Turn[], action: Action): Turn[] {
  switch (action.type) {
    case 'restore': return action.turns
    case 'add':
      return [...turns, action.turn]
    case 'reset':
      return []
    case 'fail':
      return turns.map((t) => (t.id === action.turnId ? { ...t, sendError: action.message } : t))
    case 'run':
      return turns.map((t) => {
        if (t.id !== action.turnId) return t
        // A snapshot is authoritative, except when it is older than what the stream already delivered.
        const current = t.run
        if (current && action.run.lastSeq < current.lastSeq) return t
        return { ...t, run: action.run }
      })
    case 'event':
      return turns.map((t) => (t.id === action.turnId && t.run ? { ...t, run: applyEvent(t.run, action.event, action.receivedMs) } : t))
  }
}

const TERMINAL = new Set(['run.completed', 'run.failed'])
let counter = 0
const uid = () => `t${Date.now().toString(36)}${counter++}`

export interface SendOptions {
  file?: File | null
  /** Text for the user bubble when it differs from what is sent to the API. */
  display?: string
  attachment?: string
  /** Analyse this arXiv paper (form field `arxivId`); `text` is then only a readable query. */
  arxivId?: string
}

export function useChat() {
  const [restoring, setRestoring] = useState(!isMock)
  const generation = useRef(0)
  const [turns, dispatch] = useReducer(reducer, [])
  const threadRef = useRef<string | null>(null)
  const closers = useRef<Array<() => void>>([])
  const turnsRef = useRef(turns)
  turnsRef.current = turns

  useEffect(() => () => closers.current.forEach((close) => close()), [])

  const busy = restoring || turns.some((t) => (!t.run && !t.sendError) || t.run?.status === 'running')

  const attach = useCallback((turnId: string, runId: string, afterSeq: number) => {
    let finished = false
    let close: () => void = () => undefined
    const settle = () => {
      if (finished) return
      finished = true
      close()
      transport
        .getRun(runId)
        .then((snap: RunSnapshot) => dispatch({ type: 'run', turnId, run: runFromSnapshot(snap) }))
        .catch(() => undefined)
    }
    close = transport.subscribe(
      runId,
      afterSeq,
      (frame) => {
        if (frame.type === 'snapshot') {
          const run = runFromSnapshot(normalizeSnapshot(frame.data))
          dispatch({ type: 'run', turnId, run })
          if (run.status !== 'running') settle()
          return
        }
        dispatch({ type: 'event', turnId, event: frame.data as TraceEvent, receivedMs: Date.now() })
        if (TERMINAL.has(frame.type)) settle()
      },
      () => {
        // EventSource retries by itself; check once whether the run ended while the stream was down.
        setTimeout(() => {
          if (finished) return
          transport
            .getRun(runId)
            .then((snap) => {
              if (snap.status !== 'running') settle()
            })
            .catch(() => undefined)
        }, 2000)
      },
    )
    closers.current.push(() => {
      finished = true
      close()
    })
  }, [])

  useEffect(() => {
    let cancelled = false
    const version = generation.current
    const restore = async () => {
      try {
        const id = !isMock ? localStorage.getItem('research-scout-thread') : null
        if (!id || !transport.loadThread) return
        const thread = await transport.loadThread(id)
        const restored = await Promise.all(thread.messages.filter((m) => m.role === 'user' && m.runId).slice(-50).map(async (m): Promise<Turn> => {
          try {
            const snap = await transport.getRun(m.runId!)
            return { id: `restored-${m.runId}`, userText: m.content, attachment: m.attachments?.[0], run: runFromSnapshot(snap) }
          } catch { return { id: `restored-${m.runId}`, userText: m.content, sendError: 'Không tải được lượt phân tích này.' } }
        }))
        if (cancelled || generation.current !== version) return
        threadRef.current = id
        dispatch({ type: 'restore', turns: restored })
        for (const turn of restored) if (turn.run?.status === 'running') attach(turn.id, turn.run.runId, turn.run.lastSeq)
      } catch {
        if (!cancelled && generation.current === version) {
          threadRef.current = null
          try { localStorage.removeItem('research-scout-thread') } catch { /* storage unavailable */ }
        }
      } finally { if (!cancelled) setRestoring(false) }
    }
    void restore()
    return () => { cancelled = true }
  }, [attach])

  const send = useCallback(
    async (text: string, options: SendOptions = {}) => {
      const content = text.trim()
      if (!content && !options.file) return false
      const turnId = uid()
      dispatch({
        type: 'add',
        turn: { id: turnId, userText: options.display ?? (content || 'Phân tích file PDF'), attachment: options.attachment ?? options.file?.name },
      })
      try {
        if (!threadRef.current) {
          threadRef.current = await transport.createThread()
          if (!isMock) try { localStorage.setItem('research-scout-thread', threadRef.current) } catch { /* storage unavailable */ }
        }
        const snap = await transport.sendMessage(threadRef.current, content, options.file, options.arxivId)
        dispatch({ type: 'run', turnId, run: runFromSnapshot(snap) })
        attach(turnId, snap.runId, snap.seq)
      } catch (error) {
        const message =
          error instanceof ApiError && error.status === 409
            ? 'Đang có một lượt phân tích chạy. Chờ lượt này xong rồi gửi lại.'
            : error instanceof Error
              ? error.message
              : 'Không gửi được tin nhắn.'
        dispatch({ type: 'fail', turnId, message })
      }
      return true
    },
    [attach],
  )

  const reset = useCallback(() => {
    generation.current += 1
    setRestoring(false)
    if (!isMock) try { localStorage.removeItem('research-scout-thread') } catch { /* storage unavailable */ }
    closers.current.forEach((close) => close())
    closers.current = []
    threadRef.current = null
    dispatch({ type: 'reset' })
  }, [])

  const resume = useCallback(async (runId: string) => {
    if (!transport.resumeRun) return
    const snapshot = await transport.resumeRun(runId)
    const turnId = uid()
    dispatch({ type: 'add', turn: { id: turnId, userText: 'Tiếp tục phân tích', run: runFromSnapshot(snapshot) } })
    attach(turnId, snapshot.runId, snapshot.seq)
  }, [attach])

  return { turns, busy, send, reset, resume }
}
