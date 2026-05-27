import { useEffect, useMemo, useRef, useState } from 'react'
import { Badge } from './components/ui/badge'
import { Button } from './components/ui/button'
import { Card } from './components/ui/card'

/**
 * Unified workshop UI.
 *
 * Layout:
 * - Left: chat thread and input
 * - Right: metrics + advanced admin tools
 *
 * Key behavior:
 * - Streams chat-stage events from `/chat/stream`
 * - Persists three fixed demo users in localStorage
 * - Renders per-message source, timing, and storage rationale
 */

type SourceType = 'llm' | 'cache' | 'no_match'

type TimingBreakdown = {
  cache_lookup_ms: number
  retrieval_ms: number
  llm_generation_ms: number
  post_processing_ms: number
  total_ms: number
}

type AssistantMeta = {
  source: SourceType
  latency_ms: number
  estimated_cost_usd: number
  token_total: number
  similarity_score: number
  model_rationale?: string
  cache_write_status?: string
  cache_write_reason?: string
  rag_used: boolean
  tool_events: string[]
  activity_events: string[]
  full_activity_events: string[]
  timing: TimingBreakdown
}

type ChatMessage = {
  id: string
  role: 'user' | 'assistant'
  text: string
  meta?: AssistantMeta
  ts: string
}

type DemoUser = {
  slot: 'A' | 'B' | 'C'
  label: string
  location: 'EMEA' | 'APAC' | 'LATAM'
  user_id: string
  session_id: string
  messages: ChatMessage[]
}

type SessionMetrics = {
  request_count: number
  llm_call_count: number
  cache_served_count: number
  avg_latency_ms: number
  total_cost_usd: number
  actual_saved_usd: number
  potential_saved_usd: number
}

type CumulativeMetrics = SessionMetrics

type RagStatus = {
  enabled: boolean
  backend: string
  indexed_chunks: number
  source_path: string
}

type SimilarityResult = {
  similarity: number
  method: string
  embedding_model?: string
}

type SimilarityModelsResponse = {
  models: string[]
  default_model: string
}

type CacheEntry = {
  entry_id: string
  prompt: string
  answer: string
  model_rationale?: string
}

const STORAGE_USERS_KEY = 'semantic_cache_users_v1'
const STORAGE_SELECTED_KEY = 'semantic_cache_selected_user_v1'
const USER_SLOTS: Array<{ slot: 'A' | 'B' | 'C'; label: string; location: 'EMEA' | 'APAC' | 'LATAM' }> = [
  { slot: 'A', label: 'Sam', location: 'EMEA' },
  { slot: 'B', label: 'Mark', location: 'APAC' },
  { slot: 'C', label: 'Paige', location: 'EMEA' },
]

function uid() {
  return Math.random().toString(36).slice(2, 10)
}

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  })
  if (!res.ok) {
    throw new Error(`Request failed: ${res.status} ${res.statusText}`)
  }
  return (await res.json()) as T
}

function n(value: number | undefined): number {
  if (!Number.isFinite(value ?? NaN)) return 0
  return Number(value)
}

function formatSecondsFromMs(ms: number | undefined): string {
  return `${(n(ms) / 1000).toFixed(3)} s`
}

function formatUsd(value: number | undefined): string {
  const amount = n(value)
  let digits = 2
  if (amount !== 0 && amount < 0.0001) {
    digits = 8
  } else if (amount !== 0 && amount < 0.01) {
    digits = 6
  }
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(amount)
}

function normalizeAssistantMeta(meta: any): AssistantMeta {
  // Normalize backend payloads (and older localStorage snapshots) into one stable shape.
  const fullEvents = Array.isArray(meta?.full_activity_events)
    ? meta.full_activity_events
    : Array.isArray(meta?.activity_events)
      ? meta.activity_events
      : []
  return {
    source: meta?.source === 'cache' ? 'cache' : 'llm',
    latency_ms: n(meta?.latency_ms),
    estimated_cost_usd: n(meta?.estimated_cost_usd),
    token_total: n(meta?.token_total),
    similarity_score: n(meta?.similarity_score),
    model_rationale: typeof meta?.model_rationale === 'string' ? meta.model_rationale : undefined,
    cache_write_status: typeof meta?.cache_write_status === 'string' ? meta.cache_write_status : undefined,
    cache_write_reason: typeof meta?.cache_write_reason === 'string' ? meta.cache_write_reason : undefined,
    rag_used: Boolean(meta?.rag_used),
    tool_events: Array.isArray(meta?.tool_events) ? meta.tool_events : [],
    activity_events: keepActivityAfterCompletion(fullEvents),
    full_activity_events: fullEvents,
    timing: {
      cache_lookup_ms: n(meta?.timing?.cache_lookup_ms),
      retrieval_ms: n(meta?.timing?.retrieval_ms),
      llm_generation_ms: n(meta?.timing?.llm_generation_ms),
      post_processing_ms: n(meta?.timing?.post_processing_ms),
      total_ms: n(meta?.timing?.total_ms),
    },
  }
}

function normalizeStoredUsers(raw: DemoUser[]): DemoUser[] {
  return raw.map((u, idx) => ({
    ...u,
    slot: USER_SLOTS[idx].slot,
    label: USER_SLOTS[idx].label,
    location: (u.location as DemoUser['location']) ?? USER_SLOTS[idx].location,
    messages: Array.isArray(u.messages)
      ? u.messages.map((m) => ({
          ...m,
          meta: m.meta ? normalizeAssistantMeta(m.meta) : undefined,
        }))
      : [],
  }))
}

function storageDecisionLabel(status?: string): string {
  if (!status) return 'Storage: Unknown'
  if (status === 'served_from_cache') return 'Storage: Served'
  if (status === 'stored_by_llm_tool_primary') return 'Storage: Primary'
  if (status === 'not_written') return 'Storage: Skipped'
  if (status === 'stored_to_cache') return 'Storage: Stored'
  if (status === 'already_in_cache') return 'Storage: Exists'
  return `Storage: ${status}`
}

function storageBadgeVariant(status?: string): 'success' | 'warning' | 'outline' {
  if (status === 'served_from_cache' || status === 'stored_by_llm_tool_primary' || status === 'stored_to_cache') {
    return 'success'
  }
  if (status === 'not_written') {
    return 'warning'
  }
  return 'outline'
}

function prettifyReason(reason?: string): string {
  if (!reason) return ''
  return reason.replaceAll('_', ' ')
}

function storageExplanation(status?: string, reason?: string, rationale?: string): string | null {
  let base = ''
  if (status === 'served_from_cache') {
    base = 'Answer was served from semantic cache, so no new storage action was needed.'
  } else if (status === 'stored_by_llm_tool_primary') {
    base = 'Model explicitly cached this answer for semantic reuse.'
  } else if (status === 'not_written') {
    base = rationale
      ? 'Model skipped storage for this answer.'
      : 'Model skipped storage and did not return a rationale.'
  } else if (status === 'stored_to_cache') {
    base = 'Answer was stored in semantic cache.'
  } else if (status === 'already_in_cache') {
    base = 'An equivalent cached answer already existed.'
  }
  if (rationale) {
    return base ? `${base} Rationale: ${rationale}` : `Rationale: ${rationale}`
  }
  if (base) {
    return base
  }
  if (reason) {
    return `Reason: ${prettifyReason(reason)}`
  }
  return null
}

function keepActivityAfterCompletion(events: string[]): string[] {
  // Keep only workshop-relevant highlights in the collapsed live-activity view.
  return events.filter((event) => {
    if (event.startsWith('RAG chunk:')) return true
    if (event.startsWith('Called `')) return true
    if (event.includes('` result:')) return true
    return false
  })
}

export default function App() {
  const [users, setUsers] = useState<DemoUser[]>([])
  const [selectedSlot, setSelectedSlot] = useState<'A' | 'B' | 'C'>('A')
  const [loadingInit, setLoadingInit] = useState(true)
  const [sending, setSending] = useState(false)
  const [input, setInput] = useState('')
  const [cacheEnabled, setCacheEnabled] = useState(false)
  const [metricsMode, setMetricsMode] = useState<'active' | 'cumulative'>('active')

  const [activeMetrics, setActiveMetrics] = useState<SessionMetrics | null>(null)
  const [cumulativeMetrics, setCumulativeMetrics] = useState<CumulativeMetrics | null>(null)
  const [ragStatus, setRagStatus] = useState<RagStatus | null>(null)
  const [threshold, setThreshold] = useState(0.7)
  const [thresholdSaving, setThresholdSaving] = useState(false)
  const [cacheEntries, setCacheEntries] = useState<CacheEntry[]>([])
  const [selectedCacheEntryId, setSelectedCacheEntryId] = useState<string | null>(null)
  const [similarityA, setSimilarityA] = useState('how many vacation days do i get')
  const [similarityB, setSimilarityB] = useState('how many days off do i get')
  const [similarityModelOptions, setSimilarityModelOptions] = useState<string[]>([
    'text-embedding-3-small',
    'text-embedding-3-large',
    'text-embedding-ada-002',
  ])
  const [similarityModel, setSimilarityModel] = useState('text-embedding-ada-002')
  const [similarityResult, setSimilarityResult] = useState<SimilarityResult | null>(null)
  const [similarityLoading, setSimilarityLoading] = useState(false)
  const [toast, setToast] = useState<string>('')
  const thresholdSaveTimerRef = useRef<number | null>(null)

  const activeUser = useMemo(() => users.find((u) => u.slot === selectedSlot) ?? null, [users, selectedSlot])
  const selectedCacheEntry = useMemo(
    () => cacheEntries.find((entry) => entry.entry_id === selectedCacheEntryId) ?? null,
    [cacheEntries, selectedCacheEntryId],
  )

  useEffect(() => {
    // Bootstrap user/session state from localStorage; create new sessions if absent.
    const run = async () => {
      setLoadingInit(true)
      try {
        const rawUsers = localStorage.getItem(STORAGE_USERS_KEY)
        const rawSelected = localStorage.getItem(STORAGE_SELECTED_KEY)
        if (rawUsers) {
          const parsed = JSON.parse(rawUsers) as DemoUser[]
          if (Array.isArray(parsed) && parsed.length === 3) {
            const normalized = normalizeStoredUsers(parsed)
            setUsers(normalized)
            if (rawSelected === 'A' || rawSelected === 'B' || rawSelected === 'C') {
              setSelectedSlot(rawSelected)
            }
            setLoadingInit(false)
            return
          }
        }

        const sessions = await Promise.all(
          USER_SLOTS.map(async () => {
            return api<{ user_id: string; session_id: string }>('/session/new', { method: 'POST' })
          }),
        )
        const seeded: DemoUser[] = USER_SLOTS.map((slot, idx) => ({
          slot: slot.slot,
          label: slot.label,
          location: slot.location,
          user_id: sessions[idx].user_id,
          session_id: sessions[idx].session_id,
          messages: [],
        }))
        setUsers(seeded)
      } catch (error) {
        setToast(error instanceof Error ? error.message : 'Failed to initialize users')
      } finally {
        setLoadingInit(false)
      }
    }
    void run()
  }, [])

  useEffect(() => {
    if (users.length === 3) {
      localStorage.setItem(STORAGE_USERS_KEY, JSON.stringify(users))
    }
  }, [users])

  useEffect(() => {
    localStorage.setItem(STORAGE_SELECTED_KEY, selectedSlot)
  }, [selectedSlot])

  const refreshPanelData = async (sessionId?: string) => {
    try {
      const [cum, rag, thr, entries, session] = await Promise.all([
        api<CumulativeMetrics>('/metrics/cumulative'),
        api<RagStatus>('/admin/rag/status'),
        api<{ similarity_threshold: number }>('/admin/cache-threshold'),
        api<{ items: CacheEntry[] }>('/admin/cache/entries?limit=10'),
        sessionId ? api<SessionMetrics>(`/metrics/session/${sessionId}`) : Promise.resolve(null),
      ])
      setCumulativeMetrics(cum)
      setRagStatus(rag)
      setThreshold(n(thr.similarity_threshold))
      setCacheEntries(entries.items ?? [])
      setActiveMetrics(session)
    } catch (error) {
      setToast(error instanceof Error ? error.message : 'Failed to refresh dashboard')
    }
  }

  useEffect(() => {
    if (!activeUser) return
    void refreshPanelData(activeUser.session_id)
  }, [activeUser?.session_id])

  useEffect(
    () => () => {
      if (thresholdSaveTimerRef.current !== null) {
        window.clearTimeout(thresholdSaveTimerRef.current)
      }
    },
    [],
  )

  useEffect(() => {
    const loadSimilarityModels = async () => {
      try {
        const payload = await api<SimilarityModelsResponse>('/admin/cache/similarity/models')
        if (Array.isArray(payload.models) && payload.models.length > 0) {
          setSimilarityModelOptions(payload.models)
          setSimilarityModel(payload.default_model || payload.models[0])
        }
      } catch {
        // Keep current selector values if models endpoint is temporarily unavailable.
      }
    }
    void loadSimilarityModels()
  }, [])

  const updateUser = (slot: DemoUser['slot'], updater: (u: DemoUser) => DemoUser) => {
    setUsers((prev) => prev.map((u) => (u.slot === slot ? updater(u) : u)))
  }

  const updateMessage = (
    slot: DemoUser['slot'],
    messageId: string,
    updater: (m: ChatMessage) => ChatMessage,
  ) => {
    updateUser(slot, (u) => ({
      ...u,
      messages: u.messages.map((m) => (m.id === messageId ? updater(m) : m)),
    }))
  }

  const onSend = async () => {
    if (!activeUser || !input.trim() || sending) return
    const prompt = input.trim()
    setInput('')
    setSending(true)

    const userMsg: ChatMessage = {
      id: `u-${uid()}`,
      role: 'user',
      text: prompt,
      ts: new Date().toISOString(),
    }
    const assistantId = `a-${uid()}`
    const pendingAssistantMsg: ChatMessage = {
      id: assistantId,
      role: 'assistant',
      text: 'Working...',
      ts: new Date().toISOString(),
      meta: {
        source: 'llm',
        latency_ms: 0,
        estimated_cost_usd: 0,
        token_total: 0,
        similarity_score: 0,
        rag_used: false,
        tool_events: [],
        activity_events: [],
        full_activity_events: [],
        cache_write_status: undefined,
        cache_write_reason: undefined,
        timing: {
          cache_lookup_ms: 0,
          retrieval_ms: 0,
          llm_generation_ms: 0,
          post_processing_ms: 0,
          total_ms: 0,
        },
      },
    }
    updateUser(activeUser.slot, (u) => ({ ...u, messages: [...u.messages, userMsg, pendingAssistantMsg] }))

    try {
      const payload = {
        prompt,
        user_id: activeUser.user_id,
        session_id: activeUser.session_id,
        cache_enabled: cacheEnabled,
        cache_scope: 'global',
        location: activeUser.location,
      }

      const streamRes = await fetch('/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      if (!streamRes.ok || !streamRes.body) {
        throw new Error(`Stream failed: ${streamRes.status} ${streamRes.statusText}`)
      }

      const reader = streamRes.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      let sawFinal = false
      let streamErrorMessage: string | null = null

      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const chunks = buffer.split('\n\n')
        buffer = chunks.pop() ?? ''

        for (const chunk of chunks) {
          const dataLine = chunk
            .split('\n')
            .map((line) => line.trim())
            .find((line) => line.startsWith('data:'))
          if (!dataLine) continue
          const raw = dataLine.slice(5).trim()
          if (!raw) continue

          let evt: any
          try {
            evt = JSON.parse(raw)
          } catch {
            continue
          }

          if (evt.type === 'stage' && typeof evt.message === 'string') {
            // Stage-level progress (cache lookup, retrieval, llm, storage, total).
            updateMessage(activeUser.slot, assistantId, (m) => ({
              ...m,
              text: 'Working...',
              meta: m.meta
                ? {
                    ...m.meta,
                    activity_events: [...m.meta.activity_events, evt.message],
                    full_activity_events: [...m.meta.full_activity_events, evt.message],
                  }
                : m.meta,
            }))
          } else if (evt.type === 'rag_chunk' && typeof evt.message === 'string') {
            // Retrieval previews shown in "Live Activity".
            updateMessage(activeUser.slot, assistantId, (m) => ({
              ...m,
              meta: m.meta
                ? {
                    ...m.meta,
                    activity_events: [...m.meta.activity_events, `RAG chunk: ${evt.message}`],
                    full_activity_events: [...m.meta.full_activity_events, `RAG chunk: ${evt.message}`],
                  }
                : m.meta,
            }))
          } else if (evt.type === 'tool' && typeof evt.message === 'string') {
            // Tool-call trace emitted by backend (`cache_response` / fallback tool).
            updateMessage(activeUser.slot, assistantId, (m) => ({
              ...m,
              meta: m.meta
                ? {
                    ...m.meta,
                    activity_events: [...m.meta.activity_events, evt.message],
                    full_activity_events: [...m.meta.full_activity_events, evt.message],
                  }
                : m.meta,
            }))
          } else if (evt.type === 'final' && evt.response?.result) {
            // Final response snapshot with canonical timings/cost/source.
            const r = evt.response.result
            sawFinal = true
            updateMessage(activeUser.slot, assistantId, (m) => {
              const fullActivity = m.meta?.full_activity_events ?? m.meta?.activity_events ?? []
              return {
                ...m,
                text: r.answer,
                meta: {
                  source: r.source,
                  latency_ms: n(r.latency_ms),
                  estimated_cost_usd: n(r.estimated_cost_usd),
                  token_total: n(r.token_usage?.total_tokens),
                  similarity_score: n(r.similarity_score),
                  model_rationale: typeof r.model_rationale === 'string' ? r.model_rationale : undefined,
                  cache_write_status: typeof r.cache_write_status === 'string' ? r.cache_write_status : undefined,
                  cache_write_reason: typeof r.cache_write_reason === 'string' ? r.cache_write_reason : undefined,
                  rag_used: Boolean(r.rag_used),
                  tool_events: Array.isArray(r.tool_events) ? r.tool_events : [],
                  activity_events: keepActivityAfterCompletion(fullActivity),
                  full_activity_events: fullActivity,
                  timing: {
                    cache_lookup_ms: n(r.cache_lookup_ms),
                    retrieval_ms: n(r.retrieval_ms),
                    llm_generation_ms: n(r.llm_generation_ms),
                    post_processing_ms: n(r.post_processing_ms),
                    total_ms: n(r.total_ms || r.latency_ms),
                  },
                },
              }
            })
          } else if (evt.type === 'error') {
            const msg = String(evt.message ?? 'stream error')
            streamErrorMessage = msg
            updateMessage(activeUser.slot, assistantId, (m) => ({
              ...m,
              text: `Error: ${msg}`,
            }))
          }
        }
      }

      if (streamErrorMessage) {
        setToast(streamErrorMessage)
        return
      }
      if (!sawFinal) {
        throw new Error('Stream ended without final response')
      }
      await refreshPanelData(activeUser.session_id)
    } catch (error) {
      updateMessage(activeUser.slot, assistantId, (m) => ({
        ...m,
        text: `Error: ${error instanceof Error ? error.message : 'Chat request failed'}`,
      }))
      setToast(error instanceof Error ? error.message : 'Chat request failed')
    } finally {
      setSending(false)
    }
  }

  const callAdminAction = async (label: string, fn: () => Promise<void>) => {
    try {
      await fn()
      setToast(`${label} complete`)
      if (activeUser) {
        await refreshPanelData(activeUser.session_id)
      }
    } catch (error) {
      setToast(error instanceof Error ? error.message : `${label} failed`)
    }
  }

  const onThresholdChange = (next: number) => {
    const clamped = Math.max(0, Math.min(1, next))
    setThreshold(clamped)
    if (thresholdSaveTimerRef.current !== null) {
      window.clearTimeout(thresholdSaveTimerRef.current)
    }
    setThresholdSaving(true)
    thresholdSaveTimerRef.current = window.setTimeout(async () => {
      try {
        await api('/admin/cache-threshold', {
          method: 'POST',
          body: JSON.stringify({ similarity_threshold: clamped }),
        })
      } catch (error) {
        setToast(error instanceof Error ? error.message : 'Failed to update threshold')
      } finally {
        setThresholdSaving(false)
      }
    }, 250)
  }

  const computeSimilarity = async () => {
    if (!similarityA.trim() || !similarityB.trim() || similarityLoading) return
    setSimilarityLoading(true)
    try {
      const result = await api<SimilarityResult>('/admin/cache/similarity', {
        method: 'POST',
        body: JSON.stringify({
          phrase_a: similarityA.trim(),
          phrase_b: similarityB.trim(),
          embedding_model: similarityModel,
        }),
      })
      setSimilarityResult(result)
    } catch (error) {
      setToast(error instanceof Error ? error.message : 'Similarity calculation failed')
    } finally {
      setSimilarityLoading(false)
    }
  }

  const resetUsers = async () => {
    const sessions = await Promise.all(
      USER_SLOTS.map(async () => api<{ user_id: string; session_id: string }>('/session/new', { method: 'POST' })),
    )
    setUsers((prev) =>
      prev.map((u, idx) => ({
        ...u,
        location: USER_SLOTS[idx].location,
        user_id: sessions[idx].user_id,
        session_id: sessions[idx].session_id,
        messages: [],
      })),
    )
  }

  const onReset = async () => {
    await callAdminAction('Reset workshop', async () => {
      await api('/admin/workshop/reset?reseed=false', { method: 'POST' })
      await resetUsers()
    })
  }

  const panelMetrics = metricsMode === 'active' ? activeMetrics : cumulativeMetrics

  return (
    <div className="mx-auto flex h-screen max-w-[1440px] flex-col p-4 md:p-6">
      <header className="mb-4 flex items-center justify-between gap-3">
        <div>
          <h1 className="text-3xl font-semibold tracking-tight">HR Semantic Cache Demo</h1>
          <p className="text-sm text-muted">Unified chat + control plane with per-response source and timing visibility.</p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="outline" onClick={() => window.open('/workshop', '_blank', 'noopener,noreferrer')}>
            Workshop Guide
          </Button>
          <Button variant="outline" onClick={() => window.open('/workshop/part-3', '_blank', 'noopener,noreferrer')}>
            Build Cache Tasks
          </Button>
          <Button variant={metricsMode === 'active' ? 'default' : 'outline'} onClick={() => setMetricsMode('active')}>
            Active Metrics
          </Button>
          <Button variant={metricsMode === 'cumulative' ? 'default' : 'outline'} onClick={() => setMetricsMode('cumulative')}>
            Cumulative Metrics
          </Button>
        </div>
      </header>

      {toast ? (
        <Card className="mb-4 border-[#b5c7eb] bg-[#eef4ff] p-3 text-sm text-[#1f3b75]">
          <div className="flex items-center justify-between">
            <span>{toast}</span>
            <Button variant="ghost" onClick={() => setToast('')}>
              Dismiss
            </Button>
          </div>
        </Card>
      ) : null}

      <div className="mb-4 flex flex-wrap gap-2">
        {users.map((u) => (
          <Button
            key={u.slot}
            disabled={sending}
            variant={u.slot === selectedSlot ? 'default' : 'outline'}
            onClick={() => setSelectedSlot(u.slot)}
          >
            {u.label}
          </Button>
        ))}
      </div>

      <div className="min-h-0 flex-1 grid grid-cols-1 gap-4 xl:grid-cols-[2fr_1fr]">
        <Card className="flex min-h-0 flex-col gap-3">
          <div className="mb-1 flex items-center justify-between">
            <div className="text-sm text-muted">
              Active: <span className="font-medium text-text">{activeUser?.label ?? '-'}</span>{' '}
              <span className="text-xs text-muted">({activeUser?.session_id ?? '-'})</span>{' '}
              <span className="text-xs text-muted">[{activeUser?.location ?? '-'}]</span>
            </div>
            <div className="flex items-center gap-2">
              <Badge variant={cacheEnabled ? 'success' : 'warning'}>{cacheEnabled ? 'Semantic Cache ON' : 'Semantic Cache OFF'}</Badge>
              <Button variant="outline" onClick={() => setCacheEnabled((v) => !v)}>
                Toggle Cache
              </Button>
            </div>
          </div>

          <div className="min-h-0 flex-1 space-y-3 overflow-y-auto rounded-lg border border-border p-3">
            {loadingInit ? <div className="text-sm text-muted">Initializing users...</div> : null}
            {!loadingInit && (activeUser?.messages.length ?? 0) === 0 ? (
              <div className="text-sm text-muted">No messages yet. Ask an HR policy question to begin.</div>
            ) : null}
            {activeUser?.messages.map((m) => (
              <div key={m.id} className={m.role === 'user' ? 'ml-8' : 'mr-8'}>
                <div
                  className={
                    m.role === 'user'
                      ? 'rounded-xl border border-border bg-[#eef4ff] p-3'
                      : 'rounded-xl border border-border bg-[#f8fbff] p-3'
                  }
                >
                  <div className="whitespace-pre-wrap text-sm leading-relaxed">{m.text}</div>
                  {m.meta ? (
                    <div className="mt-3 space-y-2 border-t border-border pt-2 text-xs text-muted">
                      <div className="flex flex-wrap items-center gap-2">
                        <Badge variant={m.meta.source === 'cache' ? 'success' : 'warning'}>
                          {m.meta.source === 'cache' ? 'From Cache' : 'From LLM'}
                        </Badge>
                        <Badge variant={storageBadgeVariant(m.meta.cache_write_status)}>
                          {storageDecisionLabel(m.meta.cache_write_status)}
                        </Badge>
                        <span>Latency: {formatSecondsFromMs(m.meta.latency_ms)}</span>
                        <span>Cost: {formatUsd(m.meta.estimated_cost_usd)}</span>
                      </div>
                      <details className="rounded-md border border-border/70 bg-[#f7faff] p-2">
                        <summary className="cursor-pointer select-none font-medium text-text">Response Details</summary>
                        <div className="mt-2 space-y-2">
                          <div className="flex flex-wrap items-center gap-3 text-[11px]">
                            <span>Tokens: {m.meta.token_total}</span>
                            <span>Similarity: {m.meta.similarity_score.toFixed(2)}</span>
                          </div>
                          {storageExplanation(m.meta.cache_write_status, m.meta.cache_write_reason, m.meta.model_rationale) ? (
                            <div className="rounded-md border border-border/70 bg-[#ffffff] px-2 py-1 text-[11px]">
                              Why this storage decision:{' '}
                              {storageExplanation(m.meta.cache_write_status, m.meta.cache_write_reason, m.meta.model_rationale)}
                            </div>
                          ) : null}
                          <div className="grid grid-cols-2 gap-2 text-[11px] md:grid-cols-5">
                            <div>Lookup: {formatSecondsFromMs(m.meta.timing.cache_lookup_ms)}</div>
                            <div>Retrieval: {formatSecondsFromMs(m.meta.timing.retrieval_ms)}</div>
                            <div>LLM: {formatSecondsFromMs(m.meta.timing.llm_generation_ms)}</div>
                            <div>Post: {formatSecondsFromMs(m.meta.timing.post_processing_ms)}</div>
                            <div>Total: {formatSecondsFromMs(m.meta.timing.total_ms)}</div>
                          </div>
                          {(m.meta.full_activity_events ?? []).length > 0 ? (
                            <div className="rounded-md border border-border/70 bg-[#ffffff] p-2">
                              <div className="mb-1 font-medium text-text">Live Activity</div>
                              {(m.meta.activity_events ?? []).length > 0 ? (
                                <ul className="list-disc space-y-1 pl-5">
                                  {(m.meta.activity_events ?? []).slice(-3).map((event, idx) => (
                                    <li key={`${m.id}-live-${idx}`}>{event}</li>
                                  ))}
                                </ul>
                              ) : (
                                <div className="text-[11px] text-muted">No live highlights for this response.</div>
                              )}
                              {(m.meta.activity_events ?? []).length > 3 ? (
                                <div className="mt-1 text-[11px] text-muted">
                                  Showing latest 3 of {(m.meta.activity_events ?? []).length} events.
                                </div>
                              ) : null}
                              <details className="mt-2">
                                <summary className="cursor-pointer select-none">View Full Activity Log</summary>
                                <ul className="mt-2 list-disc space-y-1 pl-5">
                                  {(m.meta.full_activity_events ?? []).map((event, idx) => (
                                    <li key={`${m.id}-tool-${idx}`}>{event}</li>
                                  ))}
                                </ul>
                              </details>
                            </div>
                          ) : null}
                        </div>
                      </details>
                    </div>
                  ) : null}
                </div>
              </div>
            ))}
            {sending ? <div className="text-sm text-muted">Thinking...</div> : null}
          </div>

          <div className="flex gap-2">
            <input
              className="flex-1 rounded-lg border border-border bg-[#ffffff] px-4 py-2 text-sm text-text outline-none focus:border-accent"
              placeholder="Ask an HR policy question..."
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault()
                  void onSend()
                }
              }}
            />
            <Button disabled={sending || !input.trim()} onClick={() => void onSend()}>
              Send
            </Button>
          </div>
        </Card>

        <div className="min-h-0 space-y-4 overflow-y-auto pr-1">
          <Card className="space-y-2">
            <h2 className="text-sm font-semibold text-text">Metrics ({metricsMode})</h2>
            <div className="grid grid-cols-2 gap-2 text-xs">
              <Card className="p-2">
                <div className="text-muted">Requests</div>
                <div className="text-lg font-semibold">{panelMetrics?.request_count ?? 0}</div>
              </Card>
              <Card className="p-2">
                <div className="text-muted">LLM Calls</div>
                <div className="text-lg font-semibold">{panelMetrics?.llm_call_count ?? 0}</div>
              </Card>
              <Card className="p-2">
                <div className="text-muted">Cache Served</div>
                <div className="text-lg font-semibold">{panelMetrics?.cache_served_count ?? 0}</div>
              </Card>
              <Card className="p-2">
                <div className="text-muted">Avg Latency</div>
                <div className="text-lg font-semibold">{formatSecondsFromMs(panelMetrics?.avg_latency_ms)}</div>
              </Card>
              <Card className="p-2">
                <div className="text-muted">Total Cost</div>
                <div className="text-lg font-semibold">{formatUsd(panelMetrics?.total_cost_usd)}</div>
              </Card>
              <Card className="p-2">
                <div className="text-muted">Actual Saved</div>
                <div className="text-lg font-semibold">{formatUsd(panelMetrics?.actual_saved_usd)}</div>
              </Card>
            </div>
          </Card>

          <details className="rounded-xl border border-border bg-[#f7faff]/90 p-3" open={false}>
            <summary className="cursor-pointer select-none text-sm font-semibold text-text">
              Advanced Controls (Admin, Similarity, Cache Inspector)
            </summary>
            <div className="mt-3 space-y-4">
              <Card className="space-y-2">
                <h2 className="text-sm font-semibold">Admin Controls</h2>
                <div className="flex flex-wrap gap-2">
                  <Button onClick={() => void onReset()}>Reset Workshop</Button>
                </div>
                <div className="flex flex-wrap gap-2">
                  <Button
                    variant={ragStatus?.enabled ? 'default' : 'outline'}
                    onClick={() =>
                      void callAdminAction(ragStatus?.enabled ? 'Disable RAG' : 'Enable RAG', async () => {
                        await api('/admin/rag/config', {
                          method: 'POST',
                          body: JSON.stringify({ enabled: !ragStatus?.enabled }),
                        })
                      })
                    }
                  >
                    {ragStatus?.enabled ? 'Disable RAG' : 'Enable RAG'}
                  </Button>
                  <Button
                    variant="outline"
                    onClick={() =>
                      void callAdminAction('Reindex RAG', async () => {
                        await api('/admin/rag/reindex', { method: 'POST' })
                      })
                    }
                  >
                    Reindex HR Policies
                  </Button>
                </div>
                <div className="text-xs text-muted">
                  RAG: <span className="text-text">{ragStatus?.enabled ? 'enabled' : 'disabled'}</span> | backend{' '}
                  <span className="text-text">{ragStatus?.backend ?? '-'}</span> | chunks{' '}
                  <span className="text-text">{ragStatus?.indexed_chunks ?? 0}</span>
                </div>
                <div className="text-xs">
                  <a
                    href="/admin/hr-policies"
                    target="_blank"
                    rel="noreferrer"
                    className="text-[#2563eb] underline underline-offset-2 hover:text-[#1f55c9]"
                  >
                    View HR Policies
                  </a>
                </div>
              </Card>

              <Card className="space-y-2">
                <h2 className="text-sm font-semibold">Cache Threshold</h2>
                <div className="space-y-2">
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.01}
                    value={threshold}
                    onChange={(e) => onThresholdChange(Number(e.target.value))}
                    className="w-full accent-[#2563eb]"
                  />
                  <div className="flex items-center justify-between text-xs text-muted">
                    <span>0.00</span>
                    <span>
                      {threshold.toFixed(2)} {thresholdSaving ? '(saving...)' : ''}
                    </span>
                    <span>1.00</span>
                  </div>
                </div>
              </Card>

              <Card className="space-y-2">
                <h2 className="text-sm font-semibold">Semantic Similarity</h2>
                <select
                  className="w-full rounded-xl border border-border bg-[#ffffff] px-3 py-2 text-sm text-text"
                  value={similarityModel}
                  onChange={(e) => setSimilarityModel(e.target.value)}
                >
                  {similarityModelOptions.map((model) => (
                    <option key={model} value={model}>
                      {model}
                    </option>
                  ))}
                </select>
                <input
                  className="w-full rounded-xl border border-border bg-[#ffffff] px-3 py-2 text-sm"
                  placeholder="Phrase A"
                  value={similarityA}
                  onChange={(e) => setSimilarityA(e.target.value)}
                />
                <input
                  className="w-full rounded-xl border border-border bg-[#ffffff] px-3 py-2 text-sm"
                  placeholder="Phrase B"
                  value={similarityB}
                  onChange={(e) => setSimilarityB(e.target.value)}
                />
                <div className="flex items-center gap-2">
                  <Button variant="outline" disabled={similarityLoading || !similarityA.trim() || !similarityB.trim()} onClick={() => void computeSimilarity()}>
                    {similarityLoading ? 'Calculating...' : 'Calculate'}
                  </Button>
                  {similarityResult ? (
                    <div className="text-xs text-muted">
                      Score: <span className="text-text">{similarityResult.similarity.toFixed(3)}</span> | method:{' '}
                      <span className="text-text">{similarityResult.method}</span> | model:{' '}
                      <span className="text-text">{similarityResult.embedding_model ?? similarityModel}</span>
                    </div>
                  ) : null}
                </div>
              </Card>

              <Card className="space-y-2">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold">Cache Entries</h2>
                  <Button variant="ghost" onClick={() => void refreshPanelData(activeUser?.session_id)}>
                    Refresh
                  </Button>
                </div>
                <div className="max-h-64 overflow-auto rounded-lg border border-border">
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="bg-[#eef4ff] text-muted">
                        <th className="px-2 py-1 text-left">Prompt</th>
                        <th className="px-2 py-1 text-left">Why</th>
                      </tr>
                    </thead>
                    <tbody>
                      {cacheEntries.map((e) => {
                        const selected = e.entry_id === selectedCacheEntryId
                        return (
                          <tr
                            key={e.entry_id}
                            className={`cursor-pointer border-t border-border ${selected ? 'bg-[#e8f0ff]' : ''}`}
                            onClick={() =>
                              setSelectedCacheEntryId((current) => (current === e.entry_id ? null : e.entry_id))
                            }
                          >
                            <td className="px-2 py-1">{e.prompt.slice(0, 100)}</td>
                            <td className="px-2 py-1 text-muted">{e.model_rationale?.slice(0, 90) ?? 'No rationale'}</td>
                          </tr>
                        )
                      })}
                      {cacheEntries.length === 0 ? (
                        <tr>
                          <td className="px-2 py-2 text-muted" colSpan={2}>
                            No entries.
                          </td>
                        </tr>
                      ) : null}
                    </tbody>
                  </table>
                </div>
                <div className="rounded-lg border border-border bg-[#f8fbff] p-2 text-xs">
                  {selectedCacheEntry ? (
                    <div className="space-y-2">
                      <div className="font-medium text-text">Cached Answer</div>
                      <div className="text-muted">Prompt: {selectedCacheEntry.prompt}</div>
                      <div className="whitespace-pre-wrap text-text">{selectedCacheEntry.answer}</div>
                    </div>
                  ) : (
                    <div className="text-muted">Click a cache row to view its cached answer.</div>
                  )}
                </div>
              </Card>
            </div>
          </details>
        </div>
      </div>
    </div>
  )
}
