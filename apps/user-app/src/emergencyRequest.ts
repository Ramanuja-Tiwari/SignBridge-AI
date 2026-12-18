export const sessionsUrl = 'http://127.0.0.1:8000/sessions/'
export const presets = ['I need medical help', 'I am in danger', 'I need an ISL interpreter']

export type Target = { citizenId: string; sessionId: string }
export type Status = 'waiting' | 'active' | 'ended'
type Pending = { citizenId: string; key: string; hasText: boolean; text?: string }
export type RequestState =
  | { phase: 'ready' | 'rejected'; reason?: string }
  | { phase: 'sending' | 'unknown' | 'conflict'; pending: Pending; reason?: string }
  | { phase: 'saved'; target: Target; status?: Status }

const slot = 'signbridge.simulatedSOS.v1'
const uuid = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i

function restore(): RequestState {
  const record = JSON.parse(sessionStorage.getItem(slot) ?? 'null')
  if (!record) return { phase: 'ready' }
  const { citizenId, sessionId, key, hasText } = record
  if (typeof citizenId === 'string' && citizenId.trim()) {
    if (typeof sessionId === 'string' && uuid.test(sessionId)) {
      return { phase: 'saved', target: { citizenId, sessionId } }
    }
    if (typeof key === 'string' && uuid.test(key) && typeof hasText === 'boolean') {
      return { phase: 'unknown', pending: { citizenId, key, hasText } }
    }
  }
  throw new Error('Invalid recovery details')
}

export function sessionStatus(row: unknown, target: Target): Status {
  if (row && typeof row === 'object' &&
      'session_id' in row && row.session_id === target.sessionId &&
      'citizen_id' in row && row.citizen_id === target.citizenId &&
      'status' in row && (row.status === 'waiting' || row.status === 'active' || row.status === 'ended')) {
    return row.status
  }
  throw new Error('Session details could not be verified.')
}

// The synchronous state is the lock. React may not have rendered the last tap yet.
export class EmergencyRequest {
  state: RequestState = { phase: 'ready' }
  memoryOnly = false

  constructor() {
    try {
      this.state = restore()
    } catch {
      this.memoryOnly = true
    }
  }

  private update(next: RequestState, notify: (state: RequestState) => void) {
    this.state = next
    try {
      if ('pending' in next) {
        const { citizenId, key, hasText } = next.pending
        sessionStorage.setItem(slot, JSON.stringify({ citizenId, key, hasText }))
      } else if (next.phase === 'saved') {
        sessionStorage.setItem(slot, JSON.stringify(next.target))
      } else {
        sessionStorage.removeItem(slot)
      }
    } catch {
      this.memoryOnly = true
    }
    notify(next)
  }

  join(target: Target, status: Status, notify: (state: RequestState) => void) {
    if (this.state.phase === 'ready' || this.state.phase === 'rejected') {
      this.update({ phase: 'saved', target, status }, notify)
    }
  }

  reset(notify: (state: RequestState) => void) {
    if (this.state.phase !== 'sending') this.update({ phase: 'ready' }, notify)
  }

  async submit(identity: string, description: string, notify: (state: RequestState) => void) {
    const state = this.state
    if (state.phase !== 'ready' && state.phase !== 'rejected' && state.phase !== 'unknown') return
    const retry = state.phase === 'unknown' ? state.pending : undefined
    const citizenId = retry?.citizenId ?? identity.trim()
    const text = retry ? retry.text ?? (retry.hasText ? description.trim() : '') : description.trim()
    if (!citizenId || (retry?.hasText && !text) || Array.from(text).length > 1000) {
      const reason = !citizenId ? 'Enter a test citizen ID below.' : 'Use up to 1,000 characters.'
      this.update(retry ? { phase: 'unknown', pending: retry, reason }
        : { phase: 'rejected', reason }, notify)
      return
    }

    let key: string
    try {
      key = retry?.key ?? crypto.randomUUID()
    } catch {
      this.update({ phase: 'rejected', reason: 'Cannot create a secure request key. Use localhost.' }, notify)
      return
    }
    const pending = Object.freeze({ citizenId, key, text, hasText: Boolean(text) })
    this.update({ phase: 'sending', pending }, notify)
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), 10000)
    let next: RequestState = { phase: 'unknown', pending }
    try {
      const response = await fetch(sessionsUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Idempotency-Key': key },
        body: JSON.stringify({ citizen_id: citizenId, initial_message: text }),
        signal: controller.signal,
      })
      if (response.status === 409) {
        next = { phase: 'conflict', pending }
      } else if (response.status === 400 || response.status === 422) {
        // A rejected retry cannot prove the earlier write failed.
        const reason = 'Server rejected this submission. Check the test ID and description.'
        next = retry ? { phase: 'unknown', pending, reason } : { phase: 'rejected', reason }
      } else if (response.status === 200 || response.status === 201) {
        const row = await response.json()
        const target = { citizenId, sessionId: row.session_id }
        const status = sessionStatus(row, target)
        if (typeof target.sessionId === 'string' && uuid.test(target.sessionId) &&
            row.initial_message === (text || null)) {
          next = { phase: 'saved', target, status }
        }
      }
    } catch {
      // Even a failed response read may follow a committed insert.
    } finally {
      clearTimeout(timer)
    }
    this.update(next, notify)
  }
}

export function appendPreset(draft: string, preset: string) {
  return draft.trim() ? draft + ' ' + preset : preset
}

export function sendDraft(socket: WebSocket | null, draft: string) {
  const text = draft.trim()
  if (!text || socket?.readyState !== WebSocket.OPEN) return false
  try {
    socket.send(JSON.stringify({ text }))
    return true
  } catch {
    return false
  }
}

export function advanceStatus(previous: Status | undefined, current: Status): Status {
  if (previous === 'ended' || (previous === 'active' && current === 'waiting')) return previous
  return current
}
