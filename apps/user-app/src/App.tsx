import { useEffect, useRef, useState } from 'react'
import './App.css'
import { Brand, Simulation, ConfirmDialog, Icon } from './components/Interface'
import EmergencyHome from './components/EmergencyHome'
import SessionHeader from './components/SessionHeader'
import SigningWorkspace from './components/SigningWorkspace'
import Conversation from './components/Conversation'
import {
  EmergencyRequest, advanceStatus, appendPreset, presets, sendDraft, sessionsUrl,
  sessionStatus, type RequestState, type Status, type Target,
} from './emergencyRequest'

type ChatMessage = {
  id: number
  sender: 'citizen' | 'operator'
  text: string
  time: string
}

async function verify(target: Target) {
  const response = await fetch(sessionsUrl + encodeURIComponent(target.sessionId), {
    cache: 'no-store', signal: AbortSignal.timeout(8000),
  })
  if (!response.ok) throw new Error('Cannot verify session. Check the ID and connection.')
  const row = await response.json()
  return { status: sessionStatus(row, target), accepted: Boolean(row.connected_at), description: typeof row.initial_message === 'string' ? row.initial_message : '' }
}

const desktop = window.matchMedia('(min-width: 960px)')

function App() {
  const [client] = useState(() => new EmergencyRequest())
  const [request, setRequest] = useState(client.state)
  const [initialMessage, setInitialMessage] = useState('')
  const [sessionId, setSessionId] = useState('')
  const [citizenId, setCitizenId] = useState('citizen_test_001')
  const [joinError, setJoinError] = useState('')
  const [joining, setJoining] = useState(false)
  const [accepted, setAccepted] = useState(false)
  const [status, setStatus] = useState<Status>()
  const [channel, setChannel] = useState<'offline' | 'connecting' | 'connected'>('offline')
  const [attempt, setAttempt] = useState(0)
  const [notice, setNotice] = useState('')
  const [draft, setDraft] = useState('')
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const socketRef = useRef<WebSocket | null>(null)
  const [wide, setWide] = useState(desktop.matches)
  const [signing, setSigning] = useState(false)
  const [confirm, setConfirm] = useState(false)
  const [description, setDescription] = useState('')
  const nextMessageId = useRef(1)
  const saved = request.phase === 'saved' ? request : undefined
  const connected = channel === 'connected'
  const canSend = connected && status === 'active'

  useEffect(() => {
    const resize = () => {
      setWide(desktop.matches)
      setSigning(false)
    }
    desktop.addEventListener('change', resize)
    return () => desktop.removeEventListener('change', resize)
  }, [])

  function addMessage(sender: ChatMessage['sender'], text: string) {
    const id = nextMessageId.current++
    const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    setMessages(previous => [...previous, { id, sender, text, time }])
  }

  // A reconnect only reads the session. A closed channel never clears a receipt.
  useEffect(() => {
    if (!saved || saved.status === 'ended') return
    const { target } = saved
    let disposed = false
    let socket: WebSocket | undefined
    let timeout: number | undefined
    let interval: number | undefined

    function stop(message: string) {
      if (disposed) return
      disposed = true
      clearTimeout(timeout)
      clearInterval(interval)
      if (socketRef.current === socket) socketRef.current = null
      socket?.close()
      setChannel('offline')
      setNotice(message)
    }

    function reconcile(current: Status) {
      if (disposed) return
      if (current === 'active') setAccepted(true)
      setStatus(previous => advanceStatus(previous, current))
      if (current === 'ended') stop('')
    }

    async function refresh() {
      try {
        const row = await verify(target)
        if (disposed) return
        if (row.accepted) setAccepted(true)
        setDescription(row.description)
        reconcile(row.status)
        if (!disposed) setNotice(previous => previous === 'Session status may be out of date.' ? '' : previous)
      } catch {
        if (!disposed) setNotice('Session status may be out of date.')
      }
    }

    async function connect() {
      if (disposed) return
      setChannel('connecting')
      setNotice('')
      try {
        const row = await verify(target)
        if (disposed) return
        if (row.accepted) setAccepted(true)
        setDescription(row.description)
        reconcile(row.status)
        if (disposed) return
        const path = encodeURIComponent(target.sessionId) + '/' + encodeURIComponent(target.citizenId)
        socket = new WebSocket('ws://127.0.0.1:8000/ws/user/' + path)
        socketRef.current = socket
        timeout = window.setTimeout(() => stop('Chat timed out.'), 8000)
        socket.onopen = () => {
          if (disposed) return
          clearTimeout(timeout)
          setChannel('connected')
          void refresh()
          interval = window.setInterval(refresh, 15000)
        }
        socket.onmessage = event => {
          if (disposed) return
          try {
            const incoming = JSON.parse(event.data)
            if (incoming.session_id && incoming.session_id !== target.sessionId) return
            if (incoming.type === 'emergency_accepted') reconcile('active')
            if (incoming.type === 'emergency_ended') reconcile('ended')
            if (incoming.type === 'operator_message') {
              const text = typeof incoming.data === 'string' ? incoming.data : incoming.data?.text
              if (typeof text === 'string' && text.trim()) addMessage('operator', text)
            }
          } catch {
            setNotice('Received an unreadable chat message.')
          }
        }
        socket.onerror = () => stop('Chat connection failed.')
        socket.onclose = () => stop('Chat disconnected.')
      } catch {
        stop('Cannot open chat. Check your connection and session details.')
      }
    }

    const start = window.setTimeout(connect, 0)
    return () => {
      disposed = true
      clearTimeout(start)
      clearTimeout(timeout)
      clearInterval(interval)
      if (socketRef.current === socket) socketRef.current = null
      socket?.close()
    }
  }, [saved, attempt])

  function update(next: RequestState) {
    if (next.phase !== 'sending') {
      requestAnimationFrame(() => document.querySelector<HTMLElement>('.workspace, .home h1')?.focus())
    }
    setRequest(next)
    setJoinError('')
    if (next.phase === 'saved') {
      if (next.status === 'active') setAccepted(true)
      setStatus(next.status)
      setInitialMessage('')
    }
  }

  async function join() {
    const target = { citizenId: citizenId.trim(), sessionId: sessionId.trim() }
    setJoining(true)
    const before = client.state
    try {
      const current = await verify(target)
      if (before === client.state) {
        setAccepted(current.accepted)
        setDescription(current.description)
        client.join(target, current.status, update)
      }
    } catch {
      if (before === client.state) setJoinError('Could not verify this session and citizen ID.')
    } finally {
      setJoining(false)
    }
  }

  function newRequest() {
    setConfirm(false)
    setSigning(false)
    setDescription('')
    client.reset(update)
    setSessionId('')
    setAccepted(false)
    setStatus(undefined)
    setChannel('offline')
    setMessages([])
    setDraft('')
    setInitialMessage('')
    setNotice('')
  }

  function sendMessage(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!canSend || !sendDraft(socketRef.current, draft)) {
      setNotice('Message not sent. Check the chat connection.')
      return
    }
    addMessage('citizen', draft.trim())
    setNotice('')
    setDraft('')
  }

  const ended = status === 'ended'
  const showSigning = !ended && (wide || signing)
  const separate = () => setConfirm(true)

  return <div className={saved ? 'citizen live' : 'citizen'}>
    <a className="skip" href="#main">Skip to emergency workspace</a>
    <header className="top"><div className="bar"><Brand/><Simulation/></div></header>
    {client.memoryOnly && <p className="notice" role="status">Tab recovery unavailable. Keep this page open and keep your session ID.</p>}
    {!saved ? <EmergencyHome request={request} text={initialMessage} change={setInitialMessage}
      separate={separate} send={text => void client.submit(citizenId, text, update)}>
      <form onSubmit={event => { event.preventDefault(); void join() }}>
        <label htmlFor="citizenId">Test citizen ID</label>
        <input id="citizenId" value={citizenId} required disabled={joining} onChange={e => setCitizenId(e.target.value)} />
        <label htmlFor="sessionId">Existing session ID</label>
        <input id="sessionId" value={sessionId} required disabled={joining} onChange={e => setSessionId(e.target.value)} />
        <button className="primary" disabled={joining}>{joining ? 'Verifying…' : 'Connect to session'}</button>
        {joinError && <p role="alert" className="error">{joinError}</p>}
      </form>
    </EmergencyHome> : <main id="main" tabIndex={-1} className="workspace">
      <SessionHeader id={saved.target.sessionId} accepted={accepted} status={status}
        channel={channel} notice={notice} description={description} separate={separate}
        disconnect={() => socketRef.current?.close()} reconnect={() => setAttempt(value => value + 1)} />
      {!wide && !ended && <nav aria-label="Communication options" className="switch">
        <button aria-pressed={!signing} onClick={() => setSigning(false)}><Icon name="chat"/>Messages</button>
        <button aria-pressed={signing} onClick={() => setSigning(true)}><Icon name="hand"/>Signing</button>
      </nav>}
      <div className={'columns' + (ended ? ' ended' : '')}>
        {showSigning && <SigningWorkspace back={wide ? undefined : () => {
          setSigning(false)
          requestAnimationFrame(() => document.getElementById('draft')?.focus())
        }} />}
        <section className="panel conversation" hidden={showSigning && !wide}>
          <h2><Icon name="chat"/>Conversation</h2>
          <Conversation messages={messages} draft={draft} setDraft={setDraft} send={sendMessage}
            ended={ended} canSend={canSend} hint={canSend ? 'Ask for a reply to confirm delivery.'
              : !connected ? 'Draft stays here. Reconnect to send.' : 'You can send when an operator accepts.'}>
            <details className="presets">
              <summary>Quick messages</summary>
              {presets.map(text => <button type="button" key={text} onClick={event => {
                setDraft(previous => appendPreset(previous, text))
                event.currentTarget.closest('details')!.open = false
                document.getElementById('draft')?.focus()
              }}>{text}</button>)}
            </details>
          </Conversation>
        </section>
      </div>
    </main>}
    {confirm && <ConfirmDialog title="Start a separate request?" action="Start separate request"
      onCancel={() => setConfirm(false)} onConfirm={newRequest}>
      Keep your reference first. This clears this tab’s recovery details and chat. It does not cancel an earlier SOS.
    </ConfirmDialog>}
  </div>
}

export default App
