
import { useCallback, useEffect, useRef, useState } from 'react'
import './App.css'
import AppNavigation, { type Pane } from './components/AppNavigation'
import IncidentDirectory from './components/IncidentDirectory'
import SessionWorkspace from './components/SessionWorkspace'
import Conversation from './components/Conversation'
import ResponseContext from './components/ResponseContext'
import { ConfirmDialog, Status } from './components/Interface'

const API_URL = 'http://127.0.0.1:8000'
const WS_URL = 'ws://127.0.0.1:8000'
const OPERATOR_ID = 'operator_test_001'

export type EmergencySession = {
  session_id: string
  citizen_id: string
  operator_id?: string | null
  status: 'waiting' | 'active' | 'ended'
  initial_message?: string | null
  created_at?: string
  connected_at?: string | null
  ended_at?: string | null
}

type Notification = {
  type: string
  message?: string
  session_id?: string
  citizen_id?: string
  status?: string
}

type ChatMessage = {
  id: number
  sender: 'citizen' | 'operator' | 'system'
  text: string
  time: string
}

type ChatServerMessage = {
  type?: string
  message?: string
  user_id?: string
  data?: unknown
}

function App() {
  const [sessions, setSessions] = useState<EmergencySession[]>([])
  const [activeTab, setActiveTab] = useState<'waiting' | 'active'>('waiting')
  const [connected, setConnected] = useState(false)
  const [loading, setLoading] = useState(true)
  const [queueError, setQueueError] = useState('')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('Connecting to SignBridge services...')
  const [busySession, setBusySession] = useState('')

  const [selectedSessionId, setSelectedSessionId] = useState('')
  const [chatConnected, setChatConnected] = useState(false)
  const [chatConnecting, setChatConnecting] = useState(false)
  const [chatNotice, setChatNotice] = useState('Select an active session to start chatting.')
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([])
  const [chatDraft, setChatDraft] = useState('')

  const refreshRef = useRef<AbortController | null>(null)
  const [chatAttempt, setChatAttempt] = useState(0)
  const chatSocketRef = useRef<WebSocket | null>(null)
  const nextMessageId = useRef(1)
  const [pane, setPane] = useState<Pane>('directory')
  const [confirmation, setConfirmation] = useState<{ kind: 'end' | 'switch'; id: string }>()
  const [lastEnded, setLastEnded] = useState('')
  const socketSession = useRef('')

  const addChatMessage = useCallback(
    (sender: ChatMessage['sender'], text: string) => {
      const id = nextMessageId.current++
      const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      setChatMessages(previous => [...previous, { id, sender, text, time }])
    },
    [],
  )

  const loadSessions = useCallback(async () => {
    refreshRef.current?.abort()
    const controller = new AbortController()
    refreshRef.current = controller
    const timeout = window.setTimeout(() => controller.abort(), 10000)
    async function list(status: 'waiting' | 'active'): Promise<EmergencySession[]> {
      const response = await fetch(API_URL + '/sessions/' + status, {
        signal: controller.signal, cache: 'no-store',
      })
      if (!response.ok) throw new Error('Queue unavailable')
      const { sessions } = await response.json()
      if (!Array.isArray(sessions) || sessions.some(row => !row.session_id || row.status !== status)) {
        throw new Error('Invalid queue')
      }
      return sessions
    }
    try {
      const [waiting, active] = await Promise.all([list('waiting'), list('active')])
      if (refreshRef.current !== controller) return
      // A claim can occur between reads. Active takes precedence for the same ID.
      const rows = new Map([...waiting, ...active].map(row => [row.session_id, row]))
      setSessions([...rows.values()])
      setQueueError('')
    } catch {
      if (refreshRef.current === controller) {
        setQueueError('Queue refresh failed. Displayed requests may be out of date. Try Refresh.')
      }
    } finally {
      clearTimeout(timeout)
      controller.abort()
      if (refreshRef.current === controller) {
        refreshRef.current = null
        setLoading(false)
      }
    }
  }, [])

  useEffect(() => {
    let disposed = false
    const refreshVisible = () => {
      if (!disposed && !document.hidden) void loadSessions()
    }
    const poll = window.setInterval(refreshVisible, 15000)
    document.addEventListener('visibilitychange', refreshVisible)
    // Avoid opening a short-lived duplicate channel on a StrictMode remount.
    let notifications: WebSocket | undefined
    const initial = window.setTimeout(() => {
      refreshVisible()
      const socket = new WebSocket(WS_URL + '/ws/control-room/' + OPERATOR_ID)
      notifications = socket
      socket.onopen = () => {
        if (disposed) return
        setConnected(true)
        setNotice('Simulation only · No dispatch')
        void loadSessions()
      }
      socket.onmessage = event => {
        if (disposed) return
        try {
          const message: Notification = JSON.parse(event.data)
          if (message.type === 'emergency_created' || message.type === 'emergency_accepted' ||
              message.type === 'emergency_ended') {
            setNotice(message.type === 'emergency_ended'
              ? 'Session ended. Rescue outcome unverified.'
              : message.message ?? 'Emergency status updated.')
            void loadSessions()
          }
        } catch {
          setNotice('Received an unreadable notification.')
        }
      }
      socket.onclose = socket.onerror = () => {
        if (disposed) return
        setConnected(false)
        setNotice('Live notifications offline. The visible queue still refreshes every 15 seconds.')
      }
    }, 0)
    return () => {
      disposed = true
      clearTimeout(initial)
      clearInterval(poll)
      document.removeEventListener('visibilitychange', refreshVisible)
      refreshRef.current?.abort()
      refreshRef.current = null
      notifications?.close()
    }
  }, [loadSessions])

  const selectedSession = sessions.find(session =>
    session.session_id === selectedSessionId && session.status === 'active')
  const hasActiveChat = Boolean(selectedSession)

  function openChat(sessionId: string, discard = false) {
    if (sessionId !== selectedSessionId) {
      if (chatDraft.trim() && !discard) {
        setConfirmation({ kind: 'switch', id: sessionId })
        return
      }
      setLastEnded('')
      setChatMessages([])
      setChatDraft('')
      setSelectedSessionId(sessionId)
    } else if (chatConnected || chatConnecting) {
      navigate('chat')
      return
    }
    navigate('chat')
    setChatConnected(false)
    setChatConnecting(true)
    setChatNotice('Connecting to the session…')
    setChatAttempt(value => value + 1)
  }

  useEffect(() => {
    if (!selectedSessionId || !hasActiveChat) return
    let disposed = false
    const socket = new WebSocket(
      WS_URL + '/ws/operator/' + encodeURIComponent(selectedSessionId) + '/' + OPERATOR_ID,
    )
    chatSocketRef.current = socket
    socketSession.current = selectedSessionId
    socket.onopen = () => {
      if (disposed) return
      setChatConnected(true)
      setChatConnecting(false)
      setChatNotice('Chat connected. Citizen presence is unconfirmed.')
      addChatMessage('system', 'Chat channel opened')
    }

    socket.onmessage = (event) => {
      if (disposed) return

      try {
        const incoming: ChatServerMessage = JSON.parse(event.data)

        if (incoming.type === 'connection') {
          setChatNotice('Chat connected. Ask for a reply to confirm delivery.')
          return
        }

        if (incoming.type === 'citizen_message') {
          const payload = incoming.data
          let messageText = ''

          if (
            payload &&
            typeof payload === 'object' &&
            'text' in payload &&
            typeof payload.text === 'string'
          ) {
            messageText = payload.text
          } else if (typeof payload === 'string') {
            messageText = payload
          } else {
            messageText = JSON.stringify(payload) ?? 'Message received.'
          }

          addChatMessage('citizen', messageText)
          return
        }

        if (incoming.type === 'emergency_ended') {
          addChatMessage('system', incoming.message ?? 'Emergency session ended.')
          setChatNotice('Session ended. Rescue outcome unverified.')
          setChatConnected(false)
          setLastEnded(selectedSessionId)
          setSelectedSessionId('')
          disposed = true
          socket.close()
          void loadSessions()
        }
      } catch {
        addChatMessage('system', 'Received an unreadable server message.')
      }
    }

    socket.onerror = () => {
      if (!disposed) {
        setChatNotice('Chat connection error. Check the backend.')
      }
    }

    socket.onclose = () => {
      if (disposed) return
      setChatConnected(false)
      setChatConnecting(false)
      setChatNotice('Chat disconnected.')
      if (chatSocketRef.current === socket) {
        chatSocketRef.current = null
      }
    }

    return () => {
      disposed = true
      socket.close()
      if (chatSocketRef.current === socket) {
        chatSocketRef.current = null
      }
    }
  }, [selectedSessionId, hasActiveChat, chatAttempt, addChatMessage, loadSessions])

  async function acceptSession(sessionId: string) {
    setBusySession(sessionId)
    setError('')

    try {
      const response = await fetch(`${API_URL}/sessions/${encodeURIComponent(sessionId)}/activate`, {
        method: 'POST',
        signal: AbortSignal.timeout(10000),
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ operator_id: OPERATOR_ID }),
      })

      const data = await response.json()

      if (response.status === 409) {
        setError('Request missing or no longer waiting. Check the refreshed queue.')
        await loadSessions()
        return
      }

      if (!response.ok || data.session_id !== sessionId || data.status !== 'active' || data.operator_id !== OPERATOR_ID) {
        throw new Error('Acceptance unverified. Refresh the queue.')
      }
      setSessions(previous => previous.map(row => row.session_id === sessionId ? data : row))
      if (!hasActiveChat) openChat(sessionId)
      setNotice('Emergency accepted · ' + sessionId.slice(0,8))
      setActiveTab('active')
      await loadSessions()
    } catch {
      setError('Acceptance unverified. Check the active queue for this session ID before retrying.')
      await loadSessions()
    } finally {
      setBusySession('')
    }
  }

  async function endSession(sessionId: string) {

    setBusySession(sessionId)
    setError('')

    try {
      const response = await fetch(`${API_URL}/sessions/${encodeURIComponent(sessionId)}/end`, {
        method: 'POST',
        signal: AbortSignal.timeout(10000),
      })

      const data = await response.json()

      if (!response.ok || data.session_id !== sessionId) {
        throw new Error('Unverified session end')
      }

      setNotice('Session ended. Rescue outcome unverified.')
      setSessions(previous => previous.filter(row => row.session_id !== sessionId))

      if (selectedSessionId === sessionId) {
        setLastEnded(sessionId)
        setSelectedSessionId('')
        setChatConnected(false)
        setChatNotice('Session ended. Rescue outcome unverified.')
      }

      await loadSessions()
    } catch {
      setError('Session end unverified. Refresh and check the session ID before retrying.')
      await loadSessions()
    } finally {
      setBusySession('')
    }
  }

  function sendChatMessage(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault()

    const text = chatDraft.trim()
    const socket = chatSocketRef.current

    if (!text || !chatConnected) return

    if (!hasActiveChat || socketSession.current !== selectedSessionId || !socket || socket.readyState !== WebSocket.OPEN) {
      setChatNotice('Chat is not connected. Please reconnect to the session.')
      return
    }

    try {
      socket.send(JSON.stringify({ text }))
    } catch {
      setChatNotice('Message not sent. Check the chat connection.')
      return
    }
    addChatMessage('operator', text)
    setChatDraft('')
  }

  const waitingCount = sessions.filter(
    (session) => session.status === 'waiting',
  ).length

  const activeCount = sessions.filter(
    (session) => session.status === 'active',
  ).length

  const filteredSessions = sessions.filter(
    (session) => session.status === activeTab,
  )

  function navigate(next: Pane) {
    setPane(next)
    requestAnimationFrame(() => {
      const el = document.querySelector<HTMLElement>('.' + (next === 'chat' ? 'communication' : next))
      if (el) {
        el.tabIndex = -1
        el.focus({ preventScroll: true })
        el.scrollIntoView({ block: 'nearest' })
      }
    })
  }

  function proceed() {
    if (!confirmation) return
    const { id, kind } = confirmation
    setConfirmation(undefined)
    if (!sessions.some(row => row.session_id === id && row.status === 'active')) {
      setError('That session is no longer in the active queue. Refresh and verify its status.')
      return
    }
    if (kind === 'end' && id === selectedSessionId) void endSession(id)
    else if (kind === 'switch') openChat(id, true)
  }

  const closing = confirmation?.kind === 'end'
  return <div className="control-room">
    <button className="skip" onClick={() => navigate('chat')}>Skip to communication</button>
    <AppNavigation operator={OPERATOR_ID} pane={pane} navigate={navigate}/>
    <section aria-label="Queue and notifications" className="overview-strip row">
      <div className="counts"><b>{loading ? '–' : waitingCount}</b> Waiting <b>{loading ? '–' : activeCount}</b> Active</div>
      <span className="muted" role="status">{notice}</span>
      <span role="status"><Status tone={connected ? 'good' : 'wait'}>Notifications {connected ? 'connected' : 'offline'}</Status></span>
    </section>
    {queueError && <p className="error" role="alert">{queueError}</p>}
    {error && <p className="error" role="alert">{error} <button onClick={() => setError('')}>Dismiss</button></p>}
    <main className={'station show-' + pane}>
      <IncidentDirectory sessions={filteredSessions} selected={selectedSessionId}
        waiting={waitingCount} active={activeCount} tab={activeTab} change={setActiveTab}
        accept={acceptSession} open={openChat} refresh={loadSessions}
        loading={loading} busy={busySession} failed={Boolean(queueError)} />
      <SessionWorkspace session={selectedSession} connected={chatConnected} connecting={chatConnecting}
        busy={Boolean(busySession)} end={() => setConfirmation({ kind: 'end', id: selectedSessionId })}
        reconnect={() => openChat(selectedSessionId)}
        notice={selectedSessionId && !hasActiveChat ? 'Missing from active queue. Refresh to verify.'
          : lastEnded ? 'Session ended. Rescue outcome unverified. Reference ' + lastEnded
          : selectedSession ? chatNotice : ''}>
        <Conversation key={selectedSessionId} draft={chatDraft} setDraft={setChatDraft} messages={chatMessages}
          send={sendChatMessage} canSend={chatConnected && hasActiveChat}
          hint={chatConnected ? 'Live chat · Ask for a reply to confirm delivery.' : 'Reconnect to send your draft.'} />
      </SessionWorkspace>
      <ResponseContext session={selectedSession} connected={chatConnected} connecting={chatConnecting} endedId={lastEnded}/>
    </main>
    {confirmation && <ConfirmDialog title={closing ? 'End this session?' : 'Discard this draft?'}
      onCancel={() => setConfirmation(undefined)} onConfirm={proceed} action={closing ? 'End session' : 'Discard and switch'}>
      {closing ? 'Closing chat does not verify a rescue outcome.' : 'Your unsent message will be discarded when switching to the selected session.'}
      <p>Reference <code>{confirmation.id}</code></p>
    </ConfirmDialog>}
  </div>
}

export default App
