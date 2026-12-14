
import { useCallback, useEffect, useRef, useState } from 'react'
import './App.css'

const API_URL = 'http://127.0.0.1:8000'
const WS_URL = 'ws://127.0.0.1:8000'
const OPERATOR_ID = 'operator_test_001'

type EmergencySession = {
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
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('Connecting to SignBridge services...')
  const [busySession, setBusySession] = useState('')

  const [selectedSessionId, setSelectedSessionId] = useState('')
  const [chatConnected, setChatConnected] = useState(false)
  const [chatConnecting, setChatConnecting] = useState(false)
  const [chatNotice, setChatNotice] = useState('Select an active session to start chatting.')
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([])
  const [chatDraft, setChatDraft] = useState('')

  const notificationSocketRef = useRef<WebSocket | null>(null)
  const chatSocketRef = useRef<WebSocket | null>(null)
  const nextMessageId = useRef(1)
  const chatBottomRef = useRef<HTMLDivElement | null>(null)

  const addChatMessage = useCallback(
    (sender: ChatMessage['sender'], text: string) => {
      setChatMessages((previous) => [
        ...previous,
        {
          id: nextMessageId.current++,
          sender,
          text,
          time: new Date().toLocaleTimeString([], {
            hour: '2-digit',
            minute: '2-digit',
          }),
        },
      ])
    },
    [],
  )

  const loadSessions = useCallback(async () => {
    try {
      const [waitingResponse, activeResponse] = await Promise.all([
        fetch(`${API_URL}/sessions/waiting`),
        fetch(`${API_URL}/sessions/active`),
      ])

      if (!waitingResponse.ok || !activeResponse.ok) {
        throw new Error('Failed to load emergency sessions.')
      }

      const [waitingData, activeData] = await Promise.all([
        waitingResponse.json(),
        activeResponse.json(),
      ])
      console.log('Waiting API response:', waitingData)
      console.log('Active API response:', activeData)

      const waitingSessions: EmergencySession[] = waitingData.sessions ?? []
      const activeSessions: EmergencySession[] = activeData.sessions ?? []

      setSessions([...waitingSessions, ...activeSessions])
      setError('')
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Cannot reach the backend. Make sure FastAPI is running on port 8000.',
      )
    } finally {
      setLoading(false)
    }
  }, [])

  // Connect to emergency status notifications.

useEffect(() => {
  void loadSessions()
  let disposed = false

  const socket = new WebSocket(
    `${WS_URL}/ws/control-room/${OPERATOR_ID}`,
  )

  notificationSocketRef.current = socket

  socket.onopen = () => {
    if (disposed) return
    setConnected(true)
    setNotice('Live connection established.')
  }

  socket.onmessage = (event) => {
    
    if (disposed) return

    try {
      const message: Notification = JSON.parse(event.data)

      if (message.type === 'emergency_created') {
        setNotice(
          `New emergency request from ${message.citizen_id ?? 'citizen'}.`,
        )
        void loadSessions()
      } else if (message.type === 'connection') {
        setNotice('Connected to live emergency notifications.')
      } else if (
        message.type === 'emergency_accepted' ||
        message.type === 'emergency_ended'
      ) {
        setNotice(message.message ?? 'Emergency status updated.')
        void loadSessions()
      }
    } catch {
      setNotice('Received an unreadable notification.')
    }
  }

  socket.onerror = () => {
    if (!disposed) {
      setNotice('Notification connection failed. Check the backend terminal.')
    }
  }

  socket.onclose = () => {
    if (!disposed) {
      setConnected(false)
    }
  }

  return () => {
    disposed = true
    if (notificationSocketRef.current === socket) {
      notificationSocketRef.current = null
    }
    socket.close()
  }
}, [loadSessions])

const selectedSessionStatus = sessions.find(
  (session) => session.session_id === selectedSessionId,
)?.status

  // Connect the operator chat to the selected emergency session.
  useEffect(() => {
    if (!selectedSessionId) {
      setChatConnected(false)
      setChatConnecting(false)
      setChatNotice('Select an active session to start chatting.')
      return
    }



    if (selectedSessionStatus !== 'active') {
      setChatConnected(false)
      setChatConnecting(false)
      setChatNotice('Chat is available only for active sessions.')
      return
    }

    let disposed = false
    const socket = new WebSocket(
      `${WS_URL}/ws/operator/${encodeURIComponent(selectedSessionId)}/${encodeURIComponent(OPERATOR_ID)}`,
    )

    chatSocketRef.current = socket
    setChatConnected(false)
    setChatConnecting(true)
    setChatMessages([])
    setChatDraft('')
    setChatNotice('Connecting to the citizen...')
    nextMessageId.current = 1

    socket.onopen = () => {
      if (disposed) return
      setChatConnected(true)
      setChatConnecting(false)
      setChatNotice('Connected to the citizen.')
      addChatMessage('system', 'Live communication channel connected.')
    }

    socket.onmessage = (event) => {
      if (disposed) return

      try {
        const incoming: ChatServerMessage = JSON.parse(event.data)

        if (incoming.type === 'connection') {
          setChatNotice('Connected. You can message the citizen.')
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
          setChatNotice('This emergency session has ended.')
          setChatConnected(false)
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
  }, [selectedSessionId, selectedSessionStatus, addChatMessage, loadSessions])

  async function acceptSession(sessionId: string) {
    setBusySession(sessionId)
    setError('')

    try {
      const response = await fetch(`${API_URL}/sessions/${sessionId}/activate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ operator_id: OPERATOR_ID }),
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail ?? 'Could not accept emergency.')
      }

      setNotice(`Emergency accepted: ${sessionId}`)
      setActiveTab('active')
      await loadSessions()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not accept emergency.')
    } finally {
      setBusySession('')
    }
  }

  async function endSession(sessionId: string) {
    if (!window.confirm('End this emergency session?')) return

    setBusySession(sessionId)
    setError('')

    try {
      const response = await fetch(`${API_URL}/sessions/${sessionId}/end`, {
        method: 'POST',
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail ?? 'Could not end emergency.')
      }

      setNotice(`Emergency session ended: ${sessionId}`)

      if (selectedSessionId === sessionId) {
        setSelectedSessionId('')
        setChatConnected(false)
        setChatNotice('This emergency session has ended.')
      }

      await loadSessions()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not end emergency.')
    } finally {
      setBusySession('')
    }
  }

  function sendChatMessage(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault()

    const text = chatDraft.trim()
    const socket = chatSocketRef.current

    if (!text) return

    if (!socket || socket.readyState !== WebSocket.OPEN) {
      setChatNotice('Chat is not connected. Please reconnect to the session.')
      return
    }

    socket.send(JSON.stringify({ text }))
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

  const selectedSession = sessions.find(
    (session) => session.session_id === selectedSessionId,
  )

  useEffect(() => {
    chatBottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [chatMessages])

  return (
    <main className="dashboard">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">S</div>
          <div>
            <h1>SignBridge</h1>
            <span>AI CONTROL ROOM</span>
          </div>
        </div>


<div className="nav-label">WORKSPACE</div>

<button
  type="button"
  className="nav-item"
  onClick={() =>
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }
>
  <span>▦</span> Overview
</button>

<button
  type="button"
  className="nav-item"
  onClick={() =>
    document.getElementById('emergency-management')?.scrollIntoView({
      behavior: 'smooth',
      block: 'start',
    })
  }
>
  <span>◉</span> Emergency queue
</button>

<button
  type="button"
  className="nav-item"
  onClick={() =>
    document.getElementById('live-communication')?.scrollIntoView({
      behavior: 'smooth',
      block: 'start',
    })
  }
>
  <span>⌁</span> Live communication
</button>


        <div className="sidebar-bottom">
          <div className={`connection-dot ${connected ? 'online' : ''}`} />
          <div>
            <strong>{connected ? 'Live connection' : 'Disconnected'}</strong>
            <small>Emergency notification channel</small>
          </div>
        </div>
      </aside>

      <section className="main-panel">
        <header className="topbar">
          <div>
            <div className="eyebrow">EMERGENCY RESPONSE / OVERVIEW</div>
            <h2>Control room</h2>
            <p>Monitor and coordinate incoming emergency requests.</p>
          </div>

          <div className="operator-chip">
            <div className="avatar">OP</div>
            <div>
              <strong>Operator</strong>
              <small>{OPERATOR_ID}</small>
            </div>
          </div>
        </header>

        <div className="status-banner">
          <span className={`status-indicator ${connected ? 'online' : ''}`} />
          <span>{notice}</span>
          <button className="refresh-button" onClick={() => void loadSessions()}>
            Refresh
          </button>
        </div>

        {error && <div className="error-banner">{error}</div>}

        <section className="metrics">
          <article className="metric-card">
            <div className="metric-top">
              <span>Waiting requests</span>
              <span className="metric-icon amber">!</span>
            </div>
            <strong>{loading ? '—' : waitingCount}</strong>
            <small>Awaiting operator acceptance</small>
          </article>

          <article className="metric-card">
            <div className="metric-top">
              <span>Active sessions</span>
              <span className="metric-icon green">↗</span>
            </div>
            <strong>{loading ? '—' : activeCount}</strong>
            <small>Currently in progress</small>
          </article>

          <article className="metric-card">
            <div className="metric-top">
              <span>Live channel</span>
              <span className="metric-icon blue">⌁</span>
            </div>
            <strong className="connection-value">{connected ? 'Online' : 'Offline'}</strong>
            <small>Real-time notifications</small>
          </article>
        </section>

        <section
        className="queue-section"
          id="emergency-management"
>
          <div className="section-heading">
            <div>
              <h3>Emergency management</h3>
              <p>Monitor incoming requests and manage active sessions.</p>
            </div>
            <button className="refresh-button" onClick={() => void loadSessions()}>
              Refresh
            </button>
          </div>

          <div className="queue-tabs">
            <button
              className={activeTab === 'waiting' ? 'queue-tab selected' : 'queue-tab'}
              onClick={() => setActiveTab('waiting')}
            >
              Waiting ({waitingCount})
            </button>
            <button
              className={activeTab === 'active' ? 'queue-tab selected' : 'queue-tab'}
              onClick={() => setActiveTab('active')}
            >
              Active ({activeCount})
            </button>
          </div>

          {loading ? (
            <div className="empty-state">Loading emergency requests...</div>
          ) : filteredSessions.length === 0 ? (
            <div className="empty-state">
              <div className="empty-icon">✓</div>
              <h4>{activeTab === 'waiting' ? 'No waiting emergencies' : 'No active emergencies'}</h4>
              <p>
                {activeTab === 'waiting'
                  ? 'New emergency requests will appear here automatically.'
                  : 'Accepted emergency sessions will appear here once loaded from the backend.'}
              </p>
            </div>
          ) : (
            <div className="table-wrapper">
              <table>
                <thead>
                  <tr>
                    <th>Citizen / Session</th>
                    <th>Requested</th>
                    <th>Status</th>
                    <th>Operator</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredSessions.map((session) => (
                    <tr key={session.session_id}>
                      
<td className="citizen-session-cell">
  <strong>{session.citizen_id}</strong>
  <small className="session-id">{session.session_id}</small>

  <div className="initial-message-preview">
    <span>Emergency description</span>
    <p>
      {session.initial_message?.trim() ||
        'No initial description provided.'}
    </p>
  </div>
</td>

                      <td>
                        {session.created_at
                          ? new Date(session.created_at).toLocaleString()
                          : '—'}
                      </td>
                      <td>
                        <span className={`status-pill ${session.status}`}>
                          {session.status}
                        </span>
                      </td>
                      <td>{session.operator_id ?? 'Unassigned'}</td>
                      <td>
                        <div className="actions">
                          {session.status === 'waiting' && (
                            <button
                              className="accept-button"
                              disabled={busySession === session.session_id}
                              onClick={() => void acceptSession(session.session_id)}
                            >
                              {busySession === session.session_id ? 'Working...' : 'Accept'}
                            </button>
                          )}

                          {session.status === 'active' && (
                            <>
                              <button
                                className="accept-button"
                                onClick={() => setSelectedSessionId(session.session_id)}
                              >
                                {selectedSessionId === session.session_id ? 'Chat selected' : 'Open chat'}
                              </button>
                              <button
                                className="end-button"
                                disabled={busySession === session.session_id}
                                onClick={() => void endSession(session.session_id)}
                              >
                                {busySession === session.session_id ? 'Working...' : 'End session'}
                              </button>
                            </>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="chat-section" id="live-communication">
          <div className="section-heading">
            <div>
              <h3>Live communication</h3>
              <p>
                {selectedSession
                  ? `Citizen: ${selectedSession.citizen_id}`
                  : 'Choose an active emergency and open its chat.'}
              </p>
            </div>
            <span className={`status-pill ${chatConnected ? 'active' : 'waiting'}`}>
              {chatConnected ? 'Connected' : chatConnecting ? 'Connecting' : 'Offline'}
            </span>
          </div>

          {selectedSession && (
            <div className="chat-session-info">
              <span>Session ID</span>
              <code>{selectedSession.session_id}</code>
            </div>
          )}

          <div className="chat-status" role="status">{chatNotice}</div>

          <div className="chat-messages" aria-live="polite">
            {chatMessages.length === 0 ? (
              <div className="chat-empty">
                <div className="empty-icon">⌁</div>
                <h4>No messages yet</h4>
                <p>Messages from the citizen will appear here in real time.</p>
              </div>
            ) : (
              chatMessages.map((message) => (
                <div
                  key={message.id}
                  className={`chat-message ${message.sender}`}
                >
                  <div className="chat-message-meta">
                    <strong>
                      {message.sender === 'citizen'
                        ? 'Citizen'
                        : message.sender === 'operator'
                          ? 'You'
                          : 'System'}
                    </strong>
                    <time>{message.time}</time>
                  </div>
                  <p>{message.text}</p>
                </div>
              ))
            )}
            <div ref={chatBottomRef} />
          </div>

          <form className="chat-compose" onSubmit={sendChatMessage}>
            <input
              value={chatDraft}
              onChange={(event) => setChatDraft(event.target.value)}
              placeholder={
                chatConnected
                  ? 'Type a message to the citizen...'
                  : 'Connect to an active session first'
              }
              aria-label="Message to citizen"
              disabled={!chatConnected}
              maxLength={2000}
            />
            <button type="submit" disabled={!chatConnected || !chatDraft.trim()}>
              Send message
            </button>
          </form>
          <p className="chat-footnote">
            Live messages are relayed through the active session WebSocket.
          </p>
        </section>

        <footer>SignBridge AI · Emergency communication platform</footer>
      </section>
    </main>
  )
}

export default App
