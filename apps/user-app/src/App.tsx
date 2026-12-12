
import { useEffect, useRef, useState } from 'react'
import './App.css'
import CameraView from './components/camera/CameraView'

const API_URL = 'http://127.0.0.1:8000'
const WS_URL = 'ws://127.0.0.1:8000'

type ChatMessage = {
  id: number
  sender: 'citizen' | 'operator' | 'system'
  text: string
  time: string
}

type ServerMessage = {
  type?: string
  message?: string
  user_id?: string
  operator_id?: string
  data?: unknown
}

function App() {
  const [initialMessage, setInitialMessage] = useState('')
  const [sessionId, setSessionId] = useState('')
  const [citizenId, setCitizenId] = useState('citizen_test_001')
  const [connected, setConnected] = useState(false)
  const [connecting, setConnecting] = useState(false)
  const [draft, setDraft] = useState('')
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [notice, setNotice] = useState(
    'Enter your emergency session ID to connect.',
  )

  const socketRef = useRef<WebSocket | null>(null)
  const bottomRef = useRef<HTMLDivElement | null>(null)
  const nextMessageId = useRef(1)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  useEffect(() => {
    return () => {
      socketRef.current?.close()
    }
  }, [])

  function addMessage(
    sender: ChatMessage['sender'],
    text: string,
  ) {
    setMessages((previous) => [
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
  }
  
async function startEmergency() {
  const cleanCitizenId = citizenId.trim()

  if (!cleanCitizenId) {
    setNotice('Enter your citizen ID first.')
    return
  }

  setConnecting(true)
  setNotice('Creating your emergency session...')

  try {
    const response = await fetch(`${API_URL}/sessions/`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
      citizen_id: cleanCitizenId,
      initial_message: initialMessage.trim(),
    }),
    })

    const data = await response.json()

    if (!response.ok) {
      throw new Error(
        data.detail ?? 'Could not create emergency session.',
      )
    }

    if (!data.session_id) {
      throw new Error('The server did not return a session ID.')
    }

setSessionId(data.session_id)
setNotice('Emergency created. Connecting to the operator...')
void connectToSession(data.session_id)
  } catch (err) {
    setNotice(
      err instanceof Error
        ? err.message
        : 'Could not create emergency session.',
    )
    setConnecting(false)
  }
}

async function connectToSession(newSessionId?: string) {
  const cleanSessionId = (newSessionId ?? sessionId).trim()
  const cleanCitizenId = citizenId.trim()

  if (!cleanSessionId || !cleanCitizenId) {
    setNotice('Enter both the session ID and citizen ID.')
    setConnecting(false)
    return
  }

    if (socketRef.current) {
      socketRef.current.close()
      socketRef.current = null
    }

    setConnecting(true)
    setConnected(false)
    setMessages([])
    setNotice('Checking emergency session...')

    try {
      const response = await fetch(
        `${API_URL}/sessions/${encodeURIComponent(cleanSessionId)}`,
      )

      if (!response.ok) {
        throw new Error(
          response.status === 404
            ? 'Session not found. Check the session ID.'
            : `Could not verify session (HTTP ${response.status}).`,
        )
      }

      const session = await response.json()

      if (session.status === 'ended') {
        throw new Error('This emergency session has already ended.')
      }

      const socket = new WebSocket(
        `${WS_URL}/ws/user/${encodeURIComponent(cleanSessionId)}/${encodeURIComponent(cleanCitizenId)}`,
      )

      socketRef.current = socket

      socket.onopen = () => {
        setConnected(true)
        setConnecting(false)
        setNotice('Connected to the emergency session.')
        addMessage('system', 'Secure session channel connected.')
      }

      
socket.onmessage = (event) => {
  try {
    const incoming: ServerMessage = JSON.parse(event.data)

    if (incoming.type === 'connection') {
      setNotice('Connected. You can send messages to the operator.')
      return
    }

    if (incoming.type === 'operator_message') {
      const payload = incoming.data

      const text =
        typeof payload === 'string'
          ? payload
          : typeof payload === 'object' &&
              payload !== null &&
              'text' in payload &&
              typeof payload.text === 'string'
            ? payload.text
            : ''

      if (text.trim()) {
        addMessage('operator', text)
      }
    } else if (incoming.type === 'emergency_accepted') {
      addMessage(
        'system',
        incoming.message ?? 'An operator accepted your emergency.',
      )
    } else if (incoming.type === 'emergency_ended') {
      addMessage(
        'system',
        incoming.message ?? 'This emergency session has ended.',
      )
      setNotice('Emergency session ended.')
      setConnected(false)
      socket.close()
    }
  } catch (error) {
    console.error('Failed to parse server message:', error)
    addMessage('system', 'Received an unreadable server message.')
  }
}


      socket.onerror = () => {
        setNotice('WebSocket connection error. Check the backend.')
      }

      socket.onclose = () => {
        setConnected(false)
        setConnecting(false)
        if (socketRef.current === socket) {
          setNotice('Disconnected from the emergency session.')
          socketRef.current = null
        }
      }
    } catch (error) {
      setConnecting(false)
      setNotice(
        error instanceof Error ? error.message : 'Unable to connect.',
      )
    }
  }

  function sendMessage(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault()

    const text = draft.trim()
    const socket = socketRef.current

    if (!text || !socket || socket.readyState !== WebSocket.OPEN) {
      setNotice('Connect to an emergency session before sending messages.')
      return
    }

    socket.send(JSON.stringify({ text }))
    addMessage('citizen', text)
    setDraft('')
  }

  function disconnect() {
    socketRef.current?.close()
    socketRef.current = null
    setConnected(false)
    setConnecting(false)
    setNotice('Disconnected from the emergency session.')
  }

  return (
    <main className="citizen-app">
      <header className="citizen-header">
        <div className="citizen-brand">
          <div className="citizen-logo">S</div>
          <div>
            <h1>SignBridge</h1>
            <p>Accessible emergency communication</p>
          </div>
        </div>

        <div className={`connection-label ${connected ? 'online' : ''}`}>
          <span />
          {connected ? 'Connected' : 'Not connected'}
        </div>
      </header>

      <div className="citizen-layout">
        <section className="session-card">
          <div className="section-kicker">EMERGENCY SESSION</div>
          <h2>Connect with an operator</h2>
          <p className="section-description">
            Enter the session details provided by the emergency service to
            open the communication channel.
          </p>
        <div className="initial-message-field">
  <label htmlFor="initialMessage">
    Describe your emergency
  </label>
  <textarea
    id="initialMessage"
    value={initialMessage}
    onChange={(event) => setInitialMessage(event.target.value)}
    placeholder="Describe the help you need. For example: I need medical assistance and help communicating."
    rows={4}
    maxLength={1000}
    aria-describedby="initial-message-hint"
  />
  <p id="initial-message-hint">
    Optional · Maximum 1000 characters. You can continue chatting with the operator after connecting.
  </p>
</div>
          <button
            type="button"
            className="connect-button"
            onClick={() => void startEmergency()}
            disabled={connecting || connected}
>
            {connecting ? 'Creating / connecting...' : 'Start Emergency'}
            </button>

          <form
            className="session-form"
            onSubmit={(event) => {
              event.preventDefault()
              void connectToSession()
            }}
          >
            <label htmlFor="sessionId">Emergency session ID</label>
            <input
              id="sessionId"
              value={sessionId}
              onChange={(event) => setSessionId(event.target.value)}
              placeholder="Paste your session ID"
              required
            />

            <label htmlFor="citizenId">Citizen ID</label>
            <input
              id="citizenId"
              value={citizenId}
              onChange={(event) => setCitizenId(event.target.value)}
              placeholder="Enter your citizen ID"
              required
            />

            <button
              type="submit"
              className="connect-button"
              disabled={connecting || connected}
            >
              {connecting
                ? 'Connecting...'
                : connected
                  ? 'Connected'
                  : 'Connect to session'}
            </button>

            {connected && (
              <button
                type="button"
                className="disconnect-button"
                onClick={disconnect}
              >
                Disconnect
              </button>
            )}
          </form>

          <div className="session-notice">
            <span className={`notice-dot ${connected ? 'online' : ''}`} />
            <p>{notice}</p>
          </div>

          <div className="accessibility-note">
            <strong>Need urgent assistance?</strong>
            <p>
              This prototype connects to an existing session. It does not
              automatically contact emergency services.
            </p>
          </div>
        </section>
            
        <div className="communication-panel">

  <CameraView />

  <section className="chat-card">
          <div className="chat-header">
            <div>
              <div className="section-kicker">LIVE CHANNEL</div>
              <h2>Conversation</h2>
            </div>
            <span className={`chat-status ${connected ? 'online' : ''}`}>
              {connected ? 'Live' : 'Offline'}
            </span>
          </div>

          <div className="message-list">
            {messages.length === 0 ? (
              <div className="chat-empty">
                <div className="chat-empty-icon">↔</div>
                <h3>Your conversation starts here</h3>
                <p>
                  Connect to a session to exchange messages with the operator.
                </p>
              </div>
            ) : (
              messages.map((message) => (
                <div
                  key={message.id}
                  className={`message-row ${message.sender}`}
                >
                  {message.sender === 'system' ? (
                    <div className="system-message">{message.text}</div>
                  ) : (
                    <div className="message-bubble">
                      <div className="message-sender">
                        {message.sender === 'citizen' ? 'You' : 'Operator'}
                      </div>
                      <p>{message.text}</p>
                      <time>{message.time}</time>
                    </div>
                  )}
                </div>
              ))
            )}
            <div ref={bottomRef} />
          </div>

          <form className="message-form" onSubmit={sendMessage}>
            <input
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              placeholder={
                connected ? 'Type your message...' : 'Connect to send messages'
              }
              disabled={!connected}
              aria-label="Message"
            />
            <button
              type="submit"
              disabled={!connected || !draft.trim()}
              aria-label="Send message"
            >
              Send
            </button>
          </form>
          <p className="chat-footnote">
            Messages are transmitted through the active WebSocket connection.
                    </p>
        </section>
        </div>
      </div>

      <footer className="citizen-footer">
        SignBridge AI · Inclusive communication for emergencies
      </footer>
    </main>
  )
}

export default App
