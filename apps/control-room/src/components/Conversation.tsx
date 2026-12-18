import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { Icon } from './Interface'

type Message = {
  id: number
  sender: 'operator' | 'citizen' | 'system'
  text: string
  time: string
}

type Props = {
  messages: Message[]
  draft: string
  setDraft: (value: string) => void
  send: (event: React.FormEvent<HTMLFormElement>) => void
  canSend: boolean
  ended?: boolean
  hint: string
  children?: ReactNode
}

export default function Conversation({ messages, draft, setDraft, send, canSend, ended, hint, children }: Props) {
  const log = useRef<HTMLDivElement>(null)
  const following = useRef(true)
  const [unread, setUnread] = useState(false)
  const last = messages.at(-1)?.id

  useLayoutEffect(() => {
    // Complete automatic positioning before a reader can scroll the painted entry.
    const node = log.current
    if (node && following.current) node.scrollTop = node.scrollHeight
    else if (last !== undefined) {
      const frame = requestAnimationFrame(() => setUnread(true))
      return () => cancelAnimationFrame(frame)
    }
  }, [last])

  useEffect(() => {
    const node = log.current!
    const resize = new ResizeObserver(() => {
      if (following.current) node.scrollTop = node.scrollHeight
    })
    resize.observe(node)
    return () => resize.disconnect()
  }, [])

  function latest() {
    following.current = true
    setUnread(false)
    if (log.current) {
      log.current.scrollTop = log.current.scrollHeight
      log.current.focus()
    }
  }

  return <>
    <div className="thread">
      <div ref={log} className="log" role="log" aria-label="Conversation" aria-relevant="additions"
        tabIndex={0} onScroll={event => {
          const el = event.currentTarget
          following.current = el.scrollHeight - el.clientHeight - el.scrollTop < 24
          if (following.current) setUnread(false)
        }}>
        {!messages.length && <div className="empty">
          <span className="symbol"><Icon name="chat" size={26} /></span>
          <h3>No messages yet</h3><p>{ended ? 'This session has ended.' : 'New messages will appear here.'}</p>
        </div>}
        {messages.map(item => item.sender === 'system'
          ? <p key={item.id} className="system">{item.text}</p>
          : <div key={item.id} className={'entry ' + item.sender}>
              <div className="meta"><strong>{item.sender === 'citizen' ? 'Citizen message' : 'Operator reply'}</strong>
                <time>{item.time}</time>
              </div>
              <p dir="auto">{item.text}</p>
              {item.sender === 'operator' && <small><Icon name="clock" size={14}/> Delivery unconfirmed</small>}
            </div>)}
      </div>
      <span className="sr" role="status">{unread ? 'New messages below' : ''}</span>
      {unread && <button className="quiet" aria-label="New messages" onClick={latest}>New messages <Icon name="down" /></button>}
    </div>
    {!ended && <form className="compose" onSubmit={send}>
      {children}
      <div className="writer">
        <label htmlFor="draft" className="sr">Message to citizen</label>
        <textarea id="draft" rows={1} value={draft} aria-describedby="send-hint" placeholder="Reply to citizen…"
          maxLength={2000} onChange={event => setDraft(event.target.value)}
          onKeyDown={event => {
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault()
              if (canSend && draft.trim()) event.currentTarget.form?.requestSubmit()
            }
          }} />
        <button className="primary" aria-label="Send message" disabled={!canSend || !draft.trim()}>
          <Icon name="send" size={18} />Send
        </button>
      </div>
      <small id="send-hint">{hint}</small>
    </form>}
  </>
}
