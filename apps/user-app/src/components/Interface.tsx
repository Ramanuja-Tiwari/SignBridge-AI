import { useEffect, useRef, useState, type ReactNode } from 'react'

const shapes = {
  shield: 'M12 2 3 6v5q0 7 9 11 9-4 9-11V6zM8 12l3 3 5-6',
  pulse: 'M2 12h4l3-7 5 14 3-7h5',
  link: 'M5 6a9 9 0 0 0 0 12M8 9a5 5 0 0 0 0 6m11-9a9 9 0 0 1 0 12m-3-9a5 5 0 0 1 0 6M14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
  sos: 'M5 18v-6a7 7 0 0 1 14 0v6M3 21h18v-3H3zM12 1v1M1 5l2 2m20-2-2 2M9 13v-1q0-2 2-3',
  chat: 'M5 4h14q2 0 2 2v10q0 2-2 2h-9l-6 4v-4q-2 0-2-2V7q0-3 3-3zM7 9h9M7 13h6',
  video: 'M4 5h10q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V7q0-2 2-2zM16 10l6-4v12l-6-4',
  send: 'M3 3l19 9-19 9 3-9zM6 12h9',
  plus: 'M5 12h14M12 5v14',
  care: 'M5 6h14q2 0 2 2v10q0 2-2 2H5q-2 0-2-2V8q0-2 2-2M9 6V3h6v3M9 13h6m-3-3v6',
  alert: 'M11 4q1-2 2 0l9 15q1 2-2 2H4q-3 0-2-2zM12 9v5m0 3v.1',
  check: 'M8 12l3 3 5-6M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0',
  clock: 'M12 6v6l4 2M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0',
  person: 'M16 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0M4 21a8 6 0 0 1 16 0',
  pin: 'M12 22S4 15 4 10a8 8 0 0 1 16 0c0 5-8 12-8 12M15 10a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  queue: 'M3 5h3v3H3zM3 16h3v3H3zM10 6.5h11m-11 11h11M3 12h18',
  info: 'M12 11v6m0-10v.2M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0',
  refresh: 'M20 4v6h-6M4 20v-6h6M20 10a8 8 0 0 0-15-2m-1 6a8 8 0 0 0 15 2',
  next: 'M9 5l7 7-7 7',
  down: 'M5 9l7 7 7-7',
  close: 'M6 6l12 12M6 18L18 6',
  copy: 'M9 9h12v12H9zM5 15H3V3h12v2',
  overview: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  phone: 'M2 16v-3C3 7 21 7 22 13v3l-5 1-1-4q-4-1-8 0l-1 4z',
  signal: 'M4 19v-2m5 2v-6m5 6V9m5 10V5',
  team: 'M13 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0M2 20a7 5 0 0 1 14 0M17 5q6 3 0 7m1 3q4 1 4 5',
  flask: 'M9 3h6M10 3v7L4 20q0 1 2 1h12q2 0 2-1l-6-10V3M8 14h8',
  hand: 'M5 13V6a1.6 1.6 0 0 1 3.2 0v6-8a1.6 1.6 0 0 1 3.2 0v8-9a1.6 1.6 0 0 1 3.2 0v9-7a1.6 1.6 0 0 1 3.2 0v10l2-3q3-2 2 1l-3 6q-2 3-7 3-7 0-7-9z',
}

export function Icon({ name, size = 20 }: { name: keyof typeof shapes; size?: number }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none"
    stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
    <path d={shapes[name]} />
  </svg>
}

export function Brand() {
  return <div className="brand">
    <svg aria-hidden="true" width="36" height="36" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40"><rect width="40" height="40" rx="11" fill="#255cec"/><path d="M6 25h5V13m18 0v12h5M11 16q9 16 18 0M16 24v5m8-5v5" fill="none" stroke="white" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round"/><circle cx="20" cy="12" r="4" fill="#72ffdb"/></svg>
    SignBridge
  </div>
}


type SignalProps = {
  status?: 'waiting' | 'active' | 'ended'
  created?: string
  wasAccepted?: boolean
  accepted?: string | null
  ended?: string | null
}

export function SignalThread({ status, created, accepted, wasAccepted, ended }: SignalProps) {
  if (!status) return <p className="checking"><Icon name="clock"/> Session status unverified</p>
  function event(icon: keyof typeof shapes, label: string, stamp?: string | null) {
    return <li key={label} className={'step ' + icon}>
      <Icon name={icon} size={21}/>
      <span>{label}{stamp && <time dateTime={stamp}>{new Date(stamp).toLocaleString()}</time>}</span>
    </li>
  }
  return <ol aria-label="Communication progress" className="signal-thread">
    {event('check', 'Request saved', created)}
    {status === 'waiting' && event('clock', 'Waiting for an operator')}
    {(status === 'active' || (status === 'ended' && (wasAccepted || accepted))) && event('check', 'Operator accepted', accepted)}
    {status === 'ended' && event('phone', 'Communication ended', ended)}
  </ol>
}

export function Simulation() {
  return <span className="simulation"><Icon name="flask" size={16} />Simulation</span>
}

export function Status({ tone, children }: {
  tone: 'good' | 'wait' | 'bad' | 'neutral'; children: ReactNode
}) {
  return <span className={'badge ' + tone}>
    <Icon name={tone === 'bad' ? 'alert' : tone === 'good' ? 'check' : tone === 'wait' ? 'clock' : 'info'} size={16}/>{children}</span>
}

export function Reference({ id }: { id: string }) {
  const [feedback, setFeedback] = useState('')
  async function copy() {
    try {
      await navigator.clipboard.writeText(id)
      setFeedback('Copied')
    } catch {
      setFeedback('Select the reference to copy it manually.')
    }
  }
  return <div className="reference">
    <code>{id}</code>
    <button className="quiet" aria-label="Copy emergency reference" title="Copy emergency reference" onClick={copy}>
      <Icon name="copy" size={17} />
    </button>
    <span role="status">{feedback}</span>
  </div>
}

export function ConfirmDialog({ title, children, action, onCancel, onConfirm }: {
  title: string; children: ReactNode; action: string; onCancel: () => void; onConfirm: () => void
}) {
  const modal = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = modal.current!
    dialog.showModal()
    dialog.querySelector('button')?.focus()
    return () => dialog.close()
  }, [])
  function dismiss(confirm: boolean) {
    modal.current?.close()
    if (confirm) onConfirm()
    else onCancel()
  }
  return <dialog ref={modal} aria-labelledby="confirm-title" aria-describedby="confirm-body"
    onCancel={event => { event.preventDefault(); dismiss(false) }}>
    <h2 id="confirm-title">{title}</h2>
    <div id="confirm-body">{children}</div>
    <div className="actions">
      <button onClick={() => dismiss(false)}>Cancel</button>
      <button className="danger" onClick={() => dismiss(true)}>{action}</button>
    </div>
  </dialog>
}
