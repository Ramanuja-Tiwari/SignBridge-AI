import type { ReactNode } from 'react'
import type { EmergencySession } from '../App'
import { Icon, Status } from './Interface'

type Props = {
  session?: EmergencySession
  connected: boolean
  connecting: boolean
  notice: string
  busy: boolean
  end: () => void
  reconnect: () => void
  children: ReactNode
}

export default function SessionWorkspace({ session, connected, connecting, notice, busy, end, reconnect, children }: Props) {
  return <section className="panel communication" aria-label="Active communications">
    {!session ? <>
      <h2 className="title"><Icon name="chat"/> Communication</h2>
      <div className="empty">
        <span className="symbol"><Icon name="chat" size={30}/></span>
        <h2>No incident selected</h2>
        <p>Accept a waiting request or open an active session from the incident directory.</p>
        <p role="status">{notice}</p>
      </div>
    </> : <>
      <div className="selected-info">
        <div className="row">
          <h2><Icon name="person"/> {session.citizen_id}</h2>
          <Status tone={connected ? 'good' : connecting ? 'wait' : 'bad'}>
            {connected ? 'Chat connected' : connecting ? 'Connecting' : 'Chat offline'}
          </Status>
        </div>
        <p className="chat-ref">Ref <code>{session.session_id}</code></p>
        <div className="description">
          <strong>Citizen description</strong>
          <p className="verbatim" tabIndex={0}>{session.initial_message || 'No description provided'}</p>
        </div>
        <div className="row controls">
          <span><Icon name="video" size={17}/> Video and ISL unavailable</span>
          {!connected && !connecting && <button onClick={reconnect}>Reconnect chat</button>}
          <button className="end" disabled={busy} onClick={end}><Icon name="phone" size={17}/> End session</button>
        </div>
      </div>
      <p role="status" className={!notice || (connected && notice.startsWith('Chat connected')) ? 'sr' : 'error'}>{notice}</p>
      {children}
    </>}
  </section>
}
