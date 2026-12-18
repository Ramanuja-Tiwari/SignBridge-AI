import type { EmergencySession } from '../App'
import { Icon, Reference, SignalThread, Status } from './Interface'

type Props = {
  session?: EmergencySession
  connected: boolean
  connecting: boolean
  endedId: string
}

export default function ResponseContext({ session, connected, connecting, endedId }: Props) {
  return <aside className="panel context" aria-label="Response context">
    <h2 className="title"><Icon name="pulse"/>Response context</h2>
    {session ? <>
      <section>
        <div className="row"><h3>Signal Thread</h3><Status tone="good">Active</Status></div>
        <SignalThread status={session.status} created={session.created_at} accepted={session.connected_at}/>
        <div className="channel"><Icon name="link" size={18}/>
          {connected ? 'Chat connected' : connecting ? 'Connecting to chat' : 'Chat offline'}
        </div>
      </section>
      <section>
        <h3>Session details</h3>
        <Reference id={session.session_id} key={session.session_id}/>
        <dl><dt>Citizen</dt><dd>{session.citizen_id}</dd>
          <dt>Operator</dt><dd>{session.operator_id || 'Unavailable'}</dd></dl>
        {session.initial_message && <details><summary>Emergency description</summary>
          <p className="verbatim">{session.initial_message}</p></details>}
      </section>
    </> : endedId ? <section>
      <h3>Last session</h3>
      <Reference id={endedId} key={endedId}/>
      <SignalThread status="ended"/>
      <p className="muted">Rescue outcome unverified.</p>
    </section> : <section>
      <h3>Signal Thread</h3>
      <p className="muted">Select an active incident to see its confirmed events and participants.</p>
    </section>}
    <details className="planned"><summary>Unavailable in this simulation</summary>
      <ul>
        <li><Icon name="pin"/>Location and maps</li>
        <li><Icon name="care"/>Medical profile</li>
        <li><Icon name="hand"/>ISL and AI assistance</li>
        <li><Icon name="team"/>Teams and coordination</li>
        <li><Icon name="check"/>Rescue verification</li>
        <li><Icon name="chat"/>Family notifications</li>
      </ul>
      <p>Incident history and settings are planned.</p>
    </details>
  </aside>
}
