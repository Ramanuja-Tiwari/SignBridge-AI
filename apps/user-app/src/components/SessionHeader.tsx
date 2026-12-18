import type { Status as Lifecycle } from '../emergencyRequest'
import { Icon, Reference, SignalThread, Status } from './Interface'

type Props = {
  id: string
  accepted: boolean
  status?: Lifecycle
  description: string
  channel: string
  notice: string
  disconnect: () => void
  reconnect: () => void
  separate: () => void
}

export default function SessionHeader({ id, accepted, status, description, channel, notice, disconnect, reconnect, separate }: Props) {
  const ended = status === 'ended'
  const online = channel === 'connected'
  return <section className="receipt" aria-labelledby="receipt-title">
    <h1 className="sr" id="receipt-title" tabIndex={-1}>Emergency communication</h1>
    <div className="row">
      <div role="status" aria-atomic="true">
        <SignalThread status={status} wasAccepted={accepted}/>
        {ended && <p className="outcome">Rescue outcome unverified.</p>}
      </div>
      {!ended && <div className="actions">
        <span role="status"><Status tone={online ? 'good' : channel === 'connecting' ? 'wait' : 'bad'}>Chat {channel}</Status></span>
        {!online && channel !== 'connecting' && <button onClick={reconnect}>Reconnect chat</button>}
      </div>}
    </div>
    {notice && <p className="error" role="status"><Icon name="alert" size={18}/> {notice}
      {!online && status && !ended && ' Your request is still saved.'}</p>}
    <details>
      <summary>Reference <code>{id.slice(0,8)}…</code> and details</summary>
      <Reference id={id} key={id}/>
      {description && <p tabIndex={0} className="verbatim">{description}</p>}
      <p className="muted">Location sharing and response tracking are unavailable.</p>
      <div className="actions">
        {online && !ended && <button onClick={disconnect}>Disconnect chat</button>}
        {!ended && <button onClick={separate}>Start a separate request</button>}
      </div>
    </details>
    {ended && <button className="primary" onClick={separate}>Start a separate request</button>}
  </section>
}
