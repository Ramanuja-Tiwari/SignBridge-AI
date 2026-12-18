import type { EmergencySession } from '../App'
import { Icon, Status } from './Interface'

type Props = {
  sessions: EmergencySession[]
  selected: string
  waiting: number
  active: number
  tab: 'waiting' | 'active'
  change: (tab: 'waiting' | 'active') => void
  accept: (id: string) => void
  open: (id: string) => void
  refresh: () => void
  loading: boolean
  busy: string
  failed: boolean
}

export default function IncidentDirectory({ sessions, selected, waiting, active, tab, change,
  accept, open, refresh, loading, busy, failed }: Props) {
  return <section className="panel directory" aria-labelledby="directory-title">
    <div className="row title">
      <h2 id="directory-title"><Icon name="queue"/> Incident directory</h2>
      <button onClick={refresh} className="quiet" aria-label="Refresh queue" title="Refresh queue"><Icon name="refresh"/></button>
    </div>
    <div className="filters" role="group" aria-label="Incident queue">
      <button aria-pressed={tab === 'waiting'} onClick={() => change('waiting')}>Waiting ({waiting})</button>
      <button aria-pressed={tab === 'active'} onClick={() => change('active')}>Active ({active})</button>
    </div>
    <div className="incidents" aria-busy={loading}>
      {loading ? <div className="loading" role="status">Loading requests…<span aria-hidden="true"/></div> : sessions.length === 0 ?
        <div className="empty">
          <span className="symbol"><Icon name="queue" size={25}/></span>
          <h3>{failed ? 'Queue unavailable' : tab === 'waiting' ? 'No waiting requests' : 'No active sessions'}</h3>
          <p>{failed ? 'Refresh to try again.' : tab === 'waiting' ? 'New SOS requests will appear here.' : 'Accepted requests will appear here.'}</p>
        </div> : sessions.map(row => {
          const id = row.session_id
          const current = selected === id
          return <article key={id} aria-current={current} className={current ? 'selected' : ''}>
            <div className="row">
              <Status tone={tab === 'waiting' ? 'wait' : 'good'}>{current ? 'Selected · Active' : tab === 'waiting' ? 'Waiting' : 'Active'}</Status>
              {row.created_at && <time dateTime={row.created_at}>{new Date(row.created_at).toLocaleString([], {
                day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit',
              })}</time>}
            </div>
            <h3 id={'citizen-' + id}>{row.citizen_id}</h3>
            <details className="identifier"><summary>Ref <code>{id.slice(0,8)}…</code></summary><code>{id}</code></details>
            {!row.initial_message ? <p className="muted">No description provided</p> :
              row.initial_message.length > 130 || row.initial_message.split('\n').length > 4 ?
                <details className="excerpt">
                  <summary>{Array.from(row.initial_message).slice(0, 90).join('').trim()}… <span>Full description</span></summary>
                  <p className="verbatim">{row.initial_message}</p>
                </details> : <p className="verbatim">{row.initial_message}</p>}
            <button aria-describedby={'citizen-' + id} className={tab === 'waiting' ? 'primary' : ''} disabled={Boolean(busy)}
              onClick={() => tab === 'waiting' ? accept(id) : open(id)}>
              {busy === id ? 'Working…' : tab === 'waiting' ? 'Accept' : current ? 'View conversation' : 'Open chat'}
              <Icon name="next" size={16}/>
            </button>
          </article>
        })}
    </div>
    <p className="sync"><Icon name="refresh" size={15}/> Refreshes every 15s while visible</p>
  </section>
}
