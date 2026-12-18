import { useRef, type ReactNode } from 'react'
import { appendPreset, presets, type RequestState } from '../emergencyRequest'
import { Icon } from './Interface'

type Props = {
  request: RequestState
  text: string
  change: (value: string) => void
  send: (text: string) => void
  separate: () => void
  children: ReactNode
}

const icons = ['care', 'alert', 'hand'] as const

export default function EmergencyHome({ request, text, change, send, separate, children }: Props) {
  const description = useRef<HTMLTextAreaElement>(null)
  const ready = request.phase === 'ready' || request.phase === 'rejected'
  const unknown = request.phase === 'unknown'
  const reenter = unknown && request.pending.hasText && request.pending.text === undefined
  const count = Array.from(text.trim()).length
  return <main id="main" tabIndex={-1} className={ready ? 'home ready' : 'home'}>
    <div className="request">
      <div className="intro">
        <h1 tabIndex={-1}>{unknown ? 'Request status unknown' : request.phase === 'conflict'
          ? 'Request conflict' : request.phase === 'sending' ? 'Sending SOS…' : 'Need emergency help?'}</h1>
        <p>This is a simulation. No emergency services will be contacted.</p>
      </div>
      <div role="status">
        {unknown && <p className="notice">We couldn’t confirm whether your request was saved. Retry the same SOS.</p>}
        {request.phase === 'sending' && <p>Waiting for server acknowledgement…</p>}
        {request.phase === 'conflict' && <p className="error">This request has different saved details. Check the original with the test operator before continuing.</p>}
        {'reason' in request && request.reason && <p className="error">{request.reason}</p>}
      </div>
      {ready && <>
        <button className="danger sos" onClick={() => send(text)}>
          <svg width="44" height="44" viewBox="0 0 44 44" aria-hidden="true" fill="none"
            stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round">
            <path d="M12 31V21a10 10 0 0 1 20 0v10M8 37h28v-6H8zM17 22a5 5 0 0 1 5-5M22 2v3M5 9l3 3m28 0 3-3M2 22h4m32 0h4"/>
          </svg>
          Send SOS
        </button>
        <p className="muted reassurance">No camera, location or description needed.</p>
      </>}
      {ready && <svg className="crossing" viewBox="0 0 440 105" fill="none" aria-hidden="true">
        <path fill="#dceefa" d="M0 105V72h23V50h23v55h22V63h14V44h24v61h219V62h24V39h18v66h22V60h14v13h37v32"/>
        <g stroke="currentColor" strokeWidth="2">
          <path d="M0 91h440M0 87Q86 77 125 16q95 128 190 0 39 61 125 71M125 105V17m190 88V17"/>
          <path opacity=".48" d="M41 79v11m22-21v21m21-34v34m22-55v55m36-52v52m19-35v35m19-21v21m19-13v13m21-10v10m21-13v13m19-21v21m19-35v35m19-52v52m36-55v55m22-34v34m21-21v21m22-11v11"/>
          <circle cx="125" cy="15" r="6" fill="white"/><circle cx="315" cy="15" r="6" fill="white"/>
        </g>
      </svg>}
    </div>
    <div className="details">
      {(ready || reenter) && <>
        <div className="row">
          <label htmlFor="initialMessage">{reenter ? 'Re-enter the original description' : <>Describe the emergency <span className="muted">(optional)</span></>}</label>
          <small id="counter">{count} / 1,000</small>
        </div>
        <textarea ref={description} id="initialMessage" rows={3} aria-describedby={count > 1000 ? 'counter length-error' : 'counter'}
          aria-invalid={count > 1000} value={text} onChange={e => change(e.target.value)}
          placeholder="What help do you need?" />
        {count > 1000 && <p id="length-error" className="error">Shorten the description to 1,000 characters.</p>}
        {ready && request.phase === 'rejected' && text.trim() && (
          <button className="quiet" onClick={() => send('')}>Send SOS without description</button>
        )}
      </>}
      {ready && <div className="quick" role="group" aria-label="Quick descriptions">
        <h2>Quick descriptions</h2>
        {presets.map((value, i) => <button key={value} onClick={() => {
          change(appendPreset(text, value))
          description.current?.focus()
        }}><span className={'glyph ' + icons[i]}><Icon name={icons[i]} /></span><span>{value}</span><Icon name="plus" size={18}/></button>)}
      </div>}
      {unknown && <button className="primary retry" disabled={reenter && !text.trim()} onClick={() => send(text)}>
        <Icon name="refresh"/>Retry same SOS
      </button>}
      {(unknown || request.phase === 'conflict') &&
        <button className="quiet" onClick={separate}>Start a separate request</button>}
    {ready && <details className="join">
      <summary>Return to an existing session</summary>
      {children}
    </details>}
    {ready && <details className="help"><summary>How this works</summary>
      <p>Use test details only. Tap a phrase to edit it, then choose Send SOS. You can also leave the description empty. After the request is saved, use text chat when an operator accepts.</p>
    </details>}
    </div>
  </main>
}
