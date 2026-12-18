import { Brand, Icon, Simulation } from './Interface'

export type Pane = 'directory' | 'chat' | 'context'

export default function AppNavigation({ pane, navigate, operator }: {
  pane: Pane; navigate: (pane: Pane) => void; operator: string
}) {
  return <header className="top">
    <div className="bar">
      <Brand/><h1>Control room</h1>
      <nav aria-label="Control room">
        <button aria-pressed={pane === 'directory'} onClick={() => navigate('directory')}>
          <Icon name="queue"/>Incidents
        </button>
        <button aria-pressed={pane === 'chat'} onClick={() => navigate('chat')}>
          <Icon name="chat"/>Messages
        </button>
        <button aria-pressed={pane === 'context'} onClick={() => navigate('context')}>
          <Icon name="info"/>Context
        </button>
      </nav>
      <select aria-label="Control room workspace" value={pane} onChange={event => navigate(event.target.value as Pane)}>
        <option value="directory">Incidents</option>
        <option value="chat">Messages</option>
        <option value="context">Context</option>
      </select>
      <Simulation/>
      <span className="identity"><Icon name="person"/>{operator}</span>
    </div>
  </header>
}
