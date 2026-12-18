import CameraView from './camera/CameraView'
import { Icon } from './Interface'

export default function SigningWorkspace({ back }: { back?: () => void }) {
  return <section className="panel signing" aria-label="Camera and signing">
    <CameraView />
    <div className="transcript">
      <h2><Icon name="hand"/> ISL to English</h2>
      <p>Live translation and transcript review are unavailable in this simulation. Use quick messages or type instead.</p>
    </div>
    {back && <button onClick={back}>Return to messages</button>}
  </section>
}
