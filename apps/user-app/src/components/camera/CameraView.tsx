import { useCamera } from '../../hooks/useCamera'
import { Icon, Status } from '../Interface'
import './CameraVIew.css'

export default function CameraView() {
  const { videoRef, isCameraOn, isLoading, error, startCamera, stopCamera } = useCamera()
  return <section className="camera">
    <div className="row">
      <h2>Signing preview</h2>
      <div role="status"><Status tone={isCameraOn ? 'good' : 'neutral'}>
        {isCameraOn ? 'Camera active' : isLoading ? 'Starting…' : 'Camera off'}
      </Status></div>
    </div>
    <div className="viewport">
      <video ref={videoRef} autoPlay playsInline muted aria-label="Live camera preview" />
      {!isCameraOn && <div><Icon name="hand" size={44}/>{isLoading ? 'Starting camera…' : 'Camera is off'}</div>}
    </div>
    {error && <p className="error" role="alert">{error}</p>}
    <p className="muted"><Icon name="shield" size={18}/> {isCameraOn ? 'Local preview only.' : 'Start camera to allow a local preview.'} No video is sent or recorded.</p>
    <button className={isCameraOn ? 'danger' : ''} onClick={() => isCameraOn || isLoading ? stopCamera() : void startCamera()}>
      <Icon name="video"/>{isLoading ? 'Cancel' : isCameraOn ? 'Stop camera' : 'Start camera'}
    </button>
  </section>
}
