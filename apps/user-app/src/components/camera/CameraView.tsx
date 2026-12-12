
import { useCamera } from '../../hooks/useCamera'
import './CameraView.css'

export default function CameraView() {
  const {
    videoRef,
    isCameraOn,
    isLoading,
    error,
    startCamera,
    stopCamera,
  } = useCamera()

  return (
    <section className="camera-card">
      <div className="camera-header">
        <div>
          <div className="section-kicker">
            SIGN LANGUAGE INPUT
          </div>

          <h2>Live Camera</h2>
        </div>

        <span
          className={`camera-status ${
            isCameraOn ? 'active' : ''
          }`}
          role="status"
        >
          {isCameraOn
            ? 'Camera Active'
            : isLoading
              ? 'Starting'
              : 'Camera Off'}
        </span>
      </div>

      <div className="camera-viewport">
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          className="camera-video"
          aria-label="Live camera preview"
        />

        {!isCameraOn && (
          <div className="camera-placeholder">
            <svg
              width="44"
              height="44"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
              aria-hidden="true"
            >
              <rect
                x="2"
                y="5"
                width="14"
                height="14"
                rx="3"
              />
              <path d="m16 10 6-4v12l-6-4" />
            </svg>

            <h3>
              {isLoading
                ? 'Starting camera...'
                : 'Camera is off'}
            </h3>

            <p>
              Enable your camera to begin sign language input.
            </p>
          </div>
        )}
      </div>

      {error && (
        <div className="camera-error" role="alert">
          {error}
        </div>
      )}

      <div className="camera-controls">
        {isCameraOn || isLoading ? (
          <button
            type="button"
            className="camera-stop-button"
            onClick={stopCamera}
          >
            {isLoading ? 'Cancel' : 'Stop Camera'}
          </button>
        ) : (
          <button
            type="button"
            className="camera-start-button"
            onClick={() => void startCamera()}
          >
            Start Camera
          </button>
        )}
      </div>

      <p className="camera-footnote">
        Your camera feed is processed locally on your device.
        Sign language recognition will be enabled in the next stage.
      </p>
    </section>
  )
}
