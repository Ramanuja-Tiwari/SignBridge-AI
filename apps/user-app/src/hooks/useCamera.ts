
import { useEffect, useRef, useState } from 'react'

export function useCamera() {
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const requestRef = useRef(0)

  const [isCameraOn, setIsCameraOn] = useState(false)
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState('')

  async function startCamera() {
    if (streamRef.current || isLoading) return

    const requestId = ++requestRef.current

    setError('')
    setIsLoading(true)

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error(
          'Camera access is unavailable. Use localhost or HTTPS.',
        )
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: 'user',
        },
        audio: false,
      })

      // Discard the stream if the request was cancelled.
      if (requestId !== requestRef.current) {
        stream.getTracks().forEach((track) => track.stop())
        return
      }

      streamRef.current = stream

      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }

      if (requestId === requestRef.current) {
        setIsCameraOn(true)
      }
    } catch (err) {
      if (requestId !== requestRef.current) return

      streamRef.current?.getTracks().forEach(
        (track) => track.stop(),
      )

      streamRef.current = null

      if (videoRef.current) {
        videoRef.current.srcObject = null
      }

      setIsCameraOn(false)

      if (err instanceof DOMException) {
        switch (err.name) {
          case 'NotAllowedError':
            setError('Camera permission was denied.')
            break

          case 'NotFoundError':
            setError('No camera was found on this device.')
            break

          case 'NotReadableError':
            setError('Camera is unavailable or being used by another application.')
            break

          default:
            setError(err.message)
        }
      } else {
        setError(
          err instanceof Error
            ? err.message
            : 'Unable to access the camera.',
        )
      }
    } finally {
      if (requestId === requestRef.current) {
        setIsLoading(false)
      }
    }
  }

  function stopCamera() {
    requestRef.current++

    streamRef.current?.getTracks().forEach(
      (track) => track.stop(),
    )

    streamRef.current = null

    if (videoRef.current) {
      videoRef.current.srcObject = null
    }

    setIsCameraOn(false)
    setIsLoading(false)
    setError('')
  }

  useEffect(() => {
    return () => {
      requestRef.current++

      streamRef.current?.getTracks().forEach(
        (track) => track.stop(),
      )

      streamRef.current = null
    }
  }, [])

  return {
    videoRef,
    isCameraOn,
    isLoading,
    error,
    startCamera,
    stopCamera,
  }
}
