
import sys
import time
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

from ai.preprocessing.landmark_extractor import (
    LandmarkExtractor
)

from ai.inference.include_predictor import (
    IncludePredictor
)


MAX_FRAMES = 169

MIN_FRAMES = 20


def main():

    predictor = IncludePredictor(
        device="cpu"
    )

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        cap.release()

        raise RuntimeError(
            "Unable to open webcam."
        )

    extractor = None

    recording = False

    landmark_buffer = []

    prediction_text = "No prediction yet"

    status_text = "Press S to start"

    fps = 0.0

    previous_time = time.perf_counter()

    try:

        extractor = LandmarkExtractor()

        print("\n--- SIGNBRIDGE LIVE RECOGNITION ---")

        print("S : Start recording")
        print("E : End recording and predict")
        print("R : Reset")
        print("Q : Quit")

        while True:

            success, frame = cap.read()

            if not success:
                break

            result = extractor.extract(
                frame,
                draw=True
            )

            if recording:

                landmark_buffer.append(
                    result["features"].copy()
                )

                if len(landmark_buffer) >= MAX_FRAMES:

                    recording = False

                    status_text = (
                        "Buffer full. Press E to predict."
                    )

            # Calculate processing FPS
            current_time = time.perf_counter()

            elapsed = current_time - previous_time

            previous_time = current_time

            if elapsed > 0:

                current_fps = 1.0 / elapsed

                fps = (
                    0.9 * fps + 0.1 * current_fps
                    if fps > 0
                    else current_fps
                )

            # Mirror display only
            display = cv2.flip(
                result["frame"],
                1
            )

            status = (
                "RECORDING"
                if recording
                else "READY"
            )

            color = (
                (0, 0, 255)
                if recording
                else (0, 255, 0)
            )

            cv2.putText(
                display,
                status,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

            cv2.putText(
                display,
                f"Frames: {len(landmark_buffer)}/{MAX_FRAMES}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display,
                f"FPS: {fps:.1f}",
                (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display,
                f"Hands: {result['hands_detected']}",
                (15, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display,
                prediction_text,
                (15, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

            cv2.putText(
                display,
                status_text,
                (15, 195),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow(
                "SignBridge AI - Live Recognition",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            # Start gesture capture
            if key == ord("s"):

                landmark_buffer.clear()

                recording = True

                prediction_text = "Recording gesture..."

                status_text = "Press E when finished"

                print("\nRecording started")

            # Stop and predict
            elif key == ord("e"):

                recording = False

                if len(landmark_buffer) < MIN_FRAMES:

                    status_text = "Too few frames. Retry."

                    print(
                        "Not enough frames:",
                        len(landmark_buffer)
                    )

                    continue

                try:

                    sequence = np.asarray(
                        landmark_buffer,
                        dtype=np.float32
                    )

                    prediction = predictor.predict(
                        sequence,
                        top_k=5
                    )

                    label = prediction["prediction"]

                    confidence = (
                        prediction["confidence"] * 100
                    )

                    prediction_text = (
                        f"{label}: {confidence:.2f}%"
                    )

                    status_text = "Press S for next sign"

                    print("\n--- LIVE PREDICTION ---")

                    print("Frames:", len(sequence))

                    print("Prediction:", label)

                    print(
                        "Confidence:",
                        f"{confidence:.2f}%"
                    )

                    print(
                        "Inference latency:",
                        prediction["latency_ms"],
                        "ms"
                    )

                    print("\nTop 5 predictions:")

                    for rank, item in enumerate(
                        prediction["top_predictions"],
                        start=1
                    ):

                        print(
                            f"{rank}. {item['label']} - "
                            f"{item['confidence'] * 100:.2f}%"
                        )

                except Exception as error:

                    status_text = "Prediction failed"

                    print("[ERROR]", error)

            # Reset capture
            elif key == ord("r"):

                recording = False

                landmark_buffer.clear()

                prediction_text = "No prediction yet"

                status_text = "Press S to start"

                print("\nReset completed")

            # Exit application
            elif key == ord("q"):

                break

    finally:

        cap.release()

        if extractor is not None:

            extractor.close()

        cv2.destroyAllWindows()

        print("\nWebcam released successfully")


if __name__ == "__main__":

    main()
