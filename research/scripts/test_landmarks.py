
import sys
import time
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

from ai.preprocessing.landmark_extractor import LandmarkExtractor


def main():

    extractor = LandmarkExtractor()

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        extractor.close()
        raise RuntimeError("Unable to open webcam")

    print("Webcam initialized")
    print("Press Q to exit")

    previous_time = time.perf_counter()

    try:

        while True:

            success, frame = cap.read()

            if not success:
                print("Unable to read frame")
                break

            result = extractor.extract(
                frame,
                draw=True
            )

            features = result["features"]

            valid_features = np.count_nonzero(
                np.isfinite(features)
            )

            current_time = time.perf_counter()

            fps = 1 / max(
                current_time - previous_time,
                1e-6
            )

            previous_time = current_time

            display_frame = cv2.flip(
                result["frame"],
                1
            )

            information = [
                f"FPS: {fps:.1f}",
                f"Pose: {result['pose_detected']}",
                f"Hands: {result['hands_detected']}",
                f"Features: {features.shape[0]}",
                f"Valid features: {valid_features}/134"
            ]

            for index, text in enumerate(information):

                cv2.putText(
                    display_frame,
                    text,
                    (15, 30 + index * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            cv2.imshow(
                "SignBridge AI - Landmark Test",
                display_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        extractor.close()
        cv2.destroyAllWindows()

        print("Camera released")


if __name__ == "__main__":
    main()
