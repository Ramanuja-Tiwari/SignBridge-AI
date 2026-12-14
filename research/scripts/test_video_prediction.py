
import sys
import time
import argparse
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


def extract_video_landmarks(video_path, preview=False):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():

        cap.release()

        raise RuntimeError(
            f"Unable to open video: {video_path}"
        )

    extractor = None

    landmarks = []

    pose_frames = 0
    hand_frames = 0
    two_hand_frames = 0

    fps = cap.get(cv2.CAP_PROP_FPS)

    start_time = time.perf_counter()

    try:

        extractor = LandmarkExtractor()

        while True:

            success, frame = cap.read()

            if not success:
                break

            result = extractor.extract(
                frame,
                draw=preview
            )

            landmarks.append(
                result["features"]
            )

            if result["pose_detected"]:
                pose_frames += 1

            if result["hands_detected"] > 0:
                hand_frames += 1

            if result["hands_detected"] == 2:
                two_hand_frames += 1

            if preview:

                cv2.imshow(
                    "SignBridge - Video Analysis",
                    result["frame"]
                )

                delay = (
                    max(1, int(1000 / fps))
                    if fps > 0
                    else 33
                )

                if cv2.waitKey(delay) & 0xFF == ord("q"):

                    raise RuntimeError(
                        "Video analysis cancelled."
                    )

    finally:

        cap.release()

        if extractor is not None:
            extractor.close()

        cv2.destroyAllWindows()

    if not landmarks:

        raise RuntimeError(
            "No video frames extracted."
        )

    sequence = np.asarray(
        landmarks,
        dtype=np.float32
    )

    elapsed = time.perf_counter() - start_time

    total_frames = len(sequence)

    print("\n--- LANDMARK EXTRACTION ---")

    print("Video:", video_path.name)
    print("Source FPS:", round(fps, 2))
    print("Total frames:", total_frames)
    print("Landmark shape:", sequence.shape)

    print(
        "Pose detection:",
        f"{pose_frames}/{total_frames}"
    )

    print(
        "Hand detection:",
        f"{hand_frames}/{total_frames}"
    )

    print(
        "Both hands detected:",
        f"{two_hand_frames}/{total_frames}"
    )

    print(
        "Missing coordinates:",
        np.isnan(sequence).sum()
    )

    print(
        "Extraction time:",
        f"{elapsed:.2f} seconds"
    )

    if total_frames > 169:

        raise ValueError(
            "Video exceeds 169 frames. "
            "Use a shorter isolated sign clip."
        )

    return sequence


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "video",
        type=Path,
        help="Path to an ISL video"
    )

    parser.add_argument(
        "--expected",
        type=str,
        default=None,
        help="Expected ISL class"
    )

    parser.add_argument(
        "--preview",
        action="store_true",
        help="Display MediaPipe landmarks"
    )

    args = parser.parse_args()

    if not args.video.is_file():

        raise FileNotFoundError(args.video)

    predictor = IncludePredictor(
        device="cpu"
    )

    sequence = extract_video_landmarks(
        args.video,
        preview=args.preview
    )

    result = predictor.predict(
        sequence,
        top_k=5
    )

    print("\n--- PREDICTION RESULTS ---")

    print("Prediction:", result["prediction"])

    print(
        "Confidence:",
        f"{result['confidence'] * 100:.2f}%"
    )

    print(
        "Inference latency:",
        result["latency_ms"],
        "ms"
    )

    print("\nTop 5 predictions:")

    for rank, item in enumerate(
        result["top_predictions"],
        start=1
    ):

        print(
            f"{rank}. {item['label']} - "
            f"{item['confidence'] * 100:.2f}%"
        )

    if args.expected:

        expected = args.expected.strip().lower()

        predicted = result["prediction"].lower()

        top_labels = [
            item["label"].lower()
            for item in result["top_predictions"]
        ]

        print("\n--- EVALUATION ---")

        print("Expected:", expected)
        print("Predicted:", predicted)

        print(
            "Top-1 correct:",
            predicted == expected
        )

        print(
            "Top-5 correct:",
            expected in top_labels
        )


if __name__ == "__main__":

    main()
