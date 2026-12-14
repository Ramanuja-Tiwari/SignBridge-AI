
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

from ai.inference.include_predictor import IncludePredictor

from test_video_prediction import extract_video_landmarks


def shift_landmarks(sequence, dx=0.0, dy=0.0):

    result = sequence.copy()

    result[:, 0::2] += dx
    result[:, 1::2] += dy

    return result


def scale_landmarks(sequence, scale):

    result = sequence.copy()

    result[:, 0::2] = (
        (result[:, 0::2] - 0.5) * scale + 0.5
    )

    result[:, 1::2] = (
        (result[:, 1::2] - 0.5) * scale + 0.5
    )

    return result


def change_duration(sequence, factor):

    new_length = max(
        20,
        min(169, round(len(sequence) * factor))
    )

    indices = np.linspace(
        0,
        len(sequence) - 1,
        new_length
    )

    indices = np.round(indices).astype(int)

    return sequence[indices].copy()


def evaluate(predictor, name, sequence, expected):

    result = predictor.predict(
        sequence,
        top_k=5
    )

    predicted = result["prediction"]

    top5 = [
        item["label"]
        for item in result["top_predictions"]
    ]

    correct = predicted.lower() == expected

    top5_correct = expected in [
        label.lower() for label in top5
    ]

    print("\n" + "-" * 55)

    print("Test:", name)

    print("Frames:", len(sequence))

    print("Expected:", expected)

    print("Predicted:", predicted)

    print(
        "Confidence:",
        f"{result['confidence'] * 100:.2f}%"
    )

    print("Top-1 correct:", correct)

    print("Top-5 correct:", top5_correct)

    print("Top-5:", ", ".join(top5))

    return correct


def main():

    video = (
        ROOT
        / "research"
        / "test_videos"
        / "hospital_01.MOV"
    )

    expected = "hospital"

    predictor = IncludePredictor(device="cpu")

    original = extract_video_landmarks(
        video,
        preview=False
    )

    tests = {
        "Original video": original,

        "Shift left 10%":
            shift_landmarks(original, dx=-0.10),

        "Shift right 10%":
            shift_landmarks(original, dx=0.10),

        "Shift up 10%":
            shift_landmarks(original, dy=-0.10),

        "Shift down 10%":
            shift_landmarks(original, dy=0.10),

        "Smaller body scale 0.8":
            scale_landmarks(original, 0.8),

        "Larger body scale 1.2":
            scale_landmarks(original, 1.2),

        "Larger body scale 1.5":
            scale_landmarks(original, 1.5),

        "Faster gesture 0.7x frames":
            change_duration(original, 0.7),

        "Slower gesture 1.5x frames":
            change_duration(original, 1.5),

        "Slower gesture 2x frames":
            change_duration(original, 2.0),

        "Combined webcam variation":
            shift_landmarks(
                scale_landmarks(original, 1.3),
                dx=0.10,
                dy=0.05
            )
    }

    results = {}

    for name, sequence in tests.items():

        results[name] = evaluate(
            predictor,
            name,
            sequence,
            expected
        )

    print("\n" + "=" * 55)

    print("ROBUSTNESS TEST SUMMARY")

    print("=" * 55)

    for name, correct in results.items():

        status = "PASS" if correct else "FAIL"

        print(f"[{status}] {name}")

    passed = sum(results.values())

    print(
        f"\nPassed: {passed}/{len(results)}"
    )

    print(
        f"Robustness test success rate: "
        f"{passed / len(results) * 100:.2f}%"
    )


if __name__ == "__main__":

    main()
