
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

from ai.inference.include_predictor import IncludePredictor


def main():

    predictor = IncludePredictor(
        device="cpu"
    )

    rng = np.random.default_rng(42)

    # Synthetic landmark sequence
    landmarks = rng.random(
        (60, 134)
    ).astype(np.float32)

    result = predictor.predict(
        landmarks,
        top_k=5
    )

    print("\n--- PREDICTION RESULTS ---")

    print("Frames:", result["frames"])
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

    for rank, prediction in enumerate(
        result["top_predictions"],
        start=1
    ):

        print(
            f"{rank}. {prediction['label']} - "
            f"{prediction['confidence'] * 100:.2f}%"
        )

    # Verify output
    assert len(result["top_predictions"]) == 5

    assert 0 <= result["confidence"] <= 1

    print("\n[PASS] Prediction output is valid")

    # Test repeated inference consistency
    second_result = predictor.predict(
        landmarks,
        top_k=5
    )

    first_scores = [
        item["confidence"]
        for item in result["top_predictions"]
    ]

    second_scores = [
        item["confidence"]
        for item in second_result["top_predictions"]
    ]

    first_labels = [
        item["label"]
        for item in result["top_predictions"]
    ]

    second_labels = [
        item["label"]
        for item in second_result["top_predictions"]
    ]

    assert first_labels == second_labels

    assert np.allclose(
        first_scores,
        second_scores,
        atol=1e-6
    )

    print("[PASS] Predictions are consistent")

    print("\nALL PREDICTOR TESTS PASSED")


if __name__ == "__main__":

    main()

