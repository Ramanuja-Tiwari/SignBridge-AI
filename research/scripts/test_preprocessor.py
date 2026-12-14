
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

from ai.preprocessing.include_preprocessor import (
    IncludePreprocessor
)


def main():

    preprocessor = IncludePreprocessor(
        device="cpu"
    )

    rng = np.random.default_rng(42)

    # Simulate 60 frames of landmark coordinates
    landmarks = rng.random(
        (60, 134)
    ).astype(np.float32)

    # Introduce missing landmarks
    landmarks[10:15, 50:92] = np.nan
    landmarks[20:25, 92:134] = np.nan

    # Known values for scaling verification
    landmarks[0, 0] = 0.5
    landmarks[0, 1] = 0.5

    print("Original shape:", landmarks.shape)

    print(
        "Missing values:",
        np.isnan(landmarks).sum()
    )

    tensor = preprocessor.preprocess(
        landmarks
    )

    print("\nPreprocessing completed")

    print("Tensor shape:", tensor.shape)
    print("Tensor dtype:", tensor.dtype)
    print("Tensor device:", tensor.device)

    # Test 1: Tensor dimensions
    assert tensor.shape == (1, 169, 134)

    print("[PASS] Correct tensor shape")

    # Test 2: Data type
    assert tensor.dtype == torch.float32

    print("[PASS] Correct data type")

    # Test 3: Missing values removed
    assert torch.isfinite(tensor).all()

    print("[PASS] No NaN or infinite values")

    # Test 4: Zero padding
    assert torch.all(tensor[0, 60:, :] == 0)

    print("[PASS] Zero padding")

    # Test 5: Coordinate scaling
    assert tensor[0, 0, 0].item() == 960
    assert tensor[0, 0, 1].item() == 540

    print("[PASS] Coordinate scaling")

    # Test 6: Interpolation
    sample = np.array(
        [[0.2], [np.nan], [0.6]],
        dtype=np.float32
    )

    result = preprocessor.interpolate_landmarks(
        sample
    )

    assert np.isclose(result[1, 0], 0.4)

    print("[PASS] Linear interpolation")

    # Test 7: Entirely missing hand
    one_hand = landmarks.copy()
    one_hand[:, 92:134] = np.nan

    result = preprocessor.preprocess(one_hand)

    assert torch.all(result[:, :, 92:134] == 0)

    print("[PASS] Missing hand handling")

    # Test 8: Invalid sequences
    invalid_inputs = {
        "Empty sequence": np.empty((0, 134)),
        "Incorrect feature size": np.zeros((60, 100)),
        "Oversized sequence": np.zeros((170, 134)),
        "No detected hands": np.full((60, 134), np.nan)
    }

    for name, invalid in invalid_inputs.items():

        try:

            preprocessor.preprocess(invalid)

        except ValueError:

            print(f"[PASS] Rejected: {name}")

        else:

            raise AssertionError(
                f"Invalid input accepted: {name}"
            )

    print("\nALL PREPROCESSING TESTS PASSED")


if __name__ == "__main__":

    main()

