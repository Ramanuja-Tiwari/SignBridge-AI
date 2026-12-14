
import numpy as np
import pandas as pd
import torch


class IncludePreprocessor:

    MAX_FRAMES = 169
    FEATURE_SIZE = 134

    FRAME_WIDTH = 1920
    FRAME_HEIGHT = 1080

    def __init__(self, device="cpu"):

        self.device = torch.device(device)

    def interpolate_landmarks(self, sequence):

        # Interpolate each coordinate across time
        dataframe = pd.DataFrame(sequence)

        interpolated = dataframe.interpolate(
            method="linear",
            axis=0,
            limit_direction="both"
        )

        # Coordinates missing throughout the sequence
        # cannot be interpolated
        interpolated = interpolated.fillna(0.0)

        return interpolated.to_numpy(
            dtype=np.float32
        )

    def scale_coordinates(self, sequence):

        sequence = sequence.copy()

        # Even indices represent X coordinates
        sequence[:, 0::2] *= self.FRAME_WIDTH

        # Odd indices represent Y coordinates
        sequence[:, 1::2] *= self.FRAME_HEIGHT

        return sequence

    def pad_sequence(self, sequence):

        number_of_frames = sequence.shape[0]

        if number_of_frames > self.MAX_FRAMES:

            raise ValueError(
                f"Sequence contains {number_of_frames} frames. "
                f"Maximum supported length is {self.MAX_FRAMES}."
            )

        padding = self.MAX_FRAMES - number_of_frames

        sequence = np.pad(
            sequence,
            ((0, padding), (0, 0)),
            mode="constant",
            constant_values=0
        )

        return sequence.astype(np.float32)

    def preprocess(self, landmarks):

        sequence = np.asarray(
            landmarks,
            dtype=np.float32
        )

        # Validate input dimensions
        if sequence.ndim != 2:

            raise ValueError(
                "Expected a two-dimensional landmark sequence."
            )

        if sequence.shape[1] != self.FEATURE_SIZE:

            raise ValueError(
                f"Expected 134 features, "
                f"received {sequence.shape[1]}."
            )

        if sequence.shape[0] == 0:

            raise ValueError(
                "Landmark sequence is empty."
            )

        if sequence.shape[0] > self.MAX_FRAMES:

            raise ValueError(
                "Sequence exceeds 169 frames."
            )

        if np.isinf(sequence).any():

            raise ValueError(
                "Sequence contains infinite coordinates."
            )

        # Reject sequences without detected hand landmarks
        if not np.isfinite(sequence[:, 50:]).any():

            raise ValueError(
                "No hand landmarks detected in the sequence."
            )

        # Step 1: Reconstruct missing coordinates
        sequence = self.interpolate_landmarks(sequence)

        # Step 2: Apply INCLUDE coordinate scaling
        sequence = self.scale_coordinates(sequence)

        # Step 3: Pad to 169 frames
        sequence = self.pad_sequence(sequence)

        # Step 4: Convert NumPy array to PyTorch tensor
        tensor = torch.from_numpy(sequence)

        # Step 5: Add batch dimension
        tensor = tensor.unsqueeze(0)

        # Step 6: Move tensor to inference device
        tensor = tensor.to(self.device)

        # Final validation
        assert tensor.shape == (1, 169, 134)

        if not torch.isfinite(tensor).all():

            raise ValueError(
                "Preprocessed tensor contains invalid values."
            )

        return tensor
