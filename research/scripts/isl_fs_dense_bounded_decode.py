"""Research-only streaming preprocessing for verified Phase 2.7 MP4s."""

from pathlib import Path

import cv2
import numpy as np
import torch

from research.scripts import isl_fs_dense_recognizer as fs


def sequential_pixels(path: Path, *, paper_mode: bool) -> tuple[torch.Tensor, dict]:
    """Called inside the supervised worker after file and inventory verification.

    Retain one source image and a bounded output tensor. Validate even frames
    skipped by the paper policy. Do not split the recurrent sequence.
    """
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open verified MP4")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not (0 < fps <= 240 and 0 < min(width, height) <= max(width, height) <= fs.MAX_SIDE):
            raise ValueError("Invalid geometry or frame rate")
        selected = fs.frame_indices(count, paper_mode=paper_mode).tolist()
        raw_bytes = width * height * 3
        # Allow for the output, one normalized frame and RGB/BGR resize scratch.
        buffer_bytes = raw_bytes + (len(selected) + 1) * 3 * 224 * 224 * 4 + 2 * 3 * 224 * 224
        if buffer_bytes > fs.MAX_INPUT_BYTES:
            raise ValueError("Pixel buffers exceed memory budget")
        pixels = torch.empty((len(selected), 3, 224, 224), dtype=torch.float32)
        dest = 0
        for index in range(count):
            ok, frame = cap.read()
            if (not ok or not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                    or frame.shape != (height, width, 3) or frame.nbytes != raw_bytes):
                raise ValueError("Incomplete or inconsistent video")
            if dest < len(selected) and selected[dest] == index:
                pixels[dest].copy_(fs.preprocess_bgr([frame], paper_mode=False)[0])
                dest += 1
            del frame
        if dest != len(selected) or cap.read()[0]:
            raise ValueError("Frame count mismatch")
    finally:
        cap.release()
    return pixels, dict(frames=count, width=width, height=height, fps=fps,
                        source_frame_bytes=raw_bytes, pixel_buffer_bytes=buffer_bytes,
                        selected_indices=selected)


@torch.inference_mode()
def predict(model: fs.DenseRecognizer, pixels: torch.Tensor) -> torch.Tensor:
    if any(layer.training for layer in model.modules()):
        raise ValueError("Expected evaluation mode")
    # DenseRecognizer.forward uses its original CNN batches and one BiLSTM call.
    return model(pixels)


def check_equivalence(original: torch.Tensor, streamed: torch.Tensor,
                      baseline: fs.Recognition, logits: torch.Tensor) -> dict:
    torch.testing.assert_close(original, streamed, rtol=0, atol=0)
    torch.testing.assert_close(baseline.logits, logits, rtol=1e-6, atol=1e-6)
    if (baseline.transcript != fs.decode_logits(logits)
            or baseline.logits.argmax(dim=1).tolist() != logits.argmax(dim=1).tolist()):
        raise ValueError("Bounded prediction differs")
    return dict(pixel_max_abs=0, logit_max_abs=(baseline.logits-logits).abs().max().item(),
                identical_ids=True, identical_transcript=True)
