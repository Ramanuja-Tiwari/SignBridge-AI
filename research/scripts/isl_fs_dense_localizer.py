"""Independent offline ISL-FS-Dense localization for approved research media."""

from collections import OrderedDict
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np
import torch
from torchvision.models import resnet18

from research.scripts import isl_fs_dense_recognizer as fs
from research.scripts.select_isl_fs_dense_heldout import safe_path

WEIGHTS = Path("C:/SignBridgeData/checkpoints/isl_fs_dense/frame_classifier_signer.pt")
RECOGNIZER = WEIGHTS.with_name("recognition_signer.pt")
SIZE = 44_841_388
DIGEST = "6dab0e88f8f4473d4d9d7ce2274a9f3c4e6f5014c3f113e2221851c3916687c2"
BATCH = 64
THRESHOLD = 0.95
MAX_GAP = 0.3
MIN_SPAN = 0.5
VOCABULARY = " abcdefghijklmnopqrstuvwxyz"


def restore(state: OrderedDict) -> torch.nn.Module:
    """Accept only the observed bare Stage-1 state, including BatchNorm buffers."""
    if type(state) is not OrderedDict:
        raise ValueError("Unexpected frame checkpoint wrapper")
    model = resnet18(weights=None, num_classes=len(VOCABULARY))
    expected = model.state_dict()
    if state.keys() != expected.keys():
        raise ValueError("Unexpected frame checkpoint keys")
    for name, target in expected.items():
        tensor = state[name]
        if (type(tensor) is not torch.Tensor or tensor.shape != target.shape
                or tensor.dtype != target.dtype or tensor.layout != torch.strided
                or tensor.device.type != "cpu" or not torch.isfinite(tensor).all()):
            raise ValueError(f"Bad frame classifier tensor {name}")
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def load_localizer() -> torch.nn.Module:
    """Called inside the memory-limited offline worker only."""
    path = safe_path(WEIGHTS)
    if not path.is_file() or path.stat().st_size != SIZE:
        raise ValueError("Incorrect localizer file size")
    with path.open("rb") as source:
        payload = source.read(SIZE + 1)
    if len(payload) != SIZE or sha256(payload).hexdigest() != DIGEST:
        raise ValueError("Incorrect localizer SHA-256")
    if torch.serialization.get_unsafe_globals_in_checkpoint(BytesIO(payload)):
        raise ValueError("Unsafe checkpoint globals")
    return restore(torch.load(BytesIO(payload), weights_only=True, map_location="cpu"))


def check_budget(count: int, width: int, height: int) -> None:
    """Bound the prepared video, one raw image and preprocessing scratch space."""
    if (not 1 <= count <= fs.MAX_SOURCE_FRAMES
            or not 1 <= min(width, height) <= max(width, height) <= fs.MAX_SIDE):
        raise ValueError("Invalid video dimensions or length")
    if count * 3 * 224**2 * 4 + 3 * width * height + 3 * 224**2 * 6 > fs.MAX_INPUT_BYTES:
        raise ValueError("Prepared video exceeds pixel memory budget")


def decode(path: Path) -> tuple[torch.Tensor, list[float], float]:
    """Sequential BGR decode. Return pixels, monotone relative presentation times and FPS."""
    cap = cv2.VideoCapture(str(safe_path(path)), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open verified MP4")
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not 0 < fps <= 240:
            raise ValueError("Invalid frame rate")
        check_budget(n, width, height)
        pixels = torch.empty(n, 3, 224, 224, dtype=torch.float32)
        times = []
        for index in range(n):
            ok, frame = cap.read()
            if (not ok or not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                    or frame.shape != (height, width, 3)):
                raise ValueError("Truncated or malformed frame")
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(pts) or pts < 0 or (times and pts <= times[-1]):
                raise ValueError("Invalid presentation timestamp")
            times.append(pts)
            pixels[index].copy_(fs.preprocess_bgr([frame], paper_mode=False)[0])
            del frame
        if cap.read()[0]:
            raise ValueError("Undeclared extra frames")
        return pixels, [t - times[0] for t in times], fps
    finally:
        cap.release()


@torch.inference_mode()
def classify(model: torch.nn.Module, pixels: torch.Tensor) -> tuple[list[float], list[int]]:
    if (any(layer.training for layer in model.modules()) or pixels.ndim != 4
            or pixels.shape[1:] != (3, 224, 224) or pixels.dtype != torch.float32
            or pixels.device.type != "cpu"):
        raise ValueError("Expected evaluated classifier and CPU RGB tensor")
    check_budget(len(pixels), 224, 224)
    scores, labels = [], []
    for batch in pixels.split(BATCH):
        if not torch.isfinite(batch).all():
            raise ValueError("Nonfinite pixels")
        logits = model(batch)
        if (logits.shape != (len(batch), len(VOCABULARY)) or not logits.is_floating_point()
                or not torch.isfinite(logits).all()):
            raise ValueError("Invalid frame logits")
        probabilities = torch.softmax(logits, dim=1)
        scores.extend(probabilities.max(dim=1).values.tolist())
        labels.extend(probabilities.argmax(dim=1).tolist())
    return scores, labels


def intervals(scores: list[float], times: list[float]) -> list[dict]:
    """Inclusive endpoints. As in the published protocol, span = last PTS - first PTS."""
    if len(scores) != len(times) or len(times) > fs.MAX_SOURCE_FRAMES:
        raise ValueError("Inconsistent or excessive sequence")
    runs = []
    for i, (score, t) in enumerate(zip(scores, times)):
        if (not math.isfinite(t) or t < 0 or (i and t <= times[i-1])
                or not 0 <= score <= 1):
            raise ValueError("Invalid timestamp or class score")
        if score < THRESHOLD:
            continue
        if runs and (runs[-1][1] == i-1 or t - times[runs[-1][1]] <= MAX_GAP + 1e-9):
            runs[-1][1] = i
        else:
            runs.append([i, i])
    result = []
    for first, last in runs:
        span = times[last] - times[first]
        if span + 1e-9 < MIN_SPAN:
            continue
        values = scores[first:last+1]
        result.append(dict(start_frame=first, end_frame=last, start_s=times[first],
                           end_s=times[last], duration_s=span, frame_count=len(values),
                           score_mean=fmean(values), score_min=min(values), score_max=max(values),
                           passing_frames=sum(s >= THRESHOLD for s in values)))
    return result
