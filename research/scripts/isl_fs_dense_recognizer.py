"""Offline CPU transcription of one already-segmented ISL fingerspelling clip.

Independent implementation for the signer-independent RGB weights published by
R. Kirandevraj, V. K. Kurmi, V. P. Namboodiri and C. V. Jawahar (ICPR 2026).
https://kirandevraj.github.io/ISL-Fingerspelling/
https://huggingface.co/kirandevraj/ISL-Fingerspelling (weights CC BY-NC 4.0).
No signer cropping, localization, sentence translation or network retrieval.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from operator import index
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import Tensor, nn
from torchvision.models import resnet18


CHECKPOINT_BYTES = 57_519_547
CHECKPOINT_SHA256 = "f54ff6b837ad898818f855ffadb282fbf9e9b58e9b5c0c379a32d3873ad6c9e4"
ALPHABET = " abcdefghijklmnopqrstuvwxyz"  # Index zero in the logits is blank.
CLASSES = len(ALPHABET) + 1
PAPER_FRAMES = 200
CNN_BATCH = 32

# Local safety limits for decoded clips, independent of the training protocol.
MAX_FRAMES = 400
MAX_SOURCE_FRAMES = 2_000
MAX_INPUT_BYTES = 512 * 1024**2
MAX_SIDE = 4096
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class DenseRecognizer(nn.Module):
    """Names and dimensions follow the verified signer checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.cnn = resnet18(weights=None)
        self.cnn.fc = nn.Identity()
        self.rnn = nn.LSTM(
            input_size=512, hidden_size=256, num_layers=2,
            bidirectional=True, batch_first=True, dropout=0.3,
        )
        self.ctc_fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, CLASSES))
        # Part of joint training. This is distinct from the localization model.
        self.frame_classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, CLASSES))

    def embed(self, frames: Tensor, batch_size: int = CNN_BATCH) -> Tensor:
        if type(batch_size) is not int or not 1 <= batch_size <= CNN_BATCH:
            raise ValueError("CNN batch size must be between 1 and 32")
        if (frames.ndim != 4 or frames.shape[1:] != (3, 224, 224)
                or not 1 <= len(frames) <= MAX_FRAMES or frames.dtype != torch.float32
                or frames.device.type != "cpu"):
            raise ValueError("Expected bounded CPU float32 frames of shape (T,3,224,224)")
        return torch.cat([self.cnn(chunk) for chunk in frames.split(batch_size)], dim=0)

    def sequence_logits(self, embeddings: Tensor) -> Tensor:
        # Run recurrence once so both directions see the full clip.
        sequence, _ = self.rnn(embeddings.unsqueeze(0))
        return self.ctc_fc(sequence[0])

    def forward(self, frames: Tensor, batch_size: int = CNN_BATCH) -> Tensor:
        return self.sequence_logits(self.embed(frames, batch_size))


def _restore(state: dict[str, Tensor]) -> DenseRecognizer:
    model = DenseRecognizer()
    expected = model.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Checkpoint tensor names do not match the signer model")
    for name, target in expected.items():
        value = state[name]
        if (type(value) is not Tensor or value.shape != target.shape
                or value.dtype != target.dtype or value.device.type != "cpu"
                or value.layout != torch.strided or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid checkpoint tensor: {name}")
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def load_recognizer(checkpoint: Path) -> DenseRecognizer:
    """Only deserialize the exact approved artifact, using the same verified bytes."""
    path = Path(checkpoint)
    if path.drive.startswith("\\\\") or not path.is_file() or path.stat().st_size != CHECKPOINT_BYTES:
        raise ValueError("Expected a local signer checkpoint of the approved size")
    with path.open("rb") as source:
        payload = source.read(CHECKPOINT_BYTES + 1)
    if sha256(payload).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA-256 mismatch")
    if torch.serialization.get_unsafe_globals_in_checkpoint(BytesIO(payload)):
        raise ValueError("Unsupported checkpoint globals")
    root = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    if type(root) is not dict or root.keys() != {"epoch", "best_cer", "model_state_dict"}:
        raise ValueError("Unexpected checkpoint wrapper")
    return _restore(root["model_state_dict"])


def frame_indices(count: int, *, paper_mode: bool) -> np.ndarray:
    if type(count) is not int or not 1 <= count <= MAX_SOURCE_FRAMES:
        raise ValueError("Invalid source frame count")
    if paper_mode and count > PAPER_FRAMES:
        return np.linspace(0, count - 1, PAPER_FRAMES).astype(np.intp)
    if count > MAX_FRAMES:
        raise ValueError("Clip exceeds full-frame limit. Select paper mode explicitly.")
    return np.arange(count)


def preprocess_bgr(frames: Sequence[np.ndarray] | np.ndarray, *, paper_mode: bool) -> Tensor:
    """Validate all source frames, including those omitted by paper sampling."""
    if not isinstance(frames, (np.ndarray, Sequence)) or (
        isinstance(frames, np.ndarray) and frames.ndim != 4
    ):
        raise ValueError("Expected a sequence of decoded BGR frames")
    selected = frame_indices(len(frames), paper_mode=paper_mode)
    total = 0
    for frame in frames:
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.ndim != 3 or frame.shape[2] != 3
                or not 1 <= min(frame.shape[:2]) or max(frame.shape[:2]) > MAX_SIDE):
            raise ValueError("Expected nonempty uint8 BGR frames up to 4096 pixels per side")
        total += frame.nbytes
        if total > MAX_INPUT_BYTES:
            raise ValueError("Decoded clip exceeds byte limit")

    result = torch.empty((len(selected), 3, 224, 224), dtype=torch.float32)
    for dest, src in enumerate(selected):
        # Preserve the publisher's uint8 resize before the channel permutation.
        bgr = cv2.resize(frames[int(src)], (224, 224), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result[dest].copy_(torch.from_numpy(rgb).permute(2, 0, 1))
    mean = result.new_tensor(MEAN).view(3, 1, 1)
    std = result.new_tensor(STD).view(3, 1, 1)
    return result.div_(255.0).sub_(mean).div_(std)


def decode_ids(ids: Iterable[int]) -> str:
    chars = []
    previous = None
    for raw in ids:
        if isinstance(raw, (bool, np.bool_)):
            raise ValueError("Invalid CTC class")
        try:
            label = index(raw)
        except TypeError as exc:
            raise ValueError("Expected integer CTC classes") from exc
        if not 0 <= label < CLASSES:
            raise ValueError("CTC class outside 0..27")
        if label and label != previous:
            chars.append(ALPHABET[label - 1])
        previous = label
    return "".join(chars).strip()


def decode_logits(logits: Tensor) -> str:
    if (logits.ndim != 2 or logits.shape[1] != CLASSES or not 1 <= len(logits) <= MAX_FRAMES
            or not logits.is_floating_point() or not torch.isfinite(logits).all()):
        raise ValueError("Expected finite (T,28) CTC logits")
    return decode_ids(logits.argmax(dim=1).tolist())


@dataclass(frozen=True)
class Recognition:
    transcript: str
    logits: Tensor
    timings_ms: dict[str, float]


@torch.inference_mode()
def recognize(
    model: DenseRecognizer, frames: Sequence[np.ndarray] | np.ndarray, *,
    paper_mode: bool, batch_size: int = CNN_BATCH,
) -> Recognition:
    """Return raw CTC results for one clip. Times exclude checkpoint loading."""
    if any(module.training for module in model.modules()):
        raise ValueError("Recognition requires evaluation mode")
    start = perf_counter()
    pixels = preprocess_bgr(frames, paper_mode=paper_mode)
    prepared = perf_counter()
    features = model.embed(pixels, batch_size)
    encoded = perf_counter()
    logits = model.sequence_logits(features)
    recurrent = perf_counter()
    transcript = decode_logits(logits)
    end = perf_counter()
    return Recognition(transcript, logits, {
        "preprocess": (prepared - start) * 1000,
        "cnn": (encoded - prepared) * 1000,
        "recurrent": (recurrent - encoded) * 1000,
        "ctc": (end - recurrent) * 1000,
        "total": (end - start) * 1000,
    })
