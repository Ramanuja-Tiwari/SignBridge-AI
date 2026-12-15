"""Single-use live captures and shared, pre-interpolation INCLUDE diagnostics."""

from contextlib import ExitStack
from dataclasses import dataclass
from time import perf_counter

import numpy as np


MIN_FRAMES = 20
MAX_FRAMES = 169


def capture_timing(timestamps: list[float]) -> tuple[float, float | None]:
    """Read-completion span and rate. N frames span N - 1 intervals."""
    span = timestamps[-1] - timestamps[0] if timestamps else 0.0
    return span, (len(timestamps) - 1) / span if span > 0 else None


def coverage(sequence: np.ndarray) -> dict[str, float]:
    """Percentage of frames with at least one complete finite xy pair per group."""
    if sequence.ndim != 2 or sequence.shape[1] != 134:
        raise ValueError("Expected a sequence of 134-coordinate frames")
    if not len(sequence):
        return {}
    finite = np.isfinite(sequence)
    points = finite.reshape(len(sequence), 67, 2).all(axis=2)
    pose = points[:, :25].any(axis=1)
    left = points[:, 25:46].any(axis=1)
    right = points[:, 46:].any(axis=1)
    return {
        "pose": 100 * pose.mean(),
        "left": 100 * left.mean(),
        "right": 100 * right.mean(),
        "any hand": 100 * (left | right).mean(),
        "both hands": 100 * (left & right).mean(),
        "missing coordinates": 100 * (~finite).mean(),
    }


def number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


@dataclass
class Report:
    frames: int
    size: tuple[int, int]
    metrics: dict[str, float]
    extraction_s: float
    capture_times: list[float] | None = None
    prediction: dict | None = None
    forward_ms: float | None = None
    rejection: str | None = None

    def show(self, expected: str | None = None) -> None:
        print(f"{self.frames} frames, {self.size[0]}x{self.size[1]}")
        if self.capture_times is not None:
            span, fps = capture_timing(self.capture_times)
            print(f"Capture span {span:.3f} s, effective capture FPS {number(fps)}")
        rate = self.frames / self.extraction_s if self.extraction_s else None
        print(f"Landmark processing {self.extraction_s:.3f} s, extraction FPS {number(rate)}")
        print("Coverage " + (", ".join(f"{k} {v:.2f}%" for k, v in self.metrics.items()) or "n/a"))
        print(f"CPU model forward {number(self.forward_ms)} ms")
        if self.rejection:
            print(f"Rejected - {self.rejection}. Predictor latency and top five unavailable.")
            return
        result = self.prediction
        print(f"Predictor incl. preprocessing and ranking {result['latency_ms']:.2f} ms")
        top = result["top_predictions"]
        print("Top 5 (uncalibrated softmax scores)")
        for rank, item in enumerate(top, 1):
            print(f"  {rank}. {item['label']} {100 * item['confidence']:.2f}%")
        if expected:
            labels = [item["label"].casefold() for item in top]
            print(f"Expected {expected}, top-1 {expected.casefold() == labels[0]}, "
                  f"top-5 {expected.casefold() in labels}")


def analyze(sequence: np.ndarray, predictor, size: tuple[int, int],
            extraction_s: float, capture_times: list[float] | None = None) -> Report:
    report = Report(len(sequence), size, coverage(sequence), extraction_s, capture_times)
    if len(sequence) < MIN_FRAMES:
        report.rejection = f"Too few frames (minimum {MIN_FRAMES})"
    elif len(sequence) > MAX_FRAMES:
        report.rejection = f"Too many frames (maximum {MAX_FRAMES})"
    elif not report.metrics["any hand"]:
        report.rejection = "No valid hand landmarks"
    else:
        # Time the existing CPU forward pass without invoking the model twice.
        started = 0.0

        def before(model, inputs):
            nonlocal started
            started = perf_counter()

        def after(model, inputs, output):
            report.forward_ms = (perf_counter() - started) * 1000

        try:
            with ExitStack() as hooks:
                hooks.callback(predictor.model.register_forward_pre_hook(before).remove)
                hooks.callback(predictor.model.register_forward_hook(after).remove)
                report.prediction = predictor.predict(sequence.copy(), top_k=5)
        except Exception as error:
            report.rejection = f"Prediction failed ({type(error).__name__}): {error}"
    return report


class Recording:
    """A full buffer stays pending until E. Idle E never reuses a previous take."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.pending = False
        self.features: list[np.ndarray] = []
        self.times: list[float] = []
        self.extraction_s = 0.0
        self.last: Report | None = None

    def start(self) -> None:
        self.reset()
        self.pending = True

    @property
    def recording(self) -> bool:
        return self.pending and len(self.features) < MAX_FRAMES

    def append(self, features: np.ndarray, captured_at: float, extraction_s: float) -> None:
        if self.recording:
            self.features.append(features.copy())
            self.times.append(captured_at)
            self.extraction_s += extraction_s

    def finish(self, predictor, size: tuple[int, int]) -> Report | None:
        if not self.pending:
            return None
        features, times, elapsed = self.features, self.times, self.extraction_s
        self.reset()  # Consume even if conversion, validation or inference fails.
        sequence = np.asarray(features, dtype=np.float32) if features else np.empty((0, 134))
        self.last = analyze(sequence, predictor, size, elapsed, times)
        return self.last
