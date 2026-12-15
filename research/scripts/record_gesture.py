"""Capture a local, unmirrored gesture without running MediaPipe or the model."""

import argparse
import json
import math
import re
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.scripts.recording_state import MAX_FRAMES, capture_timing, number


OUTPUT = ROOT / "research" / "live_recordings"
MAX_SECONDS = 10
MAX_BYTES = 512 * 1024 * 1024


def destination(label: str, filename: str | None) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", label):
        raise ValueError("Use a short label with letters, digits, '_' or '-'")
    name = filename or f"{label}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}.avi"
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}\.avi", name, re.IGNORECASE):
        raise ValueError("Provide a plain .avi filename without directories")
    if OUTPUT.resolve() != OUTPUT or Path(name).is_reserved():
        raise ValueError("A reserved filename or redirected recording directory is unsafe")
    path = OUTPUT / name
    for target in (path, path.with_suffix(".json")):
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {target}")
    return path


def verify_video(path: Path, frames: list[np.ndarray]) -> float:
    if not path.is_file() or not path.stat().st_size:
        raise OSError("Video writer produced no file or an empty file")
    reader = cv2.VideoCapture(str(path))
    try:
        if not reader.isOpened():
            raise OSError("Cannot reopen saved video")
        for index, original in enumerate(frames):
            ok, decoded = reader.read()
            if not ok or not np.array_equal(decoded, original):
                raise OSError(f"Lossless verification failed at frame {index}")
        if reader.read()[0]:
            raise OSError("Unexpected extra frames in saved video")
        fps = reader.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise OSError("Saved video has invalid timing")
        return fps
    finally:
        reader.release()


def save_take(path: Path, label: str, camera: int, nominal: float | None,
              frames: list[np.ndarray], timestamps: list[float]) -> None:
    if not frames or len(timestamps) != len(frames):
        raise ValueError("No complete capture to save")
    span, effective = capture_timing(timestamps)
    fps = effective or nominal or 30.0
    height, width = frames[0].shape[:2]
    metadata = path.with_suffix(".json")
    path.parent.mkdir(exist_ok=True)
    # Reserve both names exclusively before giving OpenCV a writable path.
    created = []
    try:
        for target in (metadata, path):
            with target.open("xb"):
                created.append(target)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"),
                                 fps, (width, height))
        try:
            if not writer.isOpened():
                raise OSError("Unable to open lossless FFV1 AVI writer")
            for frame in frames:
                writer.write(frame)
        finally:
            writer.release()
        encoded = verify_video(path, frames)
        info = {
            "video": path.name, "label": label, "camera": camera,
            "width": width, "height": height, "frames": len(frames),
            "codec": "FFV1", "mirrored": False, "overlays": False,
            "camera_reported_fps": nominal, "effective_capture_fps": effective,
            "capture_span_s": span, "encoded_fps": encoded,
            "encoded_duration_s": len(frames) / encoded,
            "frame_times_s": [t - timestamps[0] for t in timestamps],
            "timing": "Monotonic read completion relative to first frame. AVI is constant FPS.",
        }
        metadata.write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
    except BaseException:
        # Only incomplete outputs exclusively created by this call are removed.
        for target in reversed(created):
            target.unlink(missing_ok=True)
        raise
    print(f"Verified {path} and {metadata.name}")
    print(f"{len(frames)} frames, capture span {span:.3f} s, effective FPS {number(effective)}, "
          f"constant AVI FPS {encoded:.3f}, playback {len(frames)/encoded:.3f} s")


def record(camera: int, label: str, filename: str | None) -> None:
    path = destination(label, filename)
    print(f"Local destination: {path}")
    print("Check folder sync settings before recording personal video. Q exits without saving.")
    frames, times = [], []
    started = None
    full = False
    with ExitStack() as resources:
        resources.callback(cv2.destroyAllWindows)
        cap = cv2.VideoCapture(camera)
        resources.callback(cap.release)
        if not cap.isOpened():
            raise OSError(f"Cannot open camera {camera}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        nominal = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(nominal) or nominal <= 0:
            nominal = None
        size = None
        print(f"Expected {label}. S start, E save and exit, R discard, Q quit without saving")
        print(f"Limit {MAX_SECONDS} s, {MAX_FRAMES} frames or {MAX_BYTES // 2**20} MiB")
        while True:
            ok, frame = cap.read()
            now = perf_counter()
            if not ok or frame is None:
                raise OSError("Camera read failed. No recording saved.")
            if size is None:
                size = frame.shape
                print(f"Requested 1280x720, received {size[1]}x{size[0]}, "
                      f"camera-reported FPS {number(nominal)}")
                limit = min(MAX_FRAMES, MAX_BYTES // frame.nbytes)
                if not limit:
                    raise ValueError("Camera frame exceeds memory limit")
            if frame.shape != size:
                raise ValueError("Camera dimensions changed. Retry with a stable resolution.")
            if started is not None and not full:
                if now - started < MAX_SECONDS:
                    frames.append(frame.copy())
                    times.append(now)
                if len(frames) >= limit or now - started >= MAX_SECONDS:
                    full = True
                    print("Capture limit reached. E saves these frames, R discards them.")

            display = cv2.flip(frame, 1)
            state = "READY" if started is None else "RECORDING"
            if full:
                state = "FULL"
            cv2.putText(display, f"{state} {len(frames)}/{limit}  S start  E save  R reset  Q quit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("SignBridge - mirrored preview only", display)
            key = chr(cv2.waitKey(1) & 0xFF).lower()
            if key in ("s", "r"):
                frames.clear()
                times.clear()
                full = False
                started = perf_counter() if key == "s" else None
            elif key == "e":
                if not frames:
                    print("Nothing to save. Press S to start.")
                    continue
                break
            elif key == "q":
                return
    save_take(path, label, camera, nominal, frames, times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--label", required=True, help="Expected gesture before recording")
    parser.add_argument("--output", help="Unique .avi filename, defaults to label and UTC time")
    args = parser.parse_args()
    try:
        record(args.camera, args.label, args.output)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Recording failed: {error}\n")


if __name__ == "__main__":
    main()
