"""Interactive isolated-sign recognition. Only the preview is mirrored."""

import argparse
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.scripts.recording_state import MAX_FRAMES, Recording, number


def status(take: Recording) -> str:
    if take.recording:
        return "RECORDING - E to predict"
    if take.pending:
        return "Buffer full - E to predict"
    if take.last is None:
        return "No prediction yet - S to start"
    if take.last.rejection:
        return take.last.rejection
    result = take.last.prediction
    return f"Candidate: {result['prediction']} (score {result['confidence']:.2%})"


def run(camera: int, predictor, extractor_factory, expected: str | None) -> None:
    take = Recording()
    with ExitStack() as resources:
        resources.callback(cv2.destroyAllWindows)
        cap = cv2.VideoCapture(camera)
        resources.callback(cap.release)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open camera {camera}")
        extractor = extractor_factory()
        resources.callback(extractor.close)
        print("S start, E finish and predict once, R reset, Q quit")
        print(f"Camera-reported FPS {cap.get(cv2.CAP_PROP_FPS):.2f} (0 means unknown)")
        if expected:
            print(f"Expected sign {expected}")
        while True:
            success, frame = cap.read()
            captured_at = perf_counter()
            if not success or frame is None:
                raise RuntimeError("Camera read failed. Pending take discarded.")
            size = frame.shape[1], frame.shape[0]
            result = extractor.extract(frame, draw=True)
            elapsed = perf_counter() - captured_at
            take.append(result["features"], captured_at, elapsed)

            display = cv2.flip(result["frame"], 1)
            lines = (
                status(take),
                f"Frames {len(take.features)}/{MAX_FRAMES}   Hands {result['hands_detected']}",
                f"Extraction FPS {number(1 / elapsed if elapsed else None)}",
                "S start   E finish   R reset   Q quit",
            )
            for i, line in enumerate(lines):
                cv2.putText(display, line, (15, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 0, 255) if take.recording else (0, 255, 255), 2)
            cv2.imshow("SignBridge AI - Live Recognition", display)
            key = chr(cv2.waitKey(1) & 0xFF).lower()
            if key == "s":
                take.start()
            elif key == "e":
                report = take.finish(predictor, size)
                if report is None:
                    print("No pending recording. Press S to start.")
                else:
                    report.show(expected)
            elif key == "r":
                take.reset()
                print("Recording and prediction cleared.")
            elif key == "q":
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--expected", help="Intended label, for diagnostics only")
    args = parser.parse_args()
    from ai.inference.include_predictor import IncludePredictor
    from ai.preprocessing.landmark_extractor import LandmarkExtractor

    run(args.camera, IncludePredictor(device="cpu"), LandmarkExtractor, args.expected)


if __name__ == "__main__":
    main()
