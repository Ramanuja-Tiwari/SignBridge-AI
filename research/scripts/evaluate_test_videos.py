
import sys
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

from ai.inference.include_predictor import IncludePredictor

from test_video_prediction import extract_video_landmarks


VIDEO_DIR = ROOT / "research" / "test_videos"

RESULT_DIR = ROOT / "research" / "results"


def main():

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    videos = sorted(
        path for path in VIDEO_DIR.iterdir()
        if path.suffix.lower() in [".mov", ".mp4"]
        and path.stem.split("_")[0].lower()
        in {"doctor", "police", "hospital", "medicine"}
    )

    if not videos:

        raise RuntimeError("No test videos found.")

    print("Total test videos:", len(videos))

    # Load the pretrained model only once
    predictor = IncludePredictor(device="cpu")

    results = []

    for index, video in enumerate(videos, start=1):

        expected = video.stem.split("_")[0].lower()

        print("\n" + "=" * 60)

        print(f"Testing {index}/{len(videos)}")

        print("Video:", video.name)

        print("Expected:", expected)

        start_time = time.perf_counter()

        try:

            landmarks = extract_video_landmarks(
                video,
                preview=False
            )

            result = predictor.predict(
                landmarks,
                top_k=5
            )

            predicted = result["prediction"].lower()

            top_labels = [
                item["label"].lower()
                for item in result["top_predictions"]
            ]

            top1_correct = predicted == expected

            top5_correct = expected in top_labels

            total_time = (
                time.perf_counter() - start_time
            ) * 1000

            results.append({
                "video": video.name,
                "expected": expected,
                "predicted": predicted,
                "confidence_percent": round(
                    result["confidence"] * 100, 2
                ),
                "top1_correct": top1_correct,
                "top5_correct": top5_correct,
                "top5_predictions": ", ".join(top_labels),
                "frames": len(landmarks),
                "inference_ms": result["latency_ms"],
                "total_time_ms": round(total_time, 2),
                "status": "success",
                "error": ""
            })

            print("Predicted:", predicted)

            print(
                "Confidence:",
                f"{result['confidence'] * 100:.2f}%"
            )

            print("Top-1 correct:", top1_correct)

            print("Top-5 correct:", top5_correct)

        except Exception as error:

            print("[ERROR]", error)

            results.append({
                "video": video.name,
                "expected": expected,
                "status": "failed",
                "error": str(error)
            })

    dataframe = pd.DataFrame(results)

    output_path = RESULT_DIR / "include_evaluation.csv"

    dataframe.to_csv(
        output_path,
        index=False
    )

    successful = dataframe[
        dataframe["status"] == "success"
    ]

    failed = dataframe[
        dataframe["status"] == "failed"
    ]

    print("\n" + "=" * 60)

    print("FINAL EVALUATION REPORT")

    print("=" * 60)

    print("Total videos:", len(dataframe))

    print("Successfully evaluated:", len(successful))

    print("Failed evaluations:", len(failed))

    if not successful.empty:

        top1_accuracy = (
            successful["top1_correct"].mean() * 100
        )

        top5_accuracy = (
            successful["top5_correct"].mean() * 100
        )

        average_latency = (
            successful["inference_ms"].mean()
        )

        print(
            f"Top-1 accuracy: {top1_accuracy:.2f}%"
        )

        print(
            f"Top-5 accuracy: {top5_accuracy:.2f}%"
        )

        print(
            f"Average inference latency: "
            f"{average_latency:.2f} ms"
        )

        print("\n--- CLASS-WISE RESULTS ---")

        for label, group in successful.groupby("expected"):

            print(
                f"{label}: "
                f"Top-1 = {group['top1_correct'].sum()}/{len(group)}, "
                f"Top-5 = {group['top5_correct'].sum()}/{len(group)}"
            )

        print(
            "\nEnd-to-end correct:",
            f"{successful['top1_correct'].sum()}/{len(dataframe)}"
        )

    print("\nResults saved to:", output_path)


if __name__ == "__main__":

    main()
