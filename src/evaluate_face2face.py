
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from .model import load_model
from .predict_video import predict_video
from .scoring import load_threshold, model_fingerprint
from .utils import get_device


MODEL_PATH = "models/best_model_faces.pth"
OUTPUT_DIR = Path("results/face2face_evaluation")

REAL_DIR = Path(
    "data/faceforensics/original_sequences/youtube/c23/videos"
)

FAKE_DIR = Path(
    "data/faceforensics/manipulated_sequences/Face2Face/c23/videos"
)

SOURCE_IDS = [
    "183", "253", "210", "241",
    "272", "396", "866", "878"
]

FAKE_IDS = [
    "183_253", "210_241", "241_210",
    "253_183", "272_396", "396_272",
    "866_878", "878_866"
]


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()

    threshold, calibrated = load_threshold(
        MODEL_PATH, "topk", 0.25
    )

    if not calibrated:
        raise RuntimeError(
            "Threshold calibration does not match the model."
        )

    model, checkpoint = load_model(MODEL_PATH, device)

    videos = [
        (REAL_DIR / f"{name}.mp4", "real")
        for name in SOURCE_IDS
    ] + [
        (FAKE_DIR / f"{name}.mp4", "fake")
        for name in FAKE_IDS
    ]

    rows = []

    for path, actual in videos:

        print("\n" + "=" * 60)
        print(f"Evaluating: {path.name}")
        print(f"Actual class: {actual.upper()}")

        row = {
            "video": path.name,
            "actual_class": actual,
            "prediction": "",
            "binary_prediction": "",
            "fake_score": "",
            "frames_analysed": "",
            "frames_skipped": "",
            "error": "",
        }

        try:
            result = predict_video(
                video_path=str(path),
                model_path=MODEL_PATH,
                sample_every=15,
                max_frames=60,
                crop_faces=True,
                aggregation="topk",
                top_fraction=0.25,
                model=model,
                checkpoint=checkpoint,
                device=device,
            )

            score = result["fake_probability"]

            binary_prediction = (
                "fake" if score >= threshold else "real"
            )

            row.update({
                "prediction": result["prediction"],
                "binary_prediction": binary_prediction,
                "fake_score": score,
                "frames_analysed": result["sampled_frames"],
                "frames_skipped": result["skipped_faces"],
            })

        except Exception as error:
            row["prediction"] = "error"
            row["error"] = str(error)
            print(f"Evaluation failed: {error}")

        rows.append(row)

    with (OUTPUT_DIR / "predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    valid = [
        row for row in rows
        if row["prediction"] != "error"
    ]

    failed = len(rows) - len(valid)

    if len({row["actual_class"] for row in valid}) < 2:
        raise RuntimeError(
            "Both classes are required for ROC-AUC."
        )

    y_true = [
        int(row["actual_class"] == "fake")
        for row in valid
    ]

    y_pred = [
        int(row["binary_prediction"] == "fake")
        for row in valid
    ]

    scores = [
        float(row["fake_score"])
        for row in valid
    ]

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true, y_pred, zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )
    auc = roc_auc_score(y_true, scores)

    cm = confusion_matrix(
        y_true, y_pred, labels=[1, 0]
    )

    uncertain = [
        row for row in valid
        if row["prediction"] == "uncertain"
    ]

    decisive = [
        row for row in valid
        if row["prediction"] != "uncertain"
    ]

    correct_decisive = sum(
        row["prediction"] == row["actual_class"]
        for row in decisive
    )

    decisive_accuracy = (
        correct_decisive / len(decisive)
        if decisive else 0.0
    )

    coverage = len(decisive) / len(rows)

    report = f"""
FACE2FACE VIDEO-LEVEL EVALUATION
================================

Model: {MODEL_PATH}
SHA256: {model_fingerprint(MODEL_PATH)}
Evaluation unit: Video
Manipulation method: Face2Face
Aggregation: Top-k (25%)
Sampling interval: 15 frames
Maximum usable frames: 60
Face cropping: Enabled
Calibrated threshold: {threshold:.8f}
Uncertainty margin: 0.05

Total videos: {len(rows)}
Successfully scored: {len(valid)}
Failed videos: {failed}
Genuine videos scored: {y_true.count(0)}
Manipulated videos scored: {y_true.count(1)}

BINARY CLASSIFICATION RESULTS
-----------------------------
Accuracy:  {accuracy:.4f}
Precision: {precision:.4f}
Recall:    {recall:.4f}
F1-score:  {f1:.4f}
ROC-AUC:   {auc:.4f}

Confusion matrix (FAKE, REAL):
{cm}

DEPLOYED THREE-OUTCOME CLASSIFICATION
------------------------------------
Uncertain videos: {len(uncertain)}
Uncertain genuine videos: {
    sum(r["actual_class"] == "real" for r in uncertain)
}
Uncertain manipulated videos: {
    sum(r["actual_class"] == "fake" for r in uncertain)
}
Decisive predictions: {len(decisive)}
Correct decisive predictions: {correct_decisive}
Decisive accuracy: {decisive_accuracy:.4f}
Decisive coverage (all attempted videos): {coverage:.4f}

Binary metrics use the calibrated threshold
without the uncertainty margin.

Decisive accuracy excludes uncertain and failed videos.
ROC-AUC uses continuous scores from all scored videos.

This is a small exploratory cross-manipulation
evaluation, not definitive evidence of generalisation.
"""

    print(report)

    (OUTPUT_DIR / "metrics.txt").write_text(
        report, encoding="utf-8"
    )

    fpr, tpr, _ = roc_curve(y_true, scores)

    plt.figure(figsize=(7, 6))
    plt.plot(
        fpr, tpr,
        linewidth=2,
        label=f"Face2Face (AUC = {auc:.4f})"
    )
    plt.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="grey",
        label="Random classifier"
    )
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Face2Face Video-Level ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "roc_curve.png", dpi=300
    )
    plt.close()

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["FAKE", "REAL"]
    )
    display.plot(cmap="Blues")
    plt.title("Face2Face Binary Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "confusion_matrix.png", dpi=300
    )
    plt.close()

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
