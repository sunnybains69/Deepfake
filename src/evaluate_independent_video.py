import json
import math
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from .scoring import (
    aggregate_fake_scores,
    load_threshold,
    model_fingerprint
)

from .predict_video import UNCERTAIN_MARGIN

PREDICTIONS = Path(
    "results/independent_benchmark_statistics/"
    "grouped_predictions.csv"
)

MODEL = "models/best_model_faces.pth"

THRESHOLD_PATH = "models/threshold.json"

OUTPUT = Path(
    "results/independent_benchmark_video"
)

EXPECTED_HASH = (
    "40483bc68af3ae223d903a096a2d9bbf2c"
    "33804dd7c733413dc5c365e9007a6d"
)

AGGREGATION = "topk"
TOP_FRACTION = 0.25

OUTPUT.mkdir(parents=True, exist_ok=True)

print("INDEPENDENT VIDEO-LEVEL AGGREGATION")
print("=" * 65)

# Verify model and threshold configuration.

model_hash = model_fingerprint(MODEL)

assert model_hash == EXPECTED_HASH

threshold, calibrated = load_threshold(
    MODEL,
    AGGREGATION,
    TOP_FRACTION,
    THRESHOLD_PATH
)

assert calibrated
assert math.isclose(
    threshold,
    0.6477694128240857
)

assert math.isclose(
    UNCERTAIN_MARGIN,
    0.05
)

print("Model SHA256:", model_hash)
print("Aggregation:", AGGREGATION)
print("Top fraction:", TOP_FRACTION)
print("Threshold:", threshold)
print("Uncertainty margin:", UNCERTAIN_MARGIN)

# Load previously verified frame predictions.

data = pd.read_csv(PREDICTIONS)

assert len(data) == 779
assert data["image_path"].is_unique
assert data["video_name"].nunique() == 40
assert data["source_group"].nunique() == 10

assert np.isfinite(
    data["fake_probability"]
).all()

assert data["fake_probability"].between(
    0, 1
).all()

records = []

print("\nINDIVIDUAL VIDEO RESULTS")
print("=" * 65)

for video_name, frames in data.groupby(
    "video_name",
    sort=True
):

    assert frames["actual_class"].nunique() == 1
    assert frames["source_group"].nunique() == 1

    actual = frames["actual_class"].iloc[0]

    probabilities = (
        frames["fake_probability"]
        .astype(float)
        .tolist()
    )

    score = aggregate_fake_scores(
        probabilities,
        method=AGGREGATION,
        top_fraction=TOP_FRACTION
    )

    top_k = max(
        1,
        math.ceil(
            len(probabilities) * TOP_FRACTION
        )
    )

    # Binary classification without uncertainty.

    binary_prediction = (
        "fake"
        if score >= threshold
        else "real"
    )

    # Reproduce existing application decision logic.

    if abs(score - threshold) <= UNCERTAIN_MARGIN:

        deployed_prediction = "uncertain"

    elif score > threshold:

        deployed_prediction = "fake"

    else:

        deployed_prediction = "real"

    records.append({
        "video_name": video_name,
        "source_group": frames[
            "source_group"
        ].iloc[0],
        "actual_class": actual,
        "available_frames": len(probabilities),
        "top_k_frames": top_k,
        "video_fake_score": score,
        "threshold": threshold,
        "binary_prediction": binary_prediction,
        "deployed_prediction": deployed_prediction,
        "binary_correct": binary_prediction == actual,
        "deployed_correct": deployed_prediction == actual
    })

    print(
        f"{video_name:15s} | "
        f"actual={actual:4s} | "
        f"frames={len(probabilities):2d} | "
        f"score={score:.4f} | "
        f"binary={binary_prediction:4s} | "
        f"outcome={deployed_prediction}"
    )

videos = pd.DataFrame(records)

assert len(videos) == 40

assert videos["actual_class"].value_counts().to_dict() == {
    "real": 20,
    "fake": 20
}

assert videos["available_frames"].sum() == 779
assert videos["top_k_frames"].sum() == 195

videos.to_csv(
    OUTPUT / "video_predictions.csv",
    index=False
)

# Binary classification metrics.

y = (
    videos["actual_class"] == "fake"
).astype(int)

predicted = (
    videos["binary_prediction"] == "fake"
).astype(int)

scores = videos["video_fake_score"]

matrix = confusion_matrix(
    y,
    predicted,
    labels=[1, 0]
)

tp, fn, fp, tn = [
    int(value)
    for value in matrix.ravel()
]

metrics = {
    "accuracy": float(
        accuracy_score(y, predicted)
    ),
    "precision": float(
        precision_score(
            y, predicted, zero_division=0
        )
    ),
    "recall": float(
        recall_score(
            y, predicted, zero_division=0
        )
    ),
    "f1": float(
        f1_score(
            y, predicted, zero_division=0
        )
    ),
    "roc_auc": float(
        roc_auc_score(y, scores)
    ),
    "specificity": tn / (tn + fp),
    "fpr": fp / (fp + tn),
    "fnr": fn / (fn + tp),
    "balanced_accuracy": (
        tp / (tp + fn)
        + tn / (tn + fp)
    ) / 2
}

# Three-outcome classification.

uncertain = videos[
    videos["deployed_prediction"] == "uncertain"
]

decisive = videos[
    videos["deployed_prediction"] != "uncertain"
]

correct_decisive = int(
    decisive["deployed_correct"].sum()
)

three_outcome = {
    "total_videos": len(videos),
    "uncertain_videos": len(uncertain),
    "uncertain_real": int(
        (uncertain["actual_class"] == "real").sum()
    ),
    "uncertain_fake": int(
        (uncertain["actual_class"] == "fake").sum()
    ),
    "decisive_predictions": len(decisive),
    "correct_decisive_predictions": correct_decisive,
    "incorrect_decisive_predictions": (
        len(decisive) - correct_decisive
    ),
    "decisive_accuracy": (
        correct_decisive / len(decisive)
        if len(decisive)
        else None
    ),
    "decisive_coverage": len(decisive) / len(videos),
    "correct_decisive_fraction_all_videos": (
        correct_decisive / len(videos)
    )
}

print("\nBINARY CLASSIFICATION RESULTS")
print("=" * 65)

for name, value in metrics.items():

    print(f"{name:20s}: {value:.4f}")

print("\nConfusion matrix (FAKE, REAL):")
print(matrix)

print("\nTHREE-OUTCOME CLASSIFICATION")
print("=" * 65)

for name, value in three_outcome.items():

    if isinstance(value, float):
        print(f"{name}: {value:.4f}")
    else:
        print(f"{name}: {value}")

# Save binary confusion matrix.

fig, ax = plt.subplots(figsize=(6, 5))

ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["FAKE", "REAL"]
).plot(
    ax=ax,
    cmap="Blues",
    colorbar=False
)

ax.set_title(
    "Independent Video-Level Confusion Matrix"
)

fig.tight_layout()

fig.savefig(
    OUTPUT / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Save ROC curve.

fpr_values, tpr_values, _ = roc_curve(
    y,
    scores
)

fig, ax = plt.subplots(figsize=(7, 6))

ax.plot(
    fpr_values,
    tpr_values,
    label=f"AUC = {metrics['roc_auc']:.4f}"
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier"
)

ax.scatter(
    metrics["fpr"],
    metrics["recall"],
    label="Fixed calibrated threshold",
    zorder=3
)

ax.set_xlabel("False-positive rate")
ax.set_ylabel("True-positive rate")

ax.set_title(
    "Independent Video-Level ROC Curve"
)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.05)

ax.legend(loc="lower right")
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUTPUT / "roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Visualise video score distributions.

fig, ax = plt.subplots(figsize=(10, 5))

for position, label in enumerate(
    ["real", "fake"]
):

    subset = videos[
        videos["actual_class"] == label
    ]

    offsets = np.linspace(
        -0.12, 0.12, len(subset)
    )

    ax.scatter(
        position + offsets,
        subset["video_fake_score"],
        label=label.upper(),
        alpha=0.8
    )

ax.axhline(
    threshold,
    linestyle="--",
    label="Calibrated threshold"
)

ax.axhspan(
    threshold - UNCERTAIN_MARGIN,
    threshold + UNCERTAIN_MARGIN,
    alpha=0.15,
    label="Uncertainty interval"
)

ax.set_xticks([0, 1], ["REAL", "FAKE"])
ax.set_ylabel("Aggregated fake score")
ax.set_ylim(0, 1.05)

ax.set_title(
    "Independent Video-Level Score Distribution"
)

ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUTPUT / "video_score_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Save source-group performance.

group_records = []

for group, subset in videos.groupby(
    "source_group"
):

    assert len(subset) == 4

    group_records.append({
        "source_group": group,
        "videos": len(subset),
        "binary_accuracy": float(
            subset["binary_correct"].mean()
        ),
        "uncertain_videos": int(
            (
                subset["deployed_prediction"]
                == "uncertain"
            ).sum()
        ),
        "false_negatives": int(
            (
                (subset["actual_class"] == "fake")
                & (subset["binary_prediction"] == "real")
            ).sum()
        ),
        "false_positives": int(
            (
                (subset["actual_class"] == "real")
                & (subset["binary_prediction"] == "fake")
            ).sum()
        )
    })

pd.DataFrame(group_records).to_csv(
    OUTPUT / "source_group_video_metrics.csv",
    index=False
)

# Save reproducibility metadata and results.

report = {
    "model": "EfficientNet-B0",
    "model_path": MODEL,
    "model_sha256": model_hash,
    "evaluation_unit": "video",
    "evaluation_type": (
        "Retrospective aggregation of independent "
        "benchmark frame predictions"
    ),
    "total_videos": 40,
    "genuine_videos": 20,
    "manipulated_videos": 20,
    "source_groups": 10,
    "available_frames": 779,
    "top_k_frames_total": 195,
    "aggregation": AGGREGATION,
    "top_fraction": TOP_FRACTION,
    "top_k_rounding": "ceiling",
    "threshold": threshold,
    "threshold_calibrated": calibrated,
    "uncertainty_margin": UNCERTAIN_MARGIN,
    "threshold_recalibrated": False,
    "model_retrained": False,
    "positive_class": "fake",
    "binary_metrics": metrics,
    "confusion_matrix_fake_real": matrix.tolist(),
    "three_outcome_metrics": three_outcome,
    "predictions_sha256": hashlib.sha256(
        PREDICTIONS.read_bytes()
    ).hexdigest(),
    "threshold_file_sha256": hashlib.sha256(
        Path(THRESHOLD_PATH).read_bytes()
    ).hexdigest(),
    "limitations": [
        "Retrospective aggregation, not end-to-end inference",
        "Uniform frame sampling differs from deployment",
        "Calibration used a different frame sampling protocol",
        "Aggregated scores are not calibrated probabilities",
        "Only ten related source-video groups",
        "Results conditional on successful face extraction"
    ]
}

(OUTPUT / "video_evaluation_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nVIDEO-LEVEL EVALUATION COMPLETE")
print("Evidence saved to:", OUTPUT)
