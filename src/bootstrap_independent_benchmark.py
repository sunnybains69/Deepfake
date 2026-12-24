import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score

PREDICTIONS = Path(
    "results/independent_benchmark_efficientnet/"
    "predictions.csv"
)

MANIFEST = Path(
    "results/independent_benchmark_preparation/"
    "frame_manifest.csv"
)

SELECTION = Path(
    "results/xception_overlap_audit/"
    "benchmark_selection.json"
)

OUTPUT = Path(
    "results/independent_benchmark_statistics"
)

ITERATIONS = 10000
SEED = 42
CONFIDENCE = 0.95

OUTPUT.mkdir(parents=True, exist_ok=True)

print("CLUSTERED BOOTSTRAP STATISTICAL VALIDATION")
print("=" * 65)

predictions = pd.read_csv(PREDICTIONS)

manifest = pd.read_csv(
    MANIFEST,
    dtype={"source_ids": str}
)

selection = json.loads(
    SELECTION.read_text(encoding="utf-8")
)

pairs = selection["selected_pairs"]

assert len(predictions) == 779
assert len(manifest) == 779
assert len(pairs) == 10

assert predictions["image_path"].is_unique
assert manifest["image_path"].is_unique

assert set(predictions["image_path"]) == set(
    manifest["image_path"]
)

# Preserve leading zeros in source identifiers.

source_to_group = {}

for pair in pairs:

    group = "_".join(sorted(pair))

    for source_id in pair:

        assert source_id not in source_to_group

        source_to_group[source_id] = group

# Join predictions with image provenance.

data = predictions.merge(
    manifest[
        [
            "image_path",
            "video_name",
            "label",
            "source_ids",
            "frame_index",
            "sha256"
        ]
    ],
    on="image_path",
    how="inner",
    validate="one_to_one"
)

assert len(data) == 779

assert (
    data["actual_class"] == data["label"]
).all()

assert set(data["actual_class"]) == {
    "real", "fake"
}

assert set(data["predicted_class"]).issubset(
    {"real", "fake"}
)

assert np.isfinite(
    data["fake_probability"]
).all()

assert data["fake_probability"].between(
    0, 1
).all()

# Verify the original image fingerprints.

for row in data.itertuples(index=False):

    image_hash = hashlib.sha256(
        Path(row.image_path).read_bytes()
    ).hexdigest()

    if image_hash != row.sha256:

        raise RuntimeError(
            f"Image hash mismatch: {row.image_path}"
        )

print("All 779 image fingerprints verified.")

def assign_group(source_ids):

    ids = str(source_ids).split(",")

    groups = {
        source_to_group[source_id.strip()]
        for source_id in ids
    }

    if len(groups) != 1:

        raise RuntimeError(
            f"Inconsistent source group: {source_ids}"
        )

    return groups.pop()

data["source_group"] = (
    data["source_ids"].apply(assign_group)
)

data["actual"] = (
    data["actual_class"] == "fake"
).astype(int)

data["predicted"] = (
    data["predicted_class"] == "fake"
).astype(int)

groups = sorted(
    data["source_group"].unique()
)

assert len(groups) == 10

assert data["video_name"].nunique() == 40

print("Prediction records:", len(data))
print("Source videos:", data["video_name"].nunique())
print("Source groups:", len(groups))

def divide(numerator, denominator):

    if denominator == 0:
        return np.nan

    return numerator / denominator

def calculate_metrics(y, predicted, scores):

    tp = int(
        np.sum((y == 1) & (predicted == 1))
    )

    tn = int(
        np.sum((y == 0) & (predicted == 0))
    )

    fp = int(
        np.sum((y == 0) & (predicted == 1))
    )

    fn = int(
        np.sum((y == 1) & (predicted == 0))
    )

    return {
        "accuracy": divide(
            tp + tn, len(y)
        ),
        "precision": divide(
            tp, tp + fp
        ),
        "recall": divide(
            tp, tp + fn
        ),
        "f1": divide(
            2 * tp, 2 * tp + fp + fn
        ),
        "roc_auc": (
            roc_auc_score(y, scores)
            if len(np.unique(y)) == 2
            else np.nan
        ),
        "specificity": divide(
            tn, tn + fp
        ),
        "fpr": divide(
            fp, fp + tn
        ),
        "fnr": divide(
            fn, fn + tp
        )
    }

def evaluate_frame(frame):

    return calculate_metrics(
        frame["actual"].to_numpy(),
        frame["predicted"].to_numpy(),
        frame["fake_probability"].to_numpy()
    )

# Verify the original point estimates.

point_estimates = evaluate_frame(data)

print("\nORIGINAL POINT ESTIMATES")

for metric, value in point_estimates.items():

    print(f"{metric:15s}: {value:.4f}")

# Prepare source-group index arrays.

group_indices = {
    group: np.flatnonzero(
        data["source_group"].to_numpy() == group
    )
    for group in groups
}

y = data["actual"].to_numpy()

predicted = data["predicted"].to_numpy()

scores = data["fake_probability"].to_numpy()

# Save source-group performance.

group_results = []

print("\nSOURCE-GROUP PERFORMANCE")
print("=" * 65)

for group in groups:

    subset = data[
        data["source_group"] == group
    ]

    metrics = evaluate_frame(subset)

    assert subset["video_name"].nunique() == 4
    assert subset["actual"].nunique() == 2

    record = {
        "source_group": group,
        "videos": subset["video_name"].nunique(),
        "images": len(subset),
        "real_images": int(
            (subset["actual"] == 0).sum()
        ),
        "fake_images": int(
            (subset["actual"] == 1).sum()
        ),
        **metrics
    }

    group_results.append(record)

    print(
        f"{group:10s} | "
        f"images={len(subset):2d} | "
        f"accuracy={metrics['accuracy']:.4f} | "
        f"AUC={metrics['roc_auc']:.4f}"
    )

group_df = pd.DataFrame(group_results)

group_df.to_csv(
    OUTPUT / "source_group_metrics.csv",
    index=False
)

# Clustered bootstrap.

rng = np.random.default_rng(SEED)

bootstrap_results = []

print("\nRUNNING CLUSTERED BOOTSTRAP")
print("=" * 65)

for iteration in range(ITERATIONS):

    sampled_groups = rng.choice(
        groups,
        size=len(groups),
        replace=True
    )

    indices = np.concatenate([
        group_indices[group]
        for group in sampled_groups
    ])

    metrics = calculate_metrics(
        y[indices],
        predicted[indices],
        scores[indices]
    )

    bootstrap_results.append({
        "iteration": iteration + 1,
        "sample_size": len(indices),
        **metrics
    })

    if (iteration + 1) % 1000 == 0:

        print(
            f"Completed {iteration + 1}"
            f"/{ITERATIONS}"
        )

bootstrap_df = pd.DataFrame(
    bootstrap_results
)

bootstrap_df.to_csv(
    OUTPUT / "bootstrap_iterations.csv",
    index=False
)

# Calculate percentile confidence intervals.

alpha = 1 - CONFIDENCE

intervals = []

for metric, estimate in point_estimates.items():

    values = (
        bootstrap_df[metric]
        .dropna()
        .to_numpy()
    )

    if len(values) == 0:

        raise RuntimeError(
            f"No valid bootstrap values: {metric}"
        )

    lower, upper = np.quantile(
        values,
        [
            alpha / 2,
            1 - alpha / 2
        ]
    )

    intervals.append({
        "metric": metric,
        "point_estimate": estimate,
        "bootstrap_mean": float(
            np.mean(values)
        ),
        "standard_error": float(
            np.std(values, ddof=1)
        ),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "valid_iterations": len(values),
        "invalid_iterations": (
            ITERATIONS - len(values)
        )
    })

interval_df = pd.DataFrame(intervals)

interval_df.to_csv(
    OUTPUT / "confidence_intervals.csv",
    index=False
)

print("\n95% CONFIDENCE INTERVALS")
print("=" * 65)

for row in intervals:

    print(
        f"{row['metric']:15s} | "
        f"{row['point_estimate']:.4f} | "
        f"[{row['ci_lower']:.4f}, "
        f"{row['ci_upper']:.4f}]"
    )

# Save image predictions with group identifiers.

data.to_csv(
    OUTPUT / "grouped_predictions.csv",
    index=False
)

# Confidence interval visualisation.

fig, ax = plt.subplots(
    figsize=(9, 6)
)

positions = np.arange(len(interval_df))

for position, row in enumerate(intervals):

    ax.hlines(
        position,
        row["ci_lower"],
        row["ci_upper"],
        linewidth=2
    )

    ax.scatter(
        row["point_estimate"],
        position,
        zorder=3
    )

ax.set_yticks(
    positions,
    interval_df["metric"]
)

ax.set_xlim(0, 1)

ax.invert_yaxis()

ax.set_xlabel("Metric value")

ax.set_title(
    "EfficientNet-B0: 95% Clustered Bootstrap "
    "Confidence Intervals"
)

ax.grid(
    axis="x",
    alpha=0.3
)

fig.tight_layout()

fig.savefig(
    OUTPUT / "confidence_intervals.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Source-group performance visualisation.

fig, ax = plt.subplots(
    figsize=(10, 5)
)

positions = np.arange(len(group_df))

ax.bar(
    positions - 0.18,
    group_df["accuracy"],
    width=0.36,
    label="Accuracy"
)

ax.bar(
    positions + 0.18,
    group_df["roc_auc"],
    width=0.36,
    label="ROC-AUC"
)

ax.set_xticks(
    positions,
    group_df["source_group"],
    rotation=45
)

ax.set_ylim(0, 1.05)

ax.set_ylabel("Metric value")

ax.set_xlabel("Related source-video group")

ax.set_title(
    "Performance Variation Across Source Groups"
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.3
)

fig.tight_layout()

fig.savefig(
    OUTPUT / "source_group_performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Reproducibility metadata.

metadata = {
    "model": "EfficientNet-B0",
    "evaluation_unit": "image/frame",
    "observations": len(data),
    "source_videos": 40,
    "source_groups": len(groups),
    "bootstrap_iterations": ITERATIONS,
    "confidence_level": CONFIDENCE,
    "random_seed": SEED,
    "resampling_unit": "related source-video group",
    "sampling": "with replacement",
    "interval_method": "percentile",
    "positive_class": "fake",
    "image_fingerprints_verified": True,
    "predictions_sha256": hashlib.sha256(
        PREDICTIONS.read_bytes()
    ).hexdigest(),
    "manifest_sha256": hashlib.sha256(
        MANIFEST.read_bytes()
    ).hexdigest(),
    "selection_sha256": hashlib.sha256(
        SELECTION.read_bytes()
    ).hexdigest(),
    "numpy_version": np.__version__,
    "pandas_version": pd.__version__,
    "point_estimates": point_estimates,
    "limitations": [
        "Only ten independent source-video groups assumed",
        "Intervals are exploratory",
        "Historical training independence depends on available records",
        "Results are conditional on successful face extraction",
        "Training variability is not measured"
    ]
}

(OUTPUT / "statistical_metadata.json").write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8"
)

print("\nSTATISTICAL VALIDATION COMPLETE")
print("Evidence saved to:", OUTPUT)
