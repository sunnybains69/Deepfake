import csv
import json
import hashlib
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path("results")

EFF = ROOT / "independent_benchmark_efficientnet/predictions.csv"
XCE = ROOT / "independent_benchmark_xception/predictions.csv"
MAN = ROOT / "independent_benchmark_preparation/frame_manifest.csv"

OUT = ROOT / "independent_benchmark_comparison"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
ITERATIONS = 10000

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "specificity",
    "false_positive_rate",
    "false_negative_rate"
]

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

def canonical(path):
    return str(Path(path).resolve()).casefold()

def index_rows(rows):
    result = {}

    for row in rows:
        key = canonical(row["image_path"])

        if key in result:
            raise ValueError(f"Duplicate image: {key}")

        result[key] = row

    return result

eff = index_rows(read_csv(EFF))
xce = index_rows(read_csv(XCE))
manifest = index_rows(read_csv(MAN))

assert len(eff) == len(xce) == len(manifest) == 779
assert set(eff) == set(xce) == set(manifest)

print("Image correspondence: PASS")

# Reconstruct source-pair groups from manipulated videos.
source_map = {}

for row in manifest.values():

    if row["label"] == "fake":

        ids = Path(row["video_name"]).stem.split("_")

        assert len(ids) == 2

        group = "_".join(sorted(ids))

        for source_id in ids:

            if source_id in source_map:
                assert source_map[source_id] == group

            source_map[source_id] = group

assert len(source_map) == 20

paired = []

for key in sorted(manifest):

    m = manifest[key]
    e = eff[key]
    x = xce[key]

    assert m["label"] in ("fake", "real")

    assert (
        e["actual_class"]
        == x["actual_class"]
        == m["label"]
    )

    assert e["predicted_class"] in ("fake", "real")
    assert x["predicted_class"] in ("fake", "real")

    image = Path(m["image_path"])

    actual_hash = hashlib.sha256(
        image.read_bytes()
    ).hexdigest()

    assert actual_hash == m["sha256"], image

    video = Path(m["video_name"]).stem

    if m["label"] == "fake":
        group = "_".join(sorted(video.split("_")))
    else:
        group = source_map[video]

    es = float(e["fake_probability"])
    xs = float(x["fake_probability"])

    assert 0 <= es <= 1
    assert 0 <= xs <= 1

    paired.append({
        "image_path": m["image_path"],
        "video_name": m["video_name"],
        "source_group": group,
        "actual_class": m["label"],
        "efficientnet_prediction": e["predicted_class"],
        "efficientnet_fake_probability": es,
        "xception_prediction": x["predicted_class"],
        "xception_fake_probability": xs
    })

print("Ground-truth correspondence: PASS")
print("Image SHA-256 verification: PASS")

groups = sorted({
    row["source_group"] for row in paired
})

videos = {
    (row["actual_class"], row["video_name"])
    for row in paired
}

assert len(groups) == 10
assert len(videos) == 40

y = np.array([
    int(r["actual_class"] == "fake")
    for r in paired
])

assert y.sum() == 387
assert len(y) - y.sum() == 392

ep = np.array([
    int(r["efficientnet_prediction"] == "fake")
    for r in paired
])

xp = np.array([
    int(r["xception_prediction"] == "fake")
    for r in paired
])

es = np.array([
    r["efficientnet_fake_probability"]
    for r in paired
])

xs = np.array([
    r["xception_fake_probability"]
    for r in paired
])

group_labels = np.array([
    r["source_group"] for r in paired
])

group_indices = [
    np.flatnonzero(group_labels == g)
    for g in groups
]

print("Paired images:", len(y))
print("Videos:", len(videos))
print("Independent source groups:", len(groups))

def divide(a, b):
    return float(a / b) if b else 0.0

def calculate(actual, predicted, scores):

    tp = np.sum((actual == 1) & (predicted == 1))
    tn = np.sum((actual == 0) & (predicted == 0))
    fp = np.sum((actual == 0) & (predicted == 1))
    fn = np.sum((actual == 1) & (predicted == 0))

    return np.array([
        divide(tp + tn, len(actual)),
        divide(tp, tp + fp),
        divide(tp, tp + fn),
        divide(2 * tp, 2 * tp + fp + fn),
        roc_auc_score(actual, scores),
        divide(tn, tn + fp),
        divide(fp, fp + tn),
        divide(fn, fn + tp)
    ])

eff_point = calculate(y, ep, es)
xce_point = calculate(y, xp, xs)

# Confirm previously reported point estimates.
assert np.isclose(eff_point[0], 617 / 779)
assert np.isclose(xce_point[0], 749 / 779)

assert np.isclose(eff_point[4], 0.864104, atol=0.000001)
assert np.isclose(xce_point[4], 0.990547381743395)

print("Published experiment metrics reproduced: PASS")

# Paired clustered bootstrap.
rng = np.random.default_rng(SEED)

eff_boot = []
xce_boot = []
diff_boot = []

print("Starting paired clustered bootstrap...")

for iteration in range(ITERATIONS):

    sampled = rng.integers(
        0, len(groups), size=len(groups)
    )

    idx = np.concatenate([
        group_indices[i] for i in sampled
    ])

    if len(np.unique(y[idx])) != 2:
        continue

    a = calculate(y[idx], ep[idx], es[idx])
    b = calculate(y[idx], xp[idx], xs[idx])

    eff_boot.append(a)
    xce_boot.append(b)
    diff_boot.append(b - a)

    if (iteration + 1) % 1000 == 0:
        print(
            f"Bootstrap: {iteration + 1}/{ITERATIONS}",
            flush=True
        )

eff_boot = np.asarray(eff_boot)
xce_boot = np.asarray(xce_boot)
diff_boot = np.asarray(diff_boot)

summary = []

for i, name in enumerate(METRICS):

    e_low, e_high = np.percentile(
        eff_boot[:, i], [2.5, 97.5]
    )

    x_low, x_high = np.percentile(
        xce_boot[:, i], [2.5, 97.5]
    )

    d_low, d_high = np.percentile(
        diff_boot[:, i], [2.5, 97.5]
    )

    summary.append({
        "metric": name,
        "efficientnet": float(eff_point[i]),
        "efficientnet_ci_lower": float(e_low),
        "efficientnet_ci_upper": float(e_high),
        "xception": float(xce_point[i]),
        "xception_ci_lower": float(x_low),
        "xception_ci_upper": float(x_high),
        "difference_xception_minus_efficientnet":
            float(xce_point[i] - eff_point[i]),
        "difference_ci_lower": float(d_low),
        "difference_ci_upper": float(d_high),
        "difference_ci_excludes_zero":
            bool(d_low > 0 or d_high < 0)
    })

write_csv(OUT / "paired_predictions.csv", paired)
write_csv(OUT / "paired_confidence_intervals.csv", summary)

bootstrap_rows = []

for i in range(len(diff_boot)):

    row = {"iteration": i + 1}

    for j, name in enumerate(METRICS):
        row[f"efficientnet_{name}"] = eff_boot[i, j]
        row[f"xception_{name}"] = xce_boot[i, j]
        row[f"difference_{name}"] = diff_boot[i, j]

    bootstrap_rows.append(row)

write_csv(
    OUT / "paired_bootstrap_iterations.csv",
    bootstrap_rows
)

# Source-group-level comparison.
group_results = []

for group, idx in zip(groups, group_indices):

    a = calculate(y[idx], ep[idx], es[idx])
    b = calculate(y[idx], xp[idx], xs[idx])

    row = {
        "source_group": group,
        "images": len(idx)
    }

    for i, name in enumerate(METRICS):
        row[f"efficientnet_{name}"] = float(a[i])
        row[f"xception_{name}"] = float(b[i])
        row[f"difference_{name}"] = float(b[i] - a[i])

    group_results.append(row)

write_csv(
    OUT / "source_group_comparison.csv",
    group_results
)

# Comparative ROC curve.
plt.figure(figsize=(8, 7))

for name, scores, point in [
    ("EfficientNet-B0", es, eff_point),
    ("Xception", xs, xce_point)
]:

    fpr, tpr, _ = roc_curve(y, scores)

    plt.plot(
        fpr, tpr,
        linewidth=2,
        label=f"{name} (AUC = {point[4]:.4f})"
    )

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    color="grey",
    label="Random classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Comparative ROC Curves - Independent Benchmark")
plt.legend(loc="lower right")
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    OUT / "comparative_roc_curve.png", dpi=300
)

plt.close()

# Comparative metrics with confidence intervals.
positions = np.arange(len(METRICS))

fig, ax = plt.subplots(figsize=(12, 6))

for point, boot, offset, name in [
    (eff_point, eff_boot, -0.18, "EfficientNet-B0"),
    (xce_point, xce_boot, 0.18, "Xception")
]:

    low, high = np.percentile(
        boot, [2.5, 97.5], axis=0
    )

    bars = ax.bar(
        positions + offset,
        point,
        width=0.34,
        label=name
    )

    color = bars[0].get_facecolor()

    for j in range(len(METRICS)):

        xpos = positions[j] + offset

        ax.vlines(
            xpos, low[j], high[j],
            color="black", linewidth=1.2
        )

        ax.hlines(
            [low[j], high[j]],
            xpos - 0.04,
            xpos + 0.04,
            color="black"
        )

ax.set_xticks(positions)

ax.set_xticklabels([
    "Accuracy", "Precision", "Recall", "F1",
    "ROC-AUC", "Specificity", "FPR", "FNR"
], rotation=25, ha="right")

ax.set_ylabel("Metric value")
ax.set_ylim(0, 1.08)
ax.set_title("Model Performance with 95% Clustered Bootstrap CIs")
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUT / "comparative_performance.png", dpi=300
)

plt.close(fig)

# Paired difference confidence intervals.
fig, ax = plt.subplots(figsize=(9, 6))

for i, row in enumerate(summary):

    point = row[
        "difference_xception_minus_efficientnet"
    ]

    low = row["difference_ci_lower"]
    high = row["difference_ci_upper"]

    ax.hlines(i, low, high, linewidth=2)
    ax.plot(point, i, "o", color="black")

ax.axvline(0, color="grey", linestyle="--")
ax.set_yticks(positions)
ax.set_yticklabels(METRICS)
ax.invert_yaxis()
ax.set_xlabel("Xception minus EfficientNet-B0")
ax.set_title("Paired Performance Differences with 95% CIs")
ax.grid(axis="x", alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUT / "paired_difference_confidence_intervals.png",
    dpi=300
)

plt.close(fig)

# Record statistical configuration.
metadata = {
    "method": "paired source-group clustered bootstrap",
    "confidence_level": 0.95,
    "interval_method": "percentile",
    "random_seed": SEED,
    "requested_iterations": ITERATIONS,
    "valid_iterations": len(diff_boot),
    "test_images": len(y),
    "fake_images": int(y.sum()),
    "real_images": int(len(y) - y.sum()),
    "videos": len(videos),
    "source_groups": len(groups),
    "source_group_ids": groups,
    "positive_class": "fake",
    "difference_direction": "Xception minus EfficientNet-B0",
    "image_correspondence_verified": True,
    "ground_truth_verified": True,
    "image_sha256_verified": True,
    "input_file_sha256": {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [EFF, XCE, MAN]
    },
    "limitations": [
        "Only ten source groups",
        "Exploratory confidence intervals",
        "Conditional on the fitted models",
        "No adjustment for multiple comparisons",
        "Different model training configurations",
        "Same-dataset unseen-source benchmark"
    ]
}

(OUT / "statistical_metadata.json").write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 70)
print("PAIRED STATISTICAL COMPARISON COMPLETE")
print("=" * 70)

print("Valid bootstrap iterations:", len(diff_boot))

for row in summary:

    print(f"\n{row['metric'].upper()}")

    print(
        f"  EfficientNet: {row['efficientnet']:.4f} "
        f"[{row['efficientnet_ci_lower']:.4f}, "
        f"{row['efficientnet_ci_upper']:.4f}]"
    )

    print(
        f"  Xception:     {row['xception']:.4f} "
        f"[{row['xception_ci_lower']:.4f}, "
        f"{row['xception_ci_upper']:.4f}]"
    )

    print(
        f"  Difference:   "
        f"{row['difference_xception_minus_efficientnet']:+.4f} "
        f"[{row['difference_ci_lower']:+.4f}, "
        f"{row['difference_ci_upper']:+.4f}]"
    )

    print(
        "  Difference CI excludes zero:",
        row["difference_ci_excludes_zero"]
    )

print("\nResults saved to:", OUT.resolve())
