
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, roc_auc_score


experiments = [
    (
        "Earlier model - FF++",
        "results/roc_before_own/predictions.csv"
    ),
    (
        "Final model - FF++",
        "results/roc_final_model/predictions.csv"
    ),
    (
        "Earlier model - Combined",
        "results/roc_combined_before_own/predictions.csv"
    ),
    (
        "Final model - Combined",
        "results/roc_combined_final/predictions.csv"
    ),
]

output_dir = Path("results/roc_comparison")
output_dir.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(9, 7))

for label, filename in experiments:

    with open(filename, newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    y_true = [
        int(row["actual_class"].strip().lower() == "fake")
        for row in rows
    ]

    scores = [
        float(row["fake_probability"])
        for row in rows
    ]

    fpr, tpr, _ = roc_curve(y_true, scores)
    auc = roc_auc_score(y_true, scores)

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{label} (AUC = {auc:.4f})"
    )

    print(f"{label}: ROC-AUC = {auc:.4f}")

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="grey",
    label="Random classifier (AUC = 0.5000)"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Comparison of Frame-Level ROC Curves")
plt.xlim(0, 1)
plt.ylim(0, 1.02)
plt.legend(loc="lower right", fontsize=9)
plt.grid(alpha=0.25)
plt.tight_layout()

output_file = output_dir / "roc_comparison.png"

plt.savefig(output_file, dpi=300)
plt.close()

print(f"\nROC comparison saved to: {output_file}")
