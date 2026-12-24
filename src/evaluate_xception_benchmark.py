import sys
import csv
import json
import hashlib
import time
from pathlib import Path
import os

DATA_ROOT = Path(os.environ.get("DEEPFAKE_DATA_ROOT", r"C:\deepfake_data"))

import torch
import numpy as np
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from safetensors.torch import load_file

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix
)

torch.set_num_threads(4)

ROOT = Path(
    DATA_ROOT / "independent_benchmark" / "test"
)

CHECKPOINT = Path(
    "baselines/xception/converted/xception_c23.safetensors"
)

OUTPUT = Path(
    "results/independent_benchmark_xception"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

ARCHITECTURE = Path(
    "baselines/xception/source/classification/network"
).resolve()

sys.path.insert(0, str(ARCHITECTURE))

from xception import xception

EXPECTED_HASH = (
    "5919b4697a149034a8c98663fd0ebcb7cf"
    "8ed4c33286a4d705da41371aadf6a9"
)

actual_hash = hashlib.sha256(
    CHECKPOINT.read_bytes()
).hexdigest()

assert actual_hash == EXPECTED_HASH, "Checkpoint mismatch"

print("Checkpoint integrity: PASS")

device = torch.device("cpu")

transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

dataset = datasets.ImageFolder(
    root=str(ROOT),
    transform=transform
)

assert dataset.class_to_idx == {
    "fake": 0,
    "real": 1
}

assert len(dataset) == 779

assert dataset.targets.count(0) == 387
assert dataset.targets.count(1) == 392

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

model = xception(
    num_classes=2,
    pretrained=False
)

state = load_file(
    str(CHECKPOINT),
    device="cpu"
)

model.load_state_dict(state, strict=True)

model.to(device)
model.eval()

print("Model: Xception FF++ all_c23")
print("Device:", device)
print("Test images:", len(dataset))
print("Fake images:", dataset.targets.count(0))
print("Real images:", dataset.targets.count(1))
print("Dataset class mapping:", dataset.class_to_idx)
print("Model class mapping: real=0, fake=1")
print("Starting evaluation...")

y_true = []
y_pred = []
y_score = []
rows = []

processed = 0
start = time.perf_counter()

with torch.inference_mode():

    for images, labels in loader:

        images = images.to(device)

        logits = model(images)

        if not torch.isfinite(logits).all().item():
            raise ValueError("Non-finite model output")

        probabilities = torch.softmax(
            logits, dim=1
        )

        fake_scores = probabilities[:, 1]

        predicted = logits.argmax(dim=1)

        for i in range(len(labels)):

            actual_fake = int(labels[i].item() == 0)

            predicted_fake = int(
                predicted[i].item() == 1
            )

            fake_probability = float(
                fake_scores[i].item()
            )

            image_path = dataset.samples[
                processed + i
            ][0]

            y_true.append(actual_fake)
            y_pred.append(predicted_fake)
            y_score.append(fake_probability)

            rows.append({
                "image_path": image_path,
                "actual_class": (
                    "fake" if actual_fake else "real"
                ),
                "predicted_class": (
                    "fake" if predicted_fake else "real"
                ),
                "fake_probability": fake_probability
            })

        processed += len(labels)

        if processed % 80 == 0 or processed == len(dataset):

            elapsed = time.perf_counter() - start

            print(
                f"Processed {processed}/{len(dataset)} "
                f"images | {elapsed:.1f}s elapsed",
                flush=True
            )

elapsed = time.perf_counter() - start

assert processed == len(dataset)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[1, 0]
)

tp, fn, fp, tn = cm.ravel()

metrics = {
    "model": "Xception FF++ all_c23",
    "checkpoint_sha256": actual_hash,
    "dataset": str(ROOT),
    "test_images": len(dataset),
    "fake_images": int(sum(y_true)),
    "real_images": int(len(y_true) - sum(y_true)),
    "positive_class": "fake",
    "model_fake_index": 1,
    "accuracy": float(
        accuracy_score(y_true, y_pred)
    ),
    "precision": float(
        precision_score(y_true, y_pred, zero_division=0)
    ),
    "recall": float(
        recall_score(y_true, y_pred, zero_division=0)
    ),
    "f1": float(
        f1_score(y_true, y_pred, zero_division=0)
    ),
    "roc_auc": float(
        roc_auc_score(y_true, y_score)
    ),
    "specificity": float(tn / (tn + fp)),
    "false_positive_rate": float(fp / (fp + tn)),
    "false_negative_rate": float(fn / (fn + tp)),
    "true_positive": int(tp),
    "false_negative": int(fn),
    "false_positive": int(fp),
    "true_negative": int(tn),
    "confusion_matrix": cm.tolist(),
    "input_resolution": [299, 299],
    "normalisation_mean": [0.5, 0.5, 0.5],
    "normalisation_std": [0.5, 0.5, 0.5],
    "decision_rule": "argmax",
    "device": str(device),
    "pytorch_version": str(torch.__version__),
    "evaluation_seconds": elapsed
}

with (OUTPUT / "predictions.csv").open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image_path",
            "actual_class",
            "predicted_class",
            "fake_probability"
        ]
    )

    writer.writeheader()
    writer.writerows(rows)

(OUTPUT / "metrics.json").write_text(
    json.dumps(metrics, indent=2),
    encoding="utf-8"
)

(OUTPUT / "metrics.txt").write_text(
    "\n".join(
        f"{key}: {value}"
        for key, value in metrics.items()
    ),
    encoding="utf-8"
)

fpr, tpr, thresholds = roc_curve(
    y_true,
    y_score
)

plt.figure(figsize=(7, 6))

plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=f"Xception (AUC = {metrics['roc_auc']:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Xception ROC Curve - Independent Benchmark")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT / "roc_curve.png",
    dpi=300
)

plt.close()

print("\n" + "=" * 55)
print("XCEPTION BENCHMARK COMPLETE")
print("=" * 55)

print(json.dumps(metrics, indent=2))

print("\nResults saved to:", OUTPUT.resolve())
