
import argparse
import csv
import hashlib
from pathlib import Path

import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from .dataset import get_transforms
from .model import load_model
from .utils import get_device


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate deepfake detection ROC-AUC."
    )

    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-dir", required=True)

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()

    test_dataset = ImageFolder(
        root=Path(args.data_dir) / "test",
        transform=get_transforms(train=False),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model, checkpoint = load_model(
        args.model_path, device
    )

    class_to_idx = checkpoint["class_to_idx"]

    if test_dataset.class_to_idx != class_to_idx:
        raise ValueError("Class mapping mismatch.")

    fake_index = class_to_idx["fake"]

    model.eval()

    labels_all = []
    predictions_all = []
    probabilities_all = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            logits = model(images)

            probabilities = torch.softmax(
                logits, dim=1
            )

            predictions = logits.argmax(dim=1)

            fake_probabilities = probabilities[:, fake_index]

            labels_all.extend(labels.tolist())

            predictions_all.extend(
                predictions.cpu().tolist()
            )

            probabilities_all.extend(
                fake_probabilities.cpu().tolist()
            )

    # Convert FAKE into the positive class for ROC-AUC.

    binary_labels = [
        int(label == fake_index)
        for label in labels_all
    ]

    if len(set(binary_labels)) != 2:
        raise ValueError("ROC-AUC requires both classes.")

    accuracy = accuracy_score(
        labels_all, predictions_all
    )

    precision = precision_score(
        labels_all,
        predictions_all,
        pos_label=fake_index,
        zero_division=0,
    )

    recall = recall_score(
        labels_all,
        predictions_all,
        pos_label=fake_index,
        zero_division=0,
    )

    f1 = f1_score(
        labels_all,
        predictions_all,
        pos_label=fake_index,
        zero_division=0,
    )

    auc_score = roc_auc_score(
        binary_labels,
        probabilities_all,
    )

    fpr, tpr, thresholds = roc_curve(
        binary_labels,
        probabilities_all,
        pos_label=1,
    )

    matrix = confusion_matrix(
        labels_all,
        predictions_all,
        labels=[
            class_to_idx["fake"],
            class_to_idx["real"],
        ],
    )

    model_hash = hashlib.sha256(
        Path(args.model_path).read_bytes()
    ).hexdigest()

    results = (
        f"Model: {args.model_path}\n"
        f"Model SHA-256: {model_hash}\n"
        f"Dataset: {args.data_dir}\n"
        f"Evaluation unit: image/frame\n"
        f"Test images: {len(test_dataset)}\n"
        f"Class mapping: {class_to_idx}\n"
        f"Accuracy: {accuracy:.4f}\n"
        f"Precision: {precision:.4f}\n"
        f"Recall: {recall:.4f}\n"
        f"F1-score: {f1:.4f}\n"
        f"ROC-AUC: {auc_score:.4f}\n"
        f"\nConfusion matrix (FAKE, REAL):\n"
        f"{matrix}\n"
    )

    print(results)

    (output_dir / "metrics.txt").write_text(
        results, encoding="utf-8"
    )

    # Generate ROC curve.

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        color="navy",
        linewidth=2,
        label=f"EfficientNet-B0 (AUC = {auc_score:.4f})",
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="grey",
        label="Chance-level classifier (AUC = 0.50)",
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "roc_curve.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # Export individual predictions.

    idx_to_class = {
        index: name
        for name, index in class_to_idx.items()
    }

    with open(
        output_dir / "predictions.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "image_path",
            "actual_class",
            "predicted_class",
            "fake_probability",
        ])

        for sample, actual, predicted, probability in zip(
            test_dataset.samples,
            labels_all,
            predictions_all,
            probabilities_all,
        ):

            writer.writerow([
                sample[0],
                idx_to_class[actual],
                idx_to_class[predicted],
                probability,
            ])

    print(f"\nEvidence saved to: {output_dir}")


if __name__ == "__main__":
    main()
