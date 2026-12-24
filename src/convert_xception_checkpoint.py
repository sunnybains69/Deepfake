import sys
import json
import hashlib
from pathlib import Path

import torch
import torch.nn as nn

SOURCE = Path(
    "baselines/xception/source/classification"
).resolve()

sys.path.insert(0, str(SOURCE))

from network.xception import (
    Xception,
    Block,
    SeparableConv2d,
    xception
)

CHECKPOINT = next(
    Path("baselines/xception/weights/extracted")
    .rglob("face_detection/xception/all_c23.p")
)

OUTPUT = Path(
    "baselines/xception/weights/"
    "xception_all_c23_state_dict.pth"
)

EVIDENCE = Path(
    "results/xception_checkpoint_conversion"
)

EXPECTED_HASH = (
    "9983c940455b1825ce9b35ebbf6ea989"
    "213b537d032a42289f687a82d1ebb9ff"
)

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

class TransferModel(nn.Module):

    def forward(self, x):
        return self.model(x)

# The historical THNN backend is not needed when
# parameters are transferred to a fresh modern model.

def legacy_backend_placeholder():
    return None

print("XCEPTION CHECKPOINT CONVERSION")
print("=" * 60)

original_hash = sha256(CHECKPOINT)

print("Original checkpoint:", CHECKPOINT)
print("Original SHA256:", original_hash)

if original_hash != EXPECTED_HASH:
    raise RuntimeError(
        "Checkpoint fingerprint mismatch."
    )

if OUTPUT.exists():
    raise RuntimeError(
        "Converted checkpoint already exists."
    )

# Explicit mappings for the audited legacy classes.

allowed_globals = [
    (
        TransferModel,
        "network.models.TransferModel"
    ),
    (
        Xception,
        "pretrainedmodels.models.xception.Xception"
    ),
    (
        Block,
        "pretrainedmodels.models.xception.Block"
    ),
    (
        SeparableConv2d,
        "pretrainedmodels.models.xception.SeparableConv2d"
    ),
    (
        legacy_backend_placeholder,
        "torch.nn.backends.thnn._get_thnn_function_backend"
    ),
    nn.Conv2d,
    nn.BatchNorm2d,
    nn.ReLU,
    nn.Sequential,
    nn.MaxPool2d,
    nn.Linear
]

print("\nAttempting restricted checkpoint loading...")

try:

    with torch.serialization.safe_globals(
        allowed_globals
    ):

        legacy_model = torch.load(
            CHECKPOINT,
            map_location="cpu",
            weights_only=True
        )

except Exception as error:

    print("\nRESTRICTED LOADING FAILED")
    print(type(error).__name__)
    print(str(error))

    print(
        "\nNo unrestricted loading attempted."
    )

    raise SystemExit(1)

print("Restricted checkpoint loading successful.")
print("Loaded object type:", type(legacy_model))

if not isinstance(legacy_model, TransferModel):
    raise TypeError(
        "Unexpected checkpoint object type."
    )

if not isinstance(legacy_model.model, Xception):
    raise TypeError(
        "Unexpected internal architecture."
    )

legacy_state = legacy_model.model.state_dict()

print("Legacy state entries:", len(legacy_state))

# Create a fresh model using the reviewed
# original Xception architecture.

modern_model = xception(
    num_classes=2,
    pretrained=False
)

modern_state = modern_model.state_dict()

# Compare parameter names and dimensions.

missing = sorted(
    set(modern_state) - set(legacy_state)
)

unexpected = sorted(
    set(legacy_state) - set(modern_state)
)

shape_mismatches = []

for key in set(modern_state) & set(legacy_state):

    if modern_state[key].shape != legacy_state[key].shape:

        shape_mismatches.append({
            "key": key,
            "expected": list(
                modern_state[key].shape
            ),
            "actual": list(
                legacy_state[key].shape
            )
        })

print("\nARCHITECTURE COMPATIBILITY")
print("Missing keys:", missing)
print("Unexpected keys:", unexpected)
print("Shape mismatches:", shape_mismatches)

# Old BatchNorm checkpoints may not contain
# num_batches_tracked counters.

allowed_missing = [
    key for key in missing
    if key.endswith("num_batches_tracked")
]

other_missing = [
    key for key in missing
    if key not in allowed_missing
]

if other_missing or unexpected or shape_mismatches:

    raise RuntimeError(
        "Architecture compatibility check failed."
    )

converted_state = {}

for key in modern_state:

    if key in legacy_state:

        converted_state[key] = (
            legacy_state[key]
            .detach()
            .cpu()
            .clone()
        )

    else:

        converted_state[key] = (
            modern_state[key]
            .detach()
            .cpu()
            .clone()
        )

# Require strict compatibility.

modern_model.load_state_dict(
    converted_state,
    strict=True
)

modern_model.eval()

# Verify that original tensors are unchanged.

loaded_state = modern_model.state_dict()

for key in legacy_state:

    if not torch.equal(
        legacy_state[key].cpu(),
        loaded_state[key].cpu()
    ):

        raise RuntimeError(
            f"Tensor verification failed: {key}"
        )

print("Original tensor values preserved.")

# Initial inference test.

print("\nRunning CPU inference smoke test...")

with torch.inference_mode():

    dummy = torch.zeros(
        1, 3, 299, 299
    )

    logits = modern_model(dummy)

    probabilities = torch.softmax(
        logits,
        dim=1
    )

if tuple(logits.shape) != (1, 2):

    raise RuntimeError(
        "Unexpected output dimensions."
    )

if not torch.isfinite(logits).all():

    raise RuntimeError(
        "Non-finite model output."
    )

print("Input shape:", tuple(dummy.shape))
print("Output shape:", tuple(logits.shape))
print("Probabilities:", probabilities.tolist())

# Save only the modern tensor state dictionary.

torch.save(
    modern_model.state_dict(),
    OUTPUT
)

converted_hash = sha256(OUTPUT)

EVIDENCE.mkdir(
    parents=True,
    exist_ok=True
)

report = {
    "original_checkpoint": str(CHECKPOINT),
    "original_sha256": original_hash,
    "converted_checkpoint": str(OUTPUT),
    "converted_sha256": converted_hash,
    "pytorch_version": torch.__version__,
    "restricted_loading": True,
    "legacy_state_entries": len(legacy_state),
    "converted_state_entries": len(converted_state),
    "missing_batchnorm_counters": allowed_missing,
    "unexpected_keys": unexpected,
    "shape_mismatches": shape_mismatches,
    "original_tensors_preserved": True,
    "strict_loading": True,
    "smoke_test_passed": True,
    "output_shape": list(logits.shape),
    "parameter_count": sum(
        p.numel()
        for p in modern_model.parameters()
    ),
    "retraining_performed": False
}

report_path = (
    EVIDENCE / "conversion_report.json"
)

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nCONVERSION SUMMARY")
print("=" * 60)
print(json.dumps(report, indent=2))

print("\nConverted checkpoint:", OUTPUT)
print("Evidence saved to:", report_path)
print("\nConversion completed successfully.")
