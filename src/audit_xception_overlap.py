
import json
import re
import csv
from pathlib import Path
import os

DATA_ROOT = Path(os.environ.get("DEEPFAKE_DATA_ROOT", r"C:\deepfake_data"))
from collections import Counter

SPLITS = Path(
    "baselines/xception/source/dataset/splits"
)

MANIFEST = Path(
    DATA_ROOT / "ffpp_own" / "split_manifest.json"
)

OUTPUT = Path("results/xception_overlap_audit")
OUTPUT.mkdir(parents=True, exist_ok=True)

# Load official FaceForensics++ partitions.

official = {}

for split in ("train", "val", "test"):
    pairs = json.loads(
        (SPLITS / f"{split}.json").read_text()
    )

    official[split] = {
        str(video_id)
        for pair in pairs
        for video_id in pair
    }

print("OFFICIAL FACEFORENSICS++ PARTITIONS")
print("=" * 50)

for split, ids in official.items():
    print(f"{split}: {len(ids)} source IDs")

assert not official["train"] & official["val"]
assert not official["train"] & official["test"]
assert not official["val"] & official["test"]

# Load project dataset manifest.

manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8-sig")
)

rows = []

for video in manifest["videos"]:

    path = video["path"]
    stem = Path(path.replace("\\", "/")).stem
    label = video["label"]
    split = video["split"]

    source = video.get("source", "")

    if (
        "faceforensics" in path.lower()
        and re.fullmatch(r"\d{3}(?:_\d{3})?", stem)
    ):
        ids = set(stem.split("_"))

        train_overlap = ids & official["train"]
        val_overlap = ids & official["val"]

        if train_overlap:
            status = "OFFICIAL_TRAIN_OVERLAP"

        elif val_overlap:
            status = "OFFICIAL_VAL_OVERLAP"

        elif ids <= official["test"]:
            status = "OFFICIAL_TEST_ONLY"

        else:
            status = "UNKNOWN_SOURCE"

    else:
        ids = set()
        train_overlap = set()
        val_overlap = set()
        status = "CUSTOM_OR_UNVERIFIED"

    rows.append({
        "video_path": path,
        "label": label,
        "project_split": split,
        "source": source,
        "source_ids": ",".join(sorted(ids)),
        "official_train_overlap":
            ",".join(sorted(train_overlap)),
        "official_val_overlap":
            ",".join(sorted(val_overlap)),
        "status": status,
        "frames_saved": video.get("frames_saved", 0),
    })

# Summarise all project partitions.

for split in ("train", "val", "test"):

    subset = [
        row for row in rows
        if row["project_split"] == split
    ]

    print(f"\nPROJECT {split.upper()} PARTITION")
    print("=" * 50)
    print(f"Total videos: {len(subset)}")

    counts = Counter(
        row["status"] for row in subset
    )

    for status, count in sorted(counts.items()):
        print(f"{status}: {count}")

# Detailed test partition audit.

test_rows = [
    row for row in rows
    if row["project_split"] == "test"
]

print("\nDETAILED TEST VIDEO AUDIT")
print("=" * 50)

for row in test_rows:
    print(
        f"{Path(row['video_path'].replace(chr(92), '/')).name}"
        f" | {row['label']}"
        f" | {row['status']}"
        f" | IDs: {row['source_ids']}"
    )

# Candidate independent FF++ test subset.

eligible = [
    row for row in test_rows
    if row["status"] == "OFFICIAL_TEST_ONLY"
]

print("\nCANDIDATE COMMON FF++ TEST SUBSET")
print("=" * 50)

print(f"Eligible videos: {len(eligible)}")

print(
    "Real videos:",
    sum(row["label"] == "real" for row in eligible)
)

print(
    "Fake videos:",
    sum(row["label"] == "fake" for row in eligible)
)

print(
    "Extracted frames:",
    sum(row["frames_saved"] for row in eligible)
)

# Save evidence.

with open(
    OUTPUT / "overlap_audit.csv",
    "w",
    newline="",
    encoding="utf-8",
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

(OUTPUT / "eligible_test_videos.json").write_text(
    json.dumps(eligible, indent=2),
    encoding="utf-8"
)

print(f"\nEvidence saved to: {OUTPUT}")
