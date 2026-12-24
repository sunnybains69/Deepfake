
import json
import re
import random
from pathlib import Path
import os

DATA_ROOT = Path(os.environ.get("DEEPFAKE_DATA_ROOT", r"C:\deepfake_data"))

OFFICIAL_TEST = Path(
    "baselines/xception/source/dataset/splits/test.json"
)

MANIFEST = Path(
    DATA_ROOT / "ffpp_own" / "split_manifest.json"
)

OUTPUT = Path("results/xception_overlap_audit")
OUTPUT.mkdir(parents=True, exist_ok=True)

# Load official test pairs.

official_pairs = json.loads(
    OFFICIAL_TEST.read_text(encoding="utf-8")
)

# Collect source IDs from all project partitions.

manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8-sig")
)

used_ids = set()

for video in manifest["videos"]:

    path = video["path"]

    stem = Path(
        path.replace("\\", "/")
    ).stem

    if (
        "faceforensics" in path.lower()
        and re.fullmatch(r"\d{3}(?:_\d{3})?", stem)
    ):
        used_ids.update(stem.split("_"))

# Inspect locally downloaded original and manipulated
# FaceForensics++ videos.

local_root = Path("data/faceforensics")

if not local_root.is_dir():
    raise FileNotFoundError(local_root)

local_ids = set()

for video in local_root.rglob("*.mp4"):

    if re.fullmatch(
        r"\d{3}(?:_\d{3})?", video.stem
    ):
        local_ids.update(video.stem.split("_"))

excluded_ids = used_ids | local_ids

# Select pairs with no known project overlap.

eligible_pairs = [
    pair for pair in official_pairs
    if not set(pair) & excluded_ids
]

print("INDEPENDENT BENCHMARK CANDIDATES")
print("=" * 50)

print("Official test pairs:", len(official_pairs))
print("Manifest source IDs:", len(used_ids))
print("Locally downloaded source IDs:", len(local_ids))
print("Total excluded source IDs:", len(excluded_ids))
print("Eligible test pairs:", len(eligible_pairs))

# Reproducible random selection.

rng = random.Random(42)

selected_pairs = rng.sample(
    sorted(eligible_pairs),
    min(10, len(eligible_pairs))
)

print("\nSELECTED BENCHMARK PAIRS")
print("=" * 50)

for index, pair in enumerate(selected_pairs, 1):

    print(f"{index:02d}: {pair[0]} - {pair[1]}")

selected_ids = sorted({
    video_id
    for pair in selected_pairs
    for video_id in pair
})

print("\nSelected source IDs:", selected_ids)

print("Genuine videos:", len(selected_ids))
print("Manipulated videos:", len(selected_pairs) * 2)
print("Total videos:", len(selected_pairs) * 4)

evidence = {
    "seed": 42,
    "compression": "c23",
    "manipulation": "Deepfakes",
    "excluded_source_ids": sorted(excluded_ids),
    "eligible_pairs": eligible_pairs,
    "selected_pairs": selected_pairs,
    "selected_source_ids": selected_ids
}

output_file = OUTPUT / "benchmark_selection.json"

output_file.write_text(
    json.dumps(evidence, indent=2),
    encoding="utf-8"
)

print(f"\nEvidence saved to: {output_file}")
