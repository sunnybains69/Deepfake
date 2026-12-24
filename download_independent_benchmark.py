import json
import hashlib
from pathlib import Path
import os

DATA_ROOT = Path(os.environ.get("DEEPFAKE_DATA_ROOT", r"C:\deepfake_data"))
from faceforensics_download_v4 import download_files

SELECTION = Path(
    "results/xception_overlap_audit/benchmark_selection.json"
)

OUTPUT = Path(
    DATA_ROOT / "independent_benchmark"
)

BASE_URL = (
    "http://kaldir.vc.in.tum.de/faceforensics/v3/"
)

selection = json.loads(
    SELECTION.read_text(encoding="utf-8")
)

pairs = selection["selected_pairs"]
source_ids = selection["selected_source_ids"]

real_files = [
    f"{video_id}.mp4"
    for video_id in source_ids
]

fake_files = []

for first, second in pairs:
    fake_files.append(f"{first}_{second}.mp4")
    fake_files.append(f"{second}_{first}.mp4")

assert len(real_files) == 20
assert len(fake_files) == 20

real_dir = OUTPUT / "videos" / "real"
fake_dir = OUTPUT / "videos" / "fake"

real_url = (
    BASE_URL
    + "original_sequences/youtube/c23/videos/"
)

fake_url = (
    BASE_URL
    + "manipulated_sequences/Deepfakes/c23/videos/"
)

print("INDEPENDENT BENCHMARK DATASET")
print("=" * 50)
print("Source pairs:", len(pairs))
print("Genuine videos:", len(real_files))
print("Manipulated videos:", len(fake_files))
print("Compression: c23")

print("\nFaceForensics++ Terms of Use:")
print(
    "http://kaldir.vc.in.tum.de/faceforensics/"
    "webpage/FaceForensics_TOS.pdf"
)

if input("Type YES to confirm acceptance: ").strip() != "YES":
    raise SystemExit("Download cancelled.")

print("\nDownloading genuine videos...")

download_files(
    real_files,
    real_url,
    str(real_dir)
)

print("\nDownloading manipulated videos...")

download_files(
    fake_files,
    fake_url,
    str(fake_dir)
)

records = []

for label, folder, filenames, url in [
    ("real", real_dir, real_files, real_url),
    ("fake", fake_dir, fake_files, fake_url),
]:
    for filename in filenames:

        path = folder / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size == 0:
            raise ValueError(f"Empty file: {path}")

        sha256 = hashlib.sha256()

        with path.open("rb") as file:
            for block in iter(
                lambda: file.read(1024 * 1024), b""
            ):
                sha256.update(block)

        records.append({
            "filename": filename,
            "path": str(path),
            "label": label,
            "split": "test",
            "source_ids": path.stem.split("_"),
            "compression": "c23",
            "source_url": url + filename,
            "size_bytes": path.stat().st_size,
            "sha256": sha256.hexdigest()
        })

manifest = {
    "dataset": "Independent FaceForensics++ benchmark",
    "official_partition": "test",
    "selection_seed": selection["seed"],
    "selected_pairs": pairs,
    "total_videos": len(records),
    "videos": records
}

manifest_path = OUTPUT / "benchmark_manifest.json"

manifest_path.write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)

print("\nDOWNLOAD VERIFICATION")
print("=" * 50)
print("Genuine videos:", len(real_files))
print("Manipulated videos:", len(fake_files))
print("Total verified files:", len(records))

total_bytes = sum(
    record["size_bytes"]
    for record in records
)

print(f"Total dataset size: {total_bytes / (1024 ** 2):.2f} MB")
print("Manifest saved to:", manifest_path)
print("\nBenchmark download completed.")
