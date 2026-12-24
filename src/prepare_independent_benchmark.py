import json
import csv
import hashlib
from pathlib import Path
import os

DATA_ROOT = Path(os.environ.get("DEEPFAKE_DATA_ROOT", r"C:\deepfake_data"))
from collections import Counter

import cv2

ROOT = Path(DATA_ROOT / "independent_benchmark")
MANIFEST = ROOT / "benchmark_manifest.json"
OUTPUT = ROOT / "test"
EVIDENCE = Path("results/independent_benchmark_preparation")

FRAMES_PER_VIDEO = 20
FACE_MARGIN = 0.25

EVIDENCE.mkdir(parents=True, exist_ok=True)

manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8")
)

videos = manifest["videos"]

assert len(videos) == 40
assert Counter(v["label"] for v in videos) == {
    "real": 20,
    "fake": 20
}

# Protect existing benchmark images.

if OUTPUT.exists() and any(OUTPUT.rglob("*.png")):
    raise RuntimeError(
        "Benchmark output already contains PNG images."
    )

cascade_path = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(cascade_path)

if face_detector.empty():
    raise RuntimeError("Could not load face detector.")

def crop_face(frame):

    gray = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    if len(faces) == 0:
        return None

    x, y, w, h = max(
        faces,
        key=lambda face: face[2] * face[3]
    )

    margin = int(max(w, h) * FACE_MARGIN)

    height, width = frame.shape[:2]

    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(width, x + w + margin)
    y2 = min(height, y + h + margin)

    face = frame[y1:y2, x1:x2]

    if face.size == 0:
        return None

    # Preserve native crop resolution.
    return face

video_records = []
frame_records = []

print("INDEPENDENT BENCHMARK PREPROCESSING")
print("=" * 60)
print("OpenCV version:", cv2.__version__)
print("Videos:", len(videos))
print("Maximum frames per video:", FRAMES_PER_VIDEO)

for number, video in enumerate(videos, 1):

    video_path = Path(video["path"])
    label = video["label"]

    destination = OUTPUT / label
    destination.mkdir(parents=True, exist_ok=True)

    # Verify source file fingerprint.

    current_hash = hashlib.sha256(
        video_path.read_bytes()
    ).hexdigest()

    if current_hash != video["sha256"]:
        raise RuntimeError(
            f"SHA-256 mismatch: {video_path}"
        )

    capture = cv2.VideoCapture(str(video_path))

    opened = capture.isOpened()

    total = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    ) if opened else 0

    saved = 0
    decode_failed = 0
    no_face = 0
    write_failed = 0

    indices = []

    if opened and total > 0:

        indices = sorted({
            min(
                int((i + 0.5) * total / FRAMES_PER_VIDEO),
                total - 1
            )
            for i in range(FRAMES_PER_VIDEO)
        })

        for frame_index in indices:

            seek_ok = capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_index
            )

            if not seek_ok:
                decode_failed += 1
                continue

            success, frame = capture.read()

            if not success:
                decode_failed += 1
                continue

            face = crop_face(frame)

            if face is None:
                no_face += 1
                continue

            filename = (
                f"{video_path.stem}"
                f"_f{frame_index:05d}.png"
            )

            image_path = destination / filename

            if not cv2.imwrite(str(image_path), face):
                write_failed += 1
                continue

            saved += 1

            frame_records.append({
                "image_path": str(image_path),
                "video_name": video_path.name,
                "label": label,
                "source_ids": ",".join(
                    video["source_ids"]
                ),
                "frame_index": frame_index,
                "crop_width": face.shape[1],
                "crop_height": face.shape[0],
                "sha256": hashlib.sha256(
                    image_path.read_bytes()
                ).hexdigest()
            })

    capture.release()

    video_records.append({
        "video_name": video_path.name,
        "label": label,
        "source_ids": ",".join(video["source_ids"]),
        "video_opened": opened,
        "total_video_frames": total,
        "sampled_frames": len(indices),
        "frames_saved": saved,
        "decode_failures": decode_failed,
        "no_face_detected": no_face,
        "write_failures": write_failed
    })

    print(
        f"[{number:02d}/{len(videos)}] "
        f"{label:4s} | "
        f"{video_path.name:15s} | "
        f"saved={saved:2d}/{len(indices):2d} | "
        f"no_face={no_face:2d} | "
        f"decode_failed={decode_failed}"
    )

# Save reproducibility evidence.

with (EVIDENCE / "video_extraction.csv").open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(video_records[0].keys())
    )

    writer.writeheader()
    writer.writerows(video_records)

if frame_records:

    with (EVIDENCE / "frame_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(frame_records[0].keys())
        )

        writer.writeheader()
        writer.writerows(frame_records)

counts = Counter(
    record["label"] for record in frame_records
)

total_sampled = sum(
    record["sampled_frames"]
    for record in video_records
)

total_saved = len(frame_records)

failed_videos = [
    record["video_name"]
    for record in video_records
    if record["frames_saved"] == 0
]

summary = {
    "opencv_version": cv2.__version__,
    "videos_attempted": len(videos),
    "videos_with_faces": sum(
        r["frames_saved"] > 0 for r in video_records
    ),
    "failed_videos": failed_videos,
    "frames_per_video": FRAMES_PER_VIDEO,
    "frames_sampled": total_sampled,
    "real_images": counts["real"],
    "fake_images": counts["fake"],
    "total_images": total_saved,
    "face_extraction_rate": (
        total_saved / total_sampled
        if total_sampled else 0
    ),
    "decode_failures": sum(
        r["decode_failures"] for r in video_records
    ),
    "no_face_detected": sum(
        r["no_face_detected"] for r in video_records
    ),
    "write_failures": sum(
        r["write_failures"] for r in video_records
    ),
    "face_margin": FACE_MARGIN,
    "face_detector": "OpenCV Haar Cascade",
    "scale_factor": 1.1,
    "min_neighbors": 5,
    "min_face_size": [40, 40],
    "image_format": "PNG",
    "image_resolution": "native crop",
    "frame_sampling": "uniform"
}

(EVIDENCE / "preprocessing_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nPREPROCESSING SUMMARY")
print("=" * 60)
print(json.dumps(summary, indent=2))
print("\nDataset saved to:", OUTPUT)
print("Evidence saved to:", EVIDENCE)
