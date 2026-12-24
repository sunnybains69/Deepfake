"""
Re-encode your own real and fake videos with IDENTICAL settings.

Why: an iPhone video is full HD at ~15 Mbit/s, while a Magic Hour
fake is heavily compressed (~0.4 Mbit/s). If they go into training
as they are, the model can learn "low quality = fake" instead of
learning what a face swap looks like. Passing every video through the
same encoder at the same bitrate removes that shortcut.

It also:
  * removes all metadata, including the GPS location iPhones save,
  * converts .MOV files to plain H.264 .mp4 that OpenCV reads fully,
  * applies the phone's rotation so portrait videos stay upright,
  * drops the audio (not used by the model).

The folder structure is copied, so this:

    own_raw/train/real/session01.MOV
    own_raw/train/fake/session01.mp4

becomes:

    own_videos/train/real/session01.mp4
    own_videos/train/fake/session01.mp4

Requires ffmpeg. On Windows:  winget install --id Gyan.FFmpeg -e
(then close and reopen VS Code).

    python -m src.standardise_videos --input-dir C:\\deepfake_data\\own_raw --output-dir C:\\deepfake_data\\own_videos
"""

import argparse
import shutil
import subprocess
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}


def build_command(
    source: Path,
    destination: Path,
    short_side: int,
    bitrate_kbps: int,
    fps: int,
) -> list[str]:
    # Scale so the SHORTER side is `short_side` pixels, for both
    # landscape and portrait videos. -2 keeps the width/height even.
    scale = (
        f"scale='if(gt(iw,ih),-2,{short_side})':"
        f"'if(gt(iw,ih),{short_side},-2)'"
    )

    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-i", str(source),
        "-map", "0:v:0",
        "-an",
        "-map_metadata", "-1",
        "-vf", f"{scale},fps={fps}",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-b:v", f"{bitrate_kbps}k",
        "-maxrate", f"{int(bitrate_kbps * 1.25)}k",
        "-bufsize", f"{bitrate_kbps * 2}k",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(destination),
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Re-encode real and fake videos with identical settings."
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--short-side", type=int, default=720,
        help="Height of landscape / width of portrait output (pixels).",
    )
    parser.add_argument(
        "--bitrate", type=int, default=400,
        help="Video bitrate in kbit/s, applied to every video.",
    )
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit(
            "ffmpeg was not found. Install it with:\n"
            "    winget install --id Gyan.FFmpeg -e\n"
            "then close and reopen VS Code and try again."
        )

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        raise SystemExit(f"Folder not found: {input_dir}")

    if output_dir.resolve() == input_dir.resolve():
        raise SystemExit("Output folder must be different from the input folder.")

    videos = sorted(
        path for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )

    if not videos:
        raise SystemExit(f"No videos found in {input_dir}")

    destinations = [v.relative_to(input_dir).with_suffix(".mp4") for v in videos]
    duplicates = {str(d) for d in destinations if destinations.count(d) > 1}
    if duplicates:
        raise SystemExit(
            "These files would overwrite each other (same name, "
            f"different extension): {sorted(duplicates)}"
        )

    failures = 0

    for index, source in enumerate(videos, start=1):
        relative = source.relative_to(input_dir).with_suffix(".mp4")
        destination = output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)

        print(f"[{index}/{len(videos)}] {relative}")

        result = subprocess.run(
            build_command(source, destination, args.short_side, args.bitrate, args.fps),
            capture_output=True,
            text=True,
        )

        if result.returncode != 0 or not destination.exists():
            failures += 1
            print(f"  ! Failed: {result.stderr.strip()[-500:]}")

    print(
        f"\nDone: {len(videos) - failures} converted, {failures} failed. "
        f"Output in {output_dir}"
    )


if __name__ == "__main__":
    main()
