from faceforensics_download_v4 import download_files

filenames = [
    "866_878.mp4",
    "878_866.mp4",
    "183_253.mp4",
    "253_183.mp4",
    "210_241.mp4",
    "241_210.mp4",
    "272_396.mp4",
    "396_272.mp4"
]

base_url = (
    "http://kaldir.vc.in.tum.de/faceforensics/"
    "v3/manipulated_sequences/Face2Face/c23/videos/"
)

output_path = (
    "data/faceforensics/manipulated_sequences/"
    "Face2Face/c23/videos"
)

print("FaceForensics++ Terms of Use:")
print("http://kaldir.vc.in.tum.de/faceforensics/webpage/FaceForensics_TOS.pdf")

if input("Type YES to confirm acceptance: ").strip() != "YES":
    raise SystemExit("Download cancelled.")

download_files(filenames, base_url, output_path)

print("\nFace2Face download completed.")
