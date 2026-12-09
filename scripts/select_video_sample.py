import pandas as pd
from pathlib import Path

selected = pd.read_csv("results/selected_episodes.csv")

cameras = [
    "observation.rgb.zed_link_camera_0",
    "observation.rgb.left_realsense_link_camera_0",
    "observation.rgb.right_realsense_link_camera_0",
]

paths = []

for camera in cameras:
    chunk_col = f"videos/{camera}/chunk_index"
    file_col = f"videos/{camera}/file_index"

    unique = (
        selected[[chunk_col, file_col]]
        .drop_duplicates()
        .sample(n=5, random_state=42)
    )

    for _, row in unique.iterrows():
        paths.append(
            f"videos/{camera}/"
            f"chunk-{int(row[chunk_col]):03d}/"
            f"file-{int(row[file_col]):03d}.mp4"
        )

Path("results/video_sample_list.txt").write_text(
    "\n".join(paths) + "\n"
)

print("Selected video files:", len(paths))
for path in paths:
    print(path)
