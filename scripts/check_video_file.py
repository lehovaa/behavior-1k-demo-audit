import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

camera = "observation.rgb.zed_link_camera_0"
chunk = 0
file_idx = 0
fps = 30

video_path = Path(
    f"dataset/videos/{camera}/chunk-{chunk:03d}/"
    f"file-{file_idx:03d}.mp4"
)

# Read all episode metadata for the first metadata chunk.
metadata = pd.read_parquet(
    "dataset/meta/episodes/chunk-000/file-000.parquet"
)

chunk_col = f"videos/{camera}/chunk_index"
file_col = f"videos/{camera}/file_index"
start_col = f"videos/{camera}/from_timestamp"
end_col = f"videos/{camera}/to_timestamp"

episodes = metadata[
    (metadata[chunk_col] == chunk) &
    (metadata[file_col] == file_idx)
].copy()

# Inspect the actual MP4 metadata.
probe = subprocess.run(
    [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries",
        "stream=nb_frames,avg_frame_rate,duration",
        "-of", "json",
        str(video_path)
    ],
    capture_output=True,
    text=True,
    check=True
)

stream = json.loads(probe.stdout)["streams"][0]

video_frames = int(stream["nb_frames"])
video_duration = float(stream["duration"])

episodes["expected_duration"] = episodes["length"] / fps
episodes["metadata_duration"] = (
    episodes[end_col] - episodes[start_col]
)

episodes["duration_error"] = (
    episodes["metadata_duration"] -
    episodes["expected_duration"]
).abs()

episodes["start_frame"] = np.rint(
    episodes[start_col] * fps
).astype(int)

episodes["end_frame"] = np.rint(
    episodes[end_col] * fps
).astype(int)

episodes["frame_span"] = (
    episodes["end_frame"] - episodes["start_frame"]
)

episodes["frame_count_match"] = (
    episodes["frame_span"] == episodes["length"]
)

episodes["within_video"] = (
    (episodes["start_frame"] >= 0) &
    (episodes["end_frame"] <= video_frames)
)

print("=== VIDEO FILE AUDIT ===")
print("Video:", video_path)
print("MP4 frames:", video_frames)
print("MP4 duration:", video_duration)
print("Episodes referencing video:", len(episodes))

print("\n=== CONSISTENCY CHECKS ===")
print("Episodes with frame-span mismatch:",
      (~episodes["frame_count_match"]).sum())

print("Episodes outside video boundaries:",
      (~episodes["within_video"]).sum())

print("Maximum duration error:",
      episodes["duration_error"].max())

print("\n=== EPISODE 15 ===")
print(
    episodes.loc[
        episodes["episode_index"] == 15,
        [
            "episode_index",
            "length",
            "start_frame",
            "end_frame",
            "frame_span",
            "frame_count_match",
            "within_video"
        ]
    ].to_string(index=False)
)

episodes.to_csv(
    "results/video_file_000_audit.csv",
    index=False
)

print("\nSaved results/video_file_000_audit.csv")
