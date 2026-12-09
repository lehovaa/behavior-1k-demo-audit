from pathlib import Path
from fractions import Fraction
import json
import subprocess
import numpy as np
import pandas as pd

FPS = 30
root = Path("dataset")
paths = Path("results/video_sample_list.txt").read_text().splitlines()

# Load all metadata, not just the first chunk.
metadata = pd.concat(
    [
        pd.read_parquet(p)
        for p in sorted((root / "meta/episodes").glob("chunk-*/*.parquet"))
    ],
    ignore_index=True
)

records = []

for filename in paths:
    path = root / filename
    camera = filename.split("/")[1]
    chunk = int(path.parent.name.split("-")[1])
    file_idx = int(path.stem.split("-")[1])

    cols = {
        "chunk": f"videos/{camera}/chunk_index",
        "file": f"videos/{camera}/file_index",
        "start": f"videos/{camera}/from_timestamp",
        "end": f"videos/{camera}/to_timestamp",
    }

    episodes = metadata[
        (metadata[cols["chunk"]] == chunk) &
        (metadata[cols["file"]] == file_idx)
    ].copy().sort_values(cols["start"])

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries",
            "stream=nb_frames,avg_frame_rate,duration",
            "-of", "json",
            str(path)
        ],
        capture_output=True, text=True, check=True
    )

    stream = json.loads(probe.stdout)["streams"][0]
    video_frames = int(stream["nb_frames"])
    fps = float(Fraction(stream["avg_frame_rate"]))
    duration = float(stream["duration"])

    starts = np.rint(episodes[cols["start"]].to_numpy() * FPS).astype(int)
    ends = np.rint(episodes[cols["end"]].to_numpy() * FPS).astype(int)
    lengths = episodes["length"].to_numpy()

    gaps = starts[1:] - ends[:-1]
    frame_mismatches = int(np.sum(ends - starts != lengths))
    outside = int(np.sum((starts < 0) | (ends > video_frames)))

    record = {
        "video": filename,
        "camera": camera,
        "video_frames": video_frames,
        "fps": fps,
        "duration": duration,
        "episodes": len(episodes),
        "episode_frames": int(lengths.sum()),
        "frame_mismatches": frame_mismatches,
        "boundary_errors": outside,
        "gaps": int(np.sum(gaps > 0)),
        "overlaps": int(np.sum(gaps < 0)),
        "unaccounted_frames": int(video_frames - lengths.sum()),
        "continuous_from_start": bool(
            len(starts) > 0 and starts[0] == 0
            and ends[-1] == video_frames
        ),
        "duration_match": bool(
            abs(duration - video_frames / FPS) < 0.05
        ),
    }
    record["passed"] = bool(
        abs(fps - FPS) < 0.001
        and frame_mismatches == 0
        and outside == 0
        and record["gaps"] == 0
        and record["overlaps"] == 0
        and record["unaccounted_frames"] == 0
        and record["continuous_from_start"]
        and record["duration_match"]
    )

    records.append(record)
    print(
        f"{'PASS' if record['passed'] else 'CHECK'}: "
        f"{filename} ({len(episodes)} episodes)",
        flush=True
    )

result = pd.DataFrame(records)
result.to_csv("results/video_sample_audit.csv", index=False)

print("\n=== VIDEO AUDIT SUMMARY ===")
print("Videos checked:", len(result))
print("Videos passed:", int(result["passed"].sum()))
print("Videos needing investigation:", int((~result["passed"]).sum()))
print("Episodes covered:", int(result["episodes"].sum()))
print("Frame-span mismatches:", int(result["frame_mismatches"].sum()))
print("Boundary errors:", int(result["boundary_errors"].sum()))
print("Gaps:", int(result["gaps"].sum()))
print("Overlaps:", int(result["overlaps"].sum()))
print("\nSaved results/video_sample_audit.csv")
