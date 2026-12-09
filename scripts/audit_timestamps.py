import numpy as np
import pandas as pd

selected = pd.read_csv("results/selected_episodes.csv")
records = []

for (chunk, file_idx), group in selected.groupby(
    ["data/chunk_index", "data/file_index"]
):
    path = (
        f"dataset/data/chunk-{int(chunk):03d}/"
        f"file-{int(file_idx):03d}.parquet"
    )

    df = pd.read_parquet(
        path,
        columns=["episode_index", "frame_index", "timestamp"]
    )

    ids = set(group["episode_index"].astype(int))
    df = df[df["episode_index"].isin(ids)]

    for episode_id, ep in df.groupby("episode_index"):
        ep = ep.sort_values("frame_index")
        frames = ep["frame_index"].to_numpy()
        times = ep["timestamp"].to_numpy()

        frame_diff = np.diff(frames)
        time_diff = np.diff(times)

        records.append({
            "episode": int(episode_id),
            "frames": len(ep),
            "frame_index_gaps": int(np.sum(frame_diff != 1)),
            "nonincreasing_timestamps": int(np.sum(time_diff <= 0)),
            "large_timestamp_gaps": int(np.sum(time_diff > 1.5 / 30)),
            "max_time_gap": float(time_diff.max()) if len(time_diff) else 0,
        })

result = pd.DataFrame(records)
result.to_csv("results/timestamp_audit.csv", index=False)

print("=== TIMESTAMP AUDIT ===")
print("Episodes analyzed:", len(result))
print("Episodes with frame-index gaps:",
      (result["frame_index_gaps"] > 0).sum())
print("Episodes with nonincreasing timestamps:",
      (result["nonincreasing_timestamps"] > 0).sum())
print("Episodes with large timestamp gaps:",
      (result["large_timestamp_gaps"] > 0).sum())

print("\nTotal flagged transitions:")
print(result[
    ["frame_index_gaps",
     "nonincreasing_timestamps",
     "large_timestamp_gaps"]
].sum())

print("\nSaved results/timestamp_audit.csv")
