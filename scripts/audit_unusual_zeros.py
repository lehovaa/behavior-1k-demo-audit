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
        path, columns=["episode_index", "frame_index", "action"]
    )

    ids = set(group["episode_index"].astype(int))
    df = df[df["episode_index"].isin(ids)]

    for episode_id, ep in df.groupby("episode_index"):
        ep = ep.sort_values("frame_index")
        actions = np.stack(ep["action"].to_numpy())

        for dim in range(23):
            if dim == 6:
                continue

            values = actions[:, dim]
            zeros = values == 0

            boundaries = np.diff(
                np.r_[False, zeros, False].astype(int)
            )
            starts = np.where(boundaries == 1)[0]
            ends = np.where(boundaries == -1)[0]
            lengths = ends - starts

            long_runs = lengths >= 30

            suspicious = []
            for start, end in zip(starts, ends):
                if start == 0 or end >= len(values):
                    continue

                before = values[start - 1]
                after = values[end]

                if abs(before) > 0.05 and abs(after) > 0.05:
                    suspicious.append((start, end))

            records.append({
                "episode": int(episode_id),
                "action_dim": dim,
                "frames": len(values),
                "zero_frames": int(zeros.sum()),
                "zero_runs": len(lengths),
                "long_zero_runs": int(long_runs.sum()),
                "long_zero_frames": int(lengths[long_runs].sum()),
                "suspicious_zero_runs": len(suspicious),
                "suspicious_zero_frames": int(
                    sum(end - start for start, end in suspicious)
                )
            })

result = pd.DataFrame(records)
result.to_csv("results/unusual_zero_audit.csv", index=False)

summary = (
    result.groupby("action_dim")
    .agg(
        episodes_with_zeros=("zero_frames", lambda x: (x > 0).sum()),
        episodes_with_long_runs=("long_zero_runs", lambda x: (x > 0).sum()),
        episodes_with_suspicious_runs=(
            "suspicious_zero_runs", lambda x: (x > 0).sum()
        ),
        suspicious_runs=("suspicious_zero_runs", "sum"),
        suspicious_frames=("suspicious_zero_frames", "sum")
    )
    .sort_values("suspicious_runs", ascending=False)
)

summary.to_csv("results/unusual_zero_summary.csv")

print("=== UNUSUAL ZERO AUDIT ===")
print("Episodes analyzed:", result["episode"].nunique())
print("\n=== SUMMARY ===")
print(summary.to_string())

print("\nSaved:")
print("results/unusual_zero_audit.csv")
print("results/unusual_zero_summary.csv")
