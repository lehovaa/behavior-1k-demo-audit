import numpy as np
import pandas as pd

selected = pd.read_csv("results/selected_episodes.csv")
events = pd.read_csv("results/zero_transition_details.csv")

records = []

for episode_id, group in events.groupby("episode"):
    row = selected[selected["episode_index"] == episode_id].iloc[0]

    chunk = int(row["data/chunk_index"])
    file_idx = int(row["data/file_index"])

    path = (
        f"dataset/data/chunk-{chunk:03d}/"
        f"file-{file_idx:03d}.parquet"
    )

    df = pd.read_parquet(
        path, columns=["episode_index", "frame_index", "action"]
    )

    ep = df[df["episode_index"] == episode_id].sort_values("frame_index")

    actions = np.stack(ep["action"].to_numpy())
    frames = ep["frame_index"].to_numpy()

    for _, event in group.iterrows():
        start = int(event["start_frame"])
        end = int(event["end_frame"])
        dim = int(event["action_dim"])

        mask = (frames >= start) & (frames <= end)
        base = actions[mask, :3]

        other_dims = [d for d in range(3) if d != dim]
        others = base[:, other_dims]

        # Check whether other base dimensions continued moving.
        other_active = np.any(np.abs(others) > 0.05, axis=1)

        records.append({
            "episode": int(episode_id),
            "action_dim": dim,
            "start_frame": start,
            "end_frame": end,
            "duration_frames": len(base),
            "other_base_active_frames": int(other_active.sum()),
            "other_base_active_pct": round(
                100 * other_active.mean(), 1
            ),
            "max_other_base_magnitude": round(
                float(np.max(np.abs(others))), 5
            ),
            "all_base_zero_frames": int(
                np.all(base == 0, axis=1).sum()
            )
        })

result = pd.DataFrame(records)
result.to_csv("results/base_zero_context.csv", index=False)

print("=== BASE ACTION CONTEXT ===")
print(result.to_string(index=False))
print("\nSaved: results/base_zero_context.csv")
