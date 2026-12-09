import numpy as np
import pandas as pd

selected = pd.read_csv("results/selected_episodes.csv")
flagged = pd.read_csv("results/unusual_zero_audit.csv")
flagged = flagged[flagged["suspicious_zero_runs"] > 0]

records = []

for episode_id, ep_flags in flagged.groupby("episode"):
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

    ep = df[df["episode_index"] == episode_id]
    ep = ep.sort_values("frame_index")

    actions = np.stack(ep["action"].to_numpy())
    frames = ep["frame_index"].to_numpy()

    for dim in ep_flags["action_dim"]:
        dim = int(dim)
        values = actions[:, dim]
        zeros = values == 0

        boundaries = np.diff(
            np.r_[False, zeros, False].astype(int)
        )

        starts = np.where(boundaries == 1)[0]
        ends = np.where(boundaries == -1)[0]

        for start, end in zip(starts, ends):
            if start == 0 or end >= len(values):
                continue

            before = values[start - 1]
            after = values[end]

            if abs(before) <= 0.05 or abs(after) <= 0.05:
                continue

            records.append({
                "episode": int(episode_id),
                "action_dim": dim,
                "start_frame": int(frames[start]),
                "end_frame": int(frames[end - 1]),
                "duration_frames": int(end - start),
                "value_before": round(float(before), 5),
                "value_after": round(float(after), 5),
                "same_direction": bool(np.sign(before) == np.sign(after))
            })

result = pd.DataFrame(records)
result = result.sort_values(["episode", "action_dim", "start_frame"])

result.to_csv("results/zero_transition_details.csv", index=False)

print("\n=== SUSPICIOUS ZERO TRANSITIONS ===")
print(result.to_string(index=False))
print("\nSaved: results/zero_transition_details.csv")
