import pandas as pd
import numpy as np

path = "dataset/data/chunk-000/file-000.parquet"
df = pd.read_parquet(path)

results = []

for episode_id, episode in df.groupby("episode_index", sort=True):
    actions = np.stack(episode["action"].to_numpy())

    for joint in range(actions.shape[1]):
        values = actions[:, joint]
        finite = np.isfinite(values)

        results.append({
            "episode": episode_id,
            "action_dim": joint,
            "frames": len(values),
            "min": np.min(values[finite]) if finite.any() else np.nan,
            "max": np.max(values[finite]) if finite.any() else np.nan,
            "std": np.std(values[finite]) if finite.any() else np.nan,
            "zero_pct": np.mean(values == 0) * 100,
            "nonfinite_frames": int((~finite).sum()),
            "constant": bool(
                finite.all() and
                (np.max(values) - np.min(values) < 1e-6)
            ),
        })

result = pd.DataFrame(results)
result.to_csv("results/action_statistics.csv", index=False)

print("Episodes analyzed:", result["episode"].nunique())
print("Frames analyzed:", len(df))

print("\n=== CONSTANT ACTION DIMENSIONS ===")
summary = (
    result.groupby("action_dim")
    .agg(
        constant_episodes=("constant", "sum"),
        average_zero_pct=("zero_pct", "mean"),
        affected_nonfinite_frames=("nonfinite_frames", "sum"),
    )
)

print(summary.to_string())

print("\nSaved results/action_statistics.csv")
