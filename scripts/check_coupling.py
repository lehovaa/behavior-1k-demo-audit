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

    df = pd.read_parquet(path, columns=["episode_index", "action"])
    ids = set(group["episode_index"].astype(int))
    df = df[df["episode_index"].isin(ids)]

    for episode_id, episode in df.groupby("episode_index"):
        actions = np.stack(episode["action"].to_numpy())
        x, y = actions[:, 3], actions[:, 4]

        if np.std(x) < 1e-6:
            records.append({
                "episode": episode_id,
                "frames": len(x),
                "slope": np.nan,
                "intercept": np.nan,
                "rmse": np.nan,
                "correlation": np.nan
            })
            continue

        slope, intercept = np.polyfit(x, y, 1)
        prediction = slope * x + intercept

        records.append({
            "episode": episode_id,
            "frames": len(x),
            "slope": slope,
            "intercept": intercept,
            "rmse": np.sqrt(np.mean((y - prediction)**2)),
            "correlation": (
                np.corrcoef(x, y)[0, 1]
                if np.std(y) >= 1e-6 else np.nan
            )
        })

result = pd.DataFrame(records)
result.to_csv("results/coupling_3_4.csv", index=False)

print("=== ACTION 3 AND 4 COUPLING ===")
print(result[["slope", "intercept", "rmse", "correlation"]].describe().to_string())

print("\nEpisodes with |correlation| < 0.95:")
print(result[result["correlation"].abs() < 0.95].to_string(index=False))

print("\nConstant or undefined-correlation episodes:")
print(result[result["correlation"].isna()].to_string(index=False))

print("\nSaved results/coupling_3_4.csv")
