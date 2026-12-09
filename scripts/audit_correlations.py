from pathlib import Path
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
        path, columns=["episode_index", "action"]
    )

    ids = set(group["episode_index"].astype(int))
    df = df[df["episode_index"].isin(ids)]

    for episode_id, episode in df.groupby("episode_index"):
        actions = np.stack(episode["action"].to_numpy())

        # Test both action values and frame-to-frame changes
        for analysis, values in [
            ("position", actions),
            ("movement", np.diff(actions, axis=0))
        ]:
            for i in range(23):
                for j in range(i + 1, 23):
                    a = values[:, i]
                    b = values[:, j]

                    if np.std(a) < 1e-6 or np.std(b) < 1e-6:
                        continue

                    corr = np.corrcoef(a, b)[0, 1]

                    if np.isfinite(corr) and abs(corr) >= 0.95:
                        records.append({
                            "episode": int(episode_id),
                            "type": analysis,
                            "dim_a": i,
                            "dim_b": j,
                            "correlation": corr
                        })

result = pd.DataFrame(
    records,
    columns=["episode", "type", "dim_a", "dim_b", "correlation"]
)

result.to_csv(
    "results/action_correlations.csv", index=False
)

print("=== STRONGLY CORRELATED ACTION PAIRS ===")

if result.empty:
    print("No correlations above threshold.")
else:
    summary = (
        result.groupby(["type", "dim_a", "dim_b"])
        .agg(
            affected_episodes=("episode", "nunique"),
            mean_correlation=("correlation", "mean")
        )
        .reset_index()
        .sort_values("affected_episodes", ascending=False)
    )

    print(summary.head(20).to_string(index=False))

print("\nSaved results/action_correlations.csv")
