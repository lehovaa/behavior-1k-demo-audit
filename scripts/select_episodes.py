from pathlib import Path
import pandas as pd

metadata_files = sorted(
    Path("dataset/meta/episodes").glob("chunk-*/*.parquet")
)

metadata = pd.concat(
    [pd.read_parquet(p) for p in metadata_files],
    ignore_index=True
)

print("Total metadata files:", len(metadata_files))
print("Total episodes:", len(metadata))
print("Total tasks:", metadata["task_index"].nunique())

# Select up to 6 episodes per task, reproducibly.
selected = (
    metadata.groupby("task_index", group_keys=False)
    .sample(n=6, random_state=42)
    .sort_values(["task_index", "episode_index"])
)

selected.to_csv("results/selected_episodes.csv", index=False)

print("\nSelected episodes:", len(selected))
print("Tasks represented:", selected["task_index"].nunique())
print("Total frames selected:", selected["length"].sum())

print("\nEpisodes per task:")
print(selected.groupby("task_index").size().value_counts())

print("\nSaved: results/selected_episodes.csv")
