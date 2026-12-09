import pandas as pd

df = pd.read_csv("results/selected_episodes.csv")

# Unique Parquet files containing our 600 episodes
files = (
    df[["data/chunk_index", "data/file_index"]]
    .drop_duplicates()
    .sort_values(["data/chunk_index", "data/file_index"])
)

paths = [
    f"data/chunk-{int(row['data/chunk_index']):03d}/"
    f"file-{int(row['data/file_index']):03d}.parquet"
    for _, row in files.iterrows()
]

with open("results/parquet_download_list.txt", "w") as f:
    f.write("\n".join(paths) + "\n")

print("Selected episodes:", len(df))
print("Unique Parquet files required:", len(paths))
print("Parquet files already downloaded: 1")

print("\nFirst 10 files:")
for path in paths[:10]:
    print(path)

print("\nSaved: results/parquet_download_list.txt")
