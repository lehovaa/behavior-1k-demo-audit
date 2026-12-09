from pathlib import Path
import pandas as pd
import numpy as np
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None)
args = parser.parse_args()

selected = pd.read_csv("results/selected_episodes.csv")
output_dir = Path("results/action_audit_parts")
output_dir.mkdir(parents=True, exist_ok=True)

file_groups = selected.groupby(
    ["data/chunk_index", "data/file_index"]
)

total_files = len(file_groups)
processed = 0

for (chunk, file_idx), episodes in file_groups:

    chunk = int(chunk)
    file_idx = int(file_idx)

    filename = (
        f"data/chunk-{chunk:03d}/"
        f"file-{file_idx:03d}.parquet"
    )

    output = output_dir / (
        f"chunk-{chunk:03d}_file-{file_idx:03d}.csv"
    )

    if output.exists():
        print(f"Skipping completed: {filename}", flush=True)
        continue

    path = Path("dataset") / filename

    df = pd.read_parquet(
        path,
        columns=["episode_index", "action", "frame_index", "timestamp"]
    )

    episode_ids = set(episodes["episode_index"].astype(int))
    df = df[df["episode_index"].isin(episode_ids)]

    results = []

    for episode_id, episode in df.groupby("episode_index"):
        episode_id = int(episode_id)

        expected = int(
            episodes.loc[
                episodes["episode_index"] == episode_id,
                "length"
            ].iloc[0]
        )

        actions = np.stack(episode["action"].to_numpy())

        for dim in range(actions.shape[1]):
            values = actions[:, dim]
            finite = np.isfinite(values)
            valid = values[finite]

            results.append({
                "episode": episode_id,
                "action_dim": dim,
                "frames": len(values),
                "expected_frames": expected,
                "frame_count_match": len(values) == expected,
                "min": valid.min() if len(valid) else np.nan,
                "max": valid.max() if len(valid) else np.nan,
                "std": valid.std() if len(valid) else np.nan,
                "zero_frames": int(np.sum(values == 0)),
                "nonfinite_frames": int(np.sum(~finite)),
                "constant": bool(
                    len(valid) == len(values)
                    and len(valid) > 0
                    and valid.max() - valid.min() < 1e-6
                ),
            })

    pd.DataFrame(results).to_csv(output, index=False)

    processed += 1

    print(
        f"[{processed}] {filename}: "
        f"{len(episodes)} selected episodes",
        flush=True
    )

print("Processing complete!", flush=True)
