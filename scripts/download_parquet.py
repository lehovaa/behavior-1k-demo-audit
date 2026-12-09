from huggingface_hub import hf_hub_download
from pathlib import Path
import time

repo = "behavior-1k/2026-challenge-demos"
root = Path("dataset")

with open("results/parquet_download_list.txt") as f:
    files = [line.strip() for line in f if line.strip()]

print(f"Total files required: {len(files)}", flush=True)

failed = []

for i, filename in enumerate(files, 1):
    target = root / filename

    if target.exists():
        print(f"[{i}/{len(files)}] Already exists: {filename}", flush=True)
        continue

    for attempt in range(3):
        try:
            hf_hub_download(
                repo_id=repo,
                repo_type="dataset",
                filename=filename,
                local_dir=str(root),
            )
            print(f"[{i}/{len(files)}] Downloaded: {filename}", flush=True)
            break
        except Exception as e:
            print(f"Attempt {attempt+1} failed: {e}", flush=True)
            time.sleep(10)
    else:
        failed.append(filename)

Path("results/failed_downloads.txt").write_text(
    "\n".join(failed)
)

print(f"\nFinished. Failed files: {len(failed)}", flush=True)
