from pathlib import Path
from huggingface_hub import hf_hub_download

repo = "behavior-1k/2026-challenge-demos"
root = Path("dataset")

paths = [
    line.strip()
    for line in Path("results/video_sample_list.txt").read_text().splitlines()
    if line.strip()
]

failed = []

for i, filename in enumerate(paths, 1):
    target = root / filename

    if target.exists() and target.stat().st_size > 0:
        print(f"[{i}/{len(paths)}] Already downloaded: {filename}", flush=True)
        continue

    try:
        hf_hub_download(
            repo_id=repo,
            repo_type="dataset",
            filename=filename,
            local_dir=str(root),
        )
        print(f"[{i}/{len(paths)}] Downloaded: {filename}", flush=True)
    except Exception as e:
        print(f"[{i}/{len(paths)}] FAILED: {filename}: {e}", flush=True)
        failed.append(filename)

Path("results/failed_video_downloads.txt").write_text(
    "\n".join(failed) + ("\n" if failed else "")
)

print(f"\nCompleted. Failed downloads: {len(failed)}", flush=True)
