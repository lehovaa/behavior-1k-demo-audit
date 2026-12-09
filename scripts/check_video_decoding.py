from pathlib import Path
import subprocess
import pandas as pd

manifest = [
    line.strip()
    for line in Path("results/video_remaining_list.txt").read_text().splitlines()
    if line.strip()
]

output = Path("results/video_decoding_audit.csv")

if output.exists():
    records = pd.read_csv(output).to_dict("records")
else:
    records = []

completed = {
    r["video"] for r in records
    if str(r["decode_passed"]).lower() == "true"
}

for i, video in enumerate(manifest, 1):
    if video in completed:
        print(f"[{i}/{len(manifest)}] SKIP (already passed): {video}", flush=True)
        continue

    path = Path("dataset") / video

    command = [
        "ffmpeg", "-hide_banner",
        "-loglevel", "error",
        "-xerror",
        "-i", str(path),
        "-vf", "fps=1",
        "-f", "null", "-"
    ]

    result = subprocess.run(
        command, capture_output=True, text=True
    )

    records = [r for r in records if r["video"] != video]
    records.append({
        "video": video,
        "decode_passed": result.returncode == 0,
        "error": result.stderr[:1000]
    })

    # Save after every video, not only at the end.
    pd.DataFrame(records).to_csv(output, index=False)

    print(
        f"[{i}/{len(manifest)}] "
        f"{'PASS' if result.returncode == 0 else 'FAIL'}: {video}",
        flush=True
    )

df = pd.DataFrame(records)

print("\n=== DECODING SUMMARY ===")
print("Videos tested:", len(df))
print("Passed:", int(df["decode_passed"].astype(str).str.lower().eq("true").sum()))
print("Failed:", int(df["decode_passed"].astype(str).str.lower().eq("false").sum()))
print("\nSaved:", output)
