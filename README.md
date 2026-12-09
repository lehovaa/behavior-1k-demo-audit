# BEHAVIOR-1K 2026 Challenge Demonstration Audit

This repository contains scripts and results from a data-quality audit of the official BEHAVIOR-1K 2026 Challenge demonstrations.

## Dataset

Source: https://huggingface.co/datasets/behavior-1k/2026-challenge-demos

- 600 episodes sampled across 100 tasks (6 per task)
- 6,315,290 frames
- 23 action dimensions

## Main Findings

- Action dimension 6 remained zero across all sampled frames.
- Action dimensions 3 and 4 exhibited strong inverse coupling.
- Nine potentially unusual zero sequences were identified across six episodes; no confirmed corruption was established.
- No frame-index or timestamp anomalies were detected in the 600 analyzed episodes.
- All 15 sampled RGB video files passed metadata validation.
- All six manually reviewed demonstrations matched their task instructions.

## Repository Structure

- `scripts/` — Python scripts used for the audit
- `results/` — CSV results and analysis summaries

## Limitations

Video validation and task-prompt reviews were sample-based. The identified action patterns are not necessarily dataset defects, and their effects on policy training have not been experimentally established.
