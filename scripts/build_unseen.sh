#!/bin/bash
# Build the 12-metric dataset for three tasks the classifiers never saw.
set -e
cd /home/daniil/projects/airi_summer_2026/muvla_chunk_action
mkdir -p ~/.quarterdeck-jobs
uv run --python 3.10 python -m classifiers.extract_features \
  --traces-root /home/daniil/projects/airi_summer_2026/muvla-lab/traces_auto \
  --tasks RememberColor3-VLA-v0 FindImposterColor5-VLA-v0 ShellGameTouch-VLA-v0 \
  --output-dir outputs/zeroshot/datasets/unseen3
