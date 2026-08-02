#!/usr/bin/env bash
# One sweep worker pinned to one GPU.
#   usage: classifiers/grid/run_shard.sh <shard> [num_shards] [out_root] [gpu] [threads]
#
# The models are tiny: a worker sits at ~1.1 CPU cores and ~0.5 GB of GPU memory
# with the card at 2-3% utilisation, so throughput is bounded by how many Python
# processes are running, not by the GPU. Oversubscribing the cards (several
# shards per GPU) is the way to use the box; keep total threads near the 16 cores.
set -euo pipefail

SHARD="${1:?usage: run_shard.sh <shard> [num_shards] [out_root] [gpu] [threads]}"
NUM_SHARDS="${2:-4}"
OUT_ROOT="${3:-outputs/grid}"
GPU="${4:-$((SHARD % 4))}"
THREADS="${5:-1}"

cd "$(dirname "$0")/../.."

export CUDA_VISIBLE_DEVICES="${GPU}"
export OMP_NUM_THREADS="${THREADS}"
export MKL_NUM_THREADS="${THREADS}"
export TOKENIZERS_PARALLELISM=false

exec uv run --python 3.10 python -m classifiers.grid.sweep \
  --shard "${SHARD}" \
  --num-shards "${NUM_SHARDS}" \
  --out-root "${OUT_ROOT}" \
  --device cuda
