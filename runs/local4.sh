#!/bin/bash

# nanochat speedrun adapted to a single consumer box:
#   3x RTX 3090 + 1x RTX 4090 (24GB each), PCIe only, no NVLink, no P2P,
#   power-capped, and the 4090 also drives the Wayland desktop.
#
# Differences vs runs/speedrun.sh (8xH100):
#   - NPROC=4 and a ~21x smaller compute budget -> smaller depth by default
#   - no --fp8 (fp8 tensor cores are sm89+/Hopper; the 3090s are sm86)
#   - --window-pattern L (FA3 is Hopper-only; the SDPA fallback has no native
#     sliding window and falls back to an explicit T x T mask, which is slower
#     than simply doing full attention)
#   - NCCL pinned to SHM/PCIe (peer access is not available on this IOMMU setup)
#
# Usage:
#   SMOKE=1 bash runs/local4.sh      # data + tokenizer + ~2min sanity run on 4 GPUs
#   bash runs/local4.sh              # d12 first model (~2-3h)
#   DEPTH=16 bash runs/local4.sh     # ~9-12h
#   DEPTH=20 SKIP_SETUP=1 bash runs/local4.sh
set -euo pipefail
cd "$(dirname "$0")/.."

DEPTH="${DEPTH:-12}"
NPROC="${NPROC:-4}"
DEVICE_BATCH_SIZE="${DEVICE_BATCH_SIZE:-16}"
PARAM_DATA_RATIO="${PARAM_DATA_RATIO:-8}"   # 8 = slightly undertrained (speedrun setting), 12 = Chinchilla-ish
SHARDS="${SHARDS:-64}"                       # ~6.5GB of ClimbMix: covers d12-d20 without repeating epochs
WANDB_RUN="${WANDB_RUN:-dummy}"

export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# No peer access between any pair of these cards (IOMMU "Translated", two PHB groups).
# Without this NCCL probes P2P, fails at warmup and/or hangs.
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
mkdir -p "$NANOCHAT_BASE_DIR"

# -----------------------------------------------------------------------------
# Python venv setup with uv
if [ "${SKIP_SETUP:-0}" != "1" ]; then
    command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    # let uv pick the interpreter from requires-python (>=3.10): the system 3.14 has
    # no torch 2.9.1 / cu128 wheels, uv provisions a managed CPython instead
    [ -d ".venv" ] || uv venv
    uv sync --extra gpu
    source .venv/bin/activate
else
    source .venv/bin/activate
fi

# -----------------------------------------------------------------------------
# Tokenizer + pretraining data (shared by the smoke run and the real run)
TOK_DIR="$NANOCHAT_BASE_DIR/tokenizer"
DATA_DIR="$NANOCHAT_BASE_DIR/base_data_climbmix"
n_shards=$(ls "$DATA_DIR" 2>/dev/null | wc -l)

if [ ! -d "$TOK_DIR" ]; then
    python -m nanochat.dataset -n 8
    python -m scripts.tok_train
    python -m scripts.tok_eval
else
    echo "Tokenizer already present, skipping tokenizer stage."
fi

# Top up the pretraining shards in the background; the loader only needs what is on disk.
DL_PID=""
if [ "$n_shards" -le "$SHARDS" ]; then
    echo "Fetching $SHARDS data shards ($n_shards present)..."
    python -m nanochat.dataset -n "$SHARDS" &
    DL_PID=$!
fi

# -----------------------------------------------------------------------------
# Smoke run: proves DDP over PCIe + chunked loss + compile work on this hardware
if [ "${SMOKE:-0}" = "1" ]; then
    echo "=== SMOKE RUN (depth 4, 30 steps) ==="
    torchrun --standalone --nproc_per_node="$NPROC" -m scripts.base_train -- \
        --depth=4 --max-seq-len=512 --device-batch-size=4 --total-batch-size=16384 \
        --num-iterations=30 --eval-every=10 --eval-tokens=32768 \
        --core-metric-every=-1 --sample-every=-1 --warmup-steps=5 \
        --window-pattern=L --run=dummy --model-tag=smoke
    echo "=== SMOKE OK ==="
    exit 0
fi

# -----------------------------------------------------------------------------
# Base model (pretraining)
if [ -n "$DL_PID" ]; then
    echo "Waiting for dataset download to complete..."
    wait "$DL_PID"
fi

# 24GB per card: keep the per-device batch modest and let grad accumulation
# reach the auto-computed total batch size.
if [ "$DEPTH" -ge 20 ]; then
    DEVICE_BATCH_SIZE_ARG="--device-batch-size=8"
else
    DEVICE_BATCH_SIZE_ARG="--device-batch-size=$DEVICE_BATCH_SIZE"
fi

echo "=== Pretraining d${DEPTH} on ${NPROC} GPUs ==="
time torchrun --standalone --nproc_per_node="$NPROC" -m scripts.base_train -- \
    --depth="$DEPTH" \
    --window-pattern=L \
    --target-param-data-ratio="$PARAM_DATA_RATIO" \
    "$DEVICE_BATCH_SIZE_ARG" \
    --eval-every=250 \
    --eval-tokens=20971520 \
    --core-metric-every=2000 \
    --core-metric-max-per-task=200 \
    --sample-every=2000 \
    --save-every=500 \
    --run="$WANDB_RUN" \
    --model-tag="d${DEPTH}"

# -----------------------------------------------------------------------------
# Evaluate: CORE metric, BPB, samples
torchrun --standalone --nproc_per_node="$NPROC" -m scripts.base_eval -- \
    --device-batch-size="$DEVICE_BATCH_SIZE" \
    --max-per-task=200

# -----------------------------------------------------------------------------
# SFT: teach the model conversation special tokens, tool use, multiple choice
torchrun --standalone --nproc_per_node="$NPROC" -m scripts.chat_sft -- --run="$WANDB_RUN"
torchrun --standalone --nproc_per_node="$NPROC" -m scripts.chat_eval -- -i sft -b 4

# Chat with the model over CLI (leave out -p to chat interactively)
python -m scripts.chat_cli -p "Why is the sky blue?"
