# Running nanochat on this box (3x 3090 + 1x 4090)

Fork: `leohash/nanochat` (upstream `karpathy/nanochat`), branch `hw/4gpu-consumer`.
Everything below is the delta from the reference 8xH100 speedrun.

## Hardware

| | |
|---|---|
| GPUs | 3x RTX 3090 (sm86, 24GB) + 1x RTX 4090 (sm89, 24GB) |
| Interconnect | PCIe only. **No P2P between any pair**, no NVLink (IOMMU "Translated", 2 PHB groups) |
| Power | capped via `gpu-power-cap.timer`: 315W on the 4090, 245W on the 3090s (~70%) |
| Host | TR 2950X, 62GB RAM; the 4090 also drives the Wayland desktop |
| Aggregate bf16 peak | 3x71 + 165 = **378 TFLOPS** (vs 7.9 PFLOPS for 8xH100) |

That is a ~21x smaller compute budget, so the whole plan is about *which depth* to train, not about matching the leaderboard.

## What was changed and why

### `nanochat/gpt.py` — chunked lm_head + cross entropy
The reference path materializes the logits as fp32 `(B*T, vocab)`; at `device-batch-size=16`, `T=2048`, `vocab=32768` that is **4.3GB**, plus the `tanh` output, plus the CE temporaries — the first thing to OOM on a 24GB card. Loss is now computed over row chunks (`self.loss_chunk`, default ~128MB of logits, `NANOCHAT_LOSS_CHUNK` to override), with the unembedding weight cast to bf16 once and shared. The math is identical: `mean` is computed as `sum(chunk sums) / count(non-ignored)`. The `loss_reduction='none'` path (bpb eval, RL) is untouched.

### `scripts/base_train.py` — MFU and fp8 guards
- MFU was computed as `flops_sec / (peak_of_gpu0 * world_size)`. With mixed cards that is simply wrong; it now sums the real per-device peaks.
- `--fp8` on an sm86 card would crash deep inside `torch._scaled_mm`; it now warns and disables itself instead.

### `runs/local4.sh` — the run script
- `NPROC=4`, no `--fp8`, `--window-pattern L`.
- `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` (no peer access on this box; NCCL otherwise probes P2P, fails and can hang).
- Ladder by `DEPTH`, `SMOKE=1` for a 2-minute sanity run.

## Why `--window-pattern L`

`nanochat/flash_attention.py` only loads FA3 on Hopper (sm90); everything else falls back to PyTorch SDPA. The SDPA fallback *can* do sliding windows, but through an explicit `T x T` boolean mask, which throws away the flash/mem-efficient kernels. At `T=2048` full attention costs only ~30% of a layer's FLOPs, so paying for a masked non-flash kernel to save a fraction of that is a net loss. Full attention + flash SDPA is the faster configuration here. (Revisit with `flex_attention` + block masks if we ever want the window back.)

## The ladder

Params = `12 * depth * (64*depth)^2 + 32768 * 64*depth` (transformer matrices + lm_head, the scaling-law count).

| depth | dim | params | tokens @ ratio 8 | est. wall clock |
|---|---|---|---|---|
| d12 | 768 | 110M | 0.88B | ~2-3h |
| d16 | 1024 | 235M | 1.9B | ~9-12h |
| d20 | 1280 | 435M | 3.5B | ~1.5 days |
| d24 | 1536 | 730M | 5.8B | ~3 days (speedrun config) |

Estimates assume ~30% MFU on the 3090s, which are the bottleneck: DDP makes every rank wait for the slowest card, so the 4090 mostly idles and effective throughput ≈ 4x a 3090.

`d12` is the "does it work and does it talk" model. `d16` is the first one worth calling a model. Do not start at d24.

## Data

`SHARDS=64` ≈ 6.5GB of ClimbMix (~4B tokens) — enough for d12/d16 without repeating epochs, and for d20 at ~0.9 epoch. The tokenizer is trained on the default 2B chars.

## Known caveats

### NVML is broken until the next reboot (blocker for multi-GPU)

The running kernel is `7.3.6-arch1-1` with the `nvidia` module loaded from **620.73.04**, but userland was upgraded to **620.85.02** on 04-dec (dkms only built it for `7.3.6-arch1-2`). Consequences:

- `nvidia-smi` fails: `Failed to initialize NVML: Driver/library version mismatch`.
- Single-GPU CUDA still works (`torch` + cuBLAS + `torch.compile` are fine).
- **NCCL hard-fails**: `nvmlInit_v2() failed: Driver/library version mismatch` in `init_process_group`, so every `torchrun` with `nproc_per_node > 1` dies at startup.

Reboot into `7.3.6-arch1-2` and the 620.85.02 module matches userland.

Validated so far (no reboot needed): the whole pipeline on **one** GPU — `depth 4`, chunked loss, bf16, `torch.compile`, dataloader, bpb eval — loss 10.37 -> 10.71 over 20 steps, bpb 3.37 -> 3.18, peak 745MiB.

### Other

- The 4090 (device 0) runs the desktop: expect kwin stutter during training and ~1-2GB of VRAM unavailable.
- If a step ever hangs in NCCL warmup, check that `NCCL_P2P_DISABLE` is actually set for **all** ranks (it is, via the script).
- Power cap: stop `gpu-power-cap.timer` only if we deliberately want a benchmark number, then restore it.
- The venv is CPython **3.10.22** (uv-provisioned): torch 2.9.1/cu128 has no cp314 wheels and the system python is 3.14.
