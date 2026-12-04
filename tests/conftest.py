import os

# CPU test runs: force fp32 so reductions/losses are deterministic and
# directly comparable. Must be set before anything imports nanochat.common.
os.environ.setdefault("NANOCHAT_DTYPE", "float32")
