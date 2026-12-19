# H200 matched language model comparison

Two tied-embedding models train sequentially on identical 64 × 2048 FineWeb-Edu batches. S6 uses the SM90 mixed-precision WY kernels and a fullgraph compiled block. LLaMA uses document-wise causal FlashAttention and document-relative RoPE. Both use BF16 autocast, FP32 parameters, fused AdamW, and chunked linear cross entropy.

Run `python test_cpu.py` with PyTorch, NumPy and tokenizers installed. For H200, use `bash launch.sh` with RUN_ID, HUB (a first-claim telemetry service), START (Unix seconds), and LIMIT (seconds). The preflight run ID is a2-5b-pre. It requires a separate positive a2-5b-probe stop signal. Production accepts S6_BATCH and LLAMA_BATCH (32 or 64), PEAK and BILLIONS from the preflight decision.

The bundled 32,768-token tokenizer was trained on FineWeb-Edu. The last sorted sample-10BT shard is held out. Training parquet files are deleted after use and packed batches are cached in ephemeral storage for verified replay. Evaluation uses pinned public sources and FP32 scoring. The ten named datasets contribute 206,216 sequences. An additional 1,200 synthetic retrieval probes use held-out background text from this run. No training or benchmark text is bundled.
