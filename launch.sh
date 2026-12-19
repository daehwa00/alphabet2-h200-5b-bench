#!/bin/bash
set -euo pipefail
export TRITON_CACHE_DIR=/tmp/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache
export XDG_CACHE_HOME=/tmp/xdg_cache HF_HOME=/tmp/hf_cache HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_ETAG_TIMEOUT=60
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=2 RAYON_NUM_THREADS=12 PYTHONDONTWRITEBYTECODE=1
mkdir -p /app/output /tmp/fw_cache
df -h /app/output /tmp
python3 -m pip install --disable-pip-version-check -q --no-cache-dir 'huggingface_hub>=0.34,<2' tokenizers==0.22.2 pyarrow requests
# Isolate the SM90 kernel compiler used in the original validation.
python3 -m pip install --disable-pip-version-check --target /tmp/kernel_compiler --no-deps --no-cache-dir -q triton==3.5.0
export PYTHONPATH="/tmp/kernel_compiler:${PYTHONPATH:-}"
exec python3 -u run.py
