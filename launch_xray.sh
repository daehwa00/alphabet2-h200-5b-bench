#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
if ! test -f /app/output/s6_k0v0/weights_5B.pt || ! test -f /app/output/llama_45m/weights_5B.pt; then
    exec python3 -u xray_5b.py --missing
fi
export TRITON_CACHE_DIR=/tmp/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache
export XDG_CACHE_HOME=/tmp/xdg_cache HF_HOME=/tmp/hf_cache HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_ETAG_TIMEOUT=60
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=2 RAYON_NUM_THREADS=12
mkdir -p /tmp/fw_cache
python3 -m pip install --disable-pip-version-check -q --no-cache-dir 'huggingface_hub>=0.34,<2' tokenizers==0.22.2 pyarrow requests
python3 -m pip install --disable-pip-version-check --target /tmp/kernel_compiler --no-deps --no-cache-dir -q triton==3.5.0
export PYTHONPATH="/tmp/kernel_compiler:${PYTHONPATH:-}"
exec python3 -u xray_5b.py
