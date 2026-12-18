#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
STAGE="${1:-setup}"

GPU_INFO=$(python3 -c 'import torch; assert torch.cuda.is_available(), "NO GPU"; p=torch.cuda.get_device_properties(0); print(f"{p.name}|{p.total_memory/1e9:.1f}")')
GPU_NAME="${GPU_INFO%|*}"
VRAM_GB="${GPU_INFO#*|}"
SAC_MODE=$(python3 -c "import torch; print('mm_only' if torch.cuda.get_device_properties(0).total_memory >= 60e9 else 'block_wise')")
echo "=== [COLAB GPU] $GPU_NAME | ${VRAM_GB} GB VRAM | SAC_MODE=$SAC_MODE | STAGE=$STAGE ==="

if [ "$STAGE" = "setup" ] || [ "$STAGE" = "all" ]; then
  which uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  which ffmpeg >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq ffmpeg libgl1 libglib2.0-0)

  if [ ! -d /content/swm ]; then
    git clone -q https://github.com/naver-ai/seoul-world-model.git /content/swm
  fi
  python3 -m pip install -q --upgrade huggingface_hub opencv-python-headless pyproj lpips timm einops scipy pillow
  if [ ! -f /content/swm/checkpoints/model.pt ]; then
    python3 -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download("naver-ai/seoul-world-model", "model.pt", local_dir="/content/swm/checkpoints"))'
  fi

  cd /content/swm
  if [ ! -x /content/swm/.venv/bin/python3 ]; then
    uv sync --extra=cu128
  fi
  uv pip install --python /content/swm/.venv/bin/python3 -q bitsandbytes || true

  if [ ! -x /content/dinov3_venv/bin/python ]; then
    uv venv /content/dinov3_venv --python 3.11
    uv pip install --python /content/dinov3_venv/bin/python -q "transformers>=4.56" torch pillow numpy huggingface_hub
  fi
  echo "=== STAGE_SETUP_DONE ==="
fi

if [ "$STAGE" = "prep" ] || [ "$STAGE" = "all" ]; then
  cd /content
  python3 -u /content/prepare_boreas_v2_clean.py
  python3 -u /content/prepare_v3_proxies.py
  /content/dinov3_venv/bin/python -u /content/extract_dinov3_sat_bev.py \
    --bev-dir /content/cartoswm_v2_data/bev_clarity_raw \
    --out-dir /content/cartoswm_v2_data/bev_dinov3_sat
  /content/dinov3_venv/bin/python -u /content/extract_cf_dinov3.py
  echo "=== STAGE_PREP_DONE ==="
fi

if [ "$STAGE" = "opt_a" ] || [ "$STAGE" = "all" ]; then
  cd /content
  /content/swm/.venv/bin/python3 -u /content/train_v3_ab.py \
    --arch opt_a --run-name opt_a_ctrlnet \
    --ctrl-blocks 0,7,14,21 --steps 150 --grad-accum 2 \
    --ckpt-every 50 --log-every 10 --lr 1.0e-4 \
    --p-drop-i0 0.45 --p-drop-map 0.10 --s-text 7.0 --s-map 2.5 \
    --sac-mode "$SAC_MODE" --eval-n 2
  echo "=== STAGE_OPT_A_DONE ==="
fi

if [ "$STAGE" = "opt_b" ] || [ "$STAGE" = "all" ]; then
  cd /content
  /content/swm/.venv/bin/python3 -u /content/train_v3_ab.py \
    --arch opt_b --run-name opt_b_unproj_bev \
    --ctrl-blocks 0,7,14,21 --steps 150 --grad-accum 2 \
    --ckpt-every 50 --log-every 10 --lr 1.0e-4 \
    --p-drop-i0 0.45 --p-drop-map 0.10 --s-text 7.0 --s-map 2.5 \
    --sac-mode "$SAC_MODE" --eval-n 2
  echo "=== STAGE_OPT_B_DONE ==="
fi

if [ "$STAGE" = "pack" ] || [ "$STAGE" = "all" ]; then
  cd /content/cartoswm_v3_out
  zip -q -r /content/cartoswm_v3_ab_results.zip opt_a_ctrlnet/*.mp4 opt_b_unproj_bev/*.mp4
  ls -lh /content/cartoswm_v3_ab_results.zip
  echo "=== STAGE_PACK_DONE ==="
fi
