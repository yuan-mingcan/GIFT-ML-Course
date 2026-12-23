#!/usr/bin/env bash
# Single GPU version of ylnxxts/GIFT scripts/eval/eval_qwen2_5_vl.sh.
set -euo pipefail
cd "$(dirname "$0")"
rev=474c7fa9d2cdb4393a1e8683d0783cdb94e73fcd
if [[ ! -d upstream ]]; then git clone --depth 1 https://github.com/ylnxxts/GIFT.git upstream; fi
if [[ $(git -C upstream rev-parse HEAD) != "$rev" ]]; then
    git -C upstream fetch --depth 1 origin "$rev"
    git -C upstream checkout --detach "$rev"
fi
if [[ ${1:-} == setup ]]; then
    # Preserve user-installed CUDA-compatible torch, torchvision, torchaudio.
    python -c 'import torch, torchvision; assert torch.cuda.is_available()'
    grep -Ev '^(torch|torchvision|torchaudio|sympy|packaging|pydantic|httpx)==|^qwen_vl_utils' upstream/requirements.txt > upstream/course.txt
    python -m pip install -r upstream/course.txt 'qwen-vl-utils==0.0.11'
    exit 0
fi
export PYTHONPATH="$PWD/upstream:$PWD/upstream/lmms-eval:$PWD:${PYTHONPATH:-}"
export GIFT_SIGLIP_PATH="${SIGLIP_PATH:-google/siglip-so400m-patch14-384}"
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}
K=${K:-8}
args=()
if [[ -n ${LIMIT:-} ]]; then args+=(--limit "$LIMIT"); fi
for method in uniform GIFT numpy time; do
    pool=128
    selector=GIFT
    if [[ $method == uniform ]]; then pool=$K; selector=uniform; fi
    output="$PWD/logs/videomme_${K}_${LIMIT:-full}/$method"
    mkdir -p "$output"
    python launch.py "$method" --model qwen2_5_vl \
        --model_args "pretrained=$MODEL_PATH,max_num_frames=$pool,frame_selector_name=$selector,select_frame_num=$K" \
        --tasks videomme --batch_size 1 --log_samples --output_path "$output" "${args[@]}" 2>&1 | tee "$output/run.log"
done
