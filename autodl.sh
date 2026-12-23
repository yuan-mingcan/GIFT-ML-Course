#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export GIFT_ROOT="${GIFT_ROOT:-/root/autodl-tmp/gift-data}"
mkdir -p "$GIFT_ROOT"/{tmp,logs}
export TMPDIR="$GIFT_ROOT/tmp" HF_HOME="$GIFT_ROOT/hf" PIP_CACHE_DIR="$GIFT_ROOT/pip"
export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=30 HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1
if [[ -n "${GIFT_HFD:-}" ]]; then
    export GIFT_HFD="$(realpath "$GIFT_HFD")"
    [[ -s "$GIFT_HFD" ]] || { echo "Missing hfd.sh"; exit 1; }
    export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
    export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
    command -v aria2c || command -v wget
fi
exec 9>"$GIFT_ROOT/job.lock"
flock -n 9 || { echo "已有 GIFT 任务在运行"; exit 1; }
exec > >(tee -a "$GIFT_ROOT/logs/run.log") 2>&1
trap 'echo "停止于第 $LINENO 行，请检查上方日志"' ERR
date -Is
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
df -h "$GIFT_ROOT"
python - <<'PY'
import sys, torch, torchvision
print(sys.version, torch.__version__, torchvision.__version__, torch.version.cuda)
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print("CUDA matmul:", (torch.ones(4,4,device="cuda") @ torch.ones(4,4,device="cuda"))[0,0].item())
PY
envdir="$GIFT_ROOT/venv312"
if [[ ! -x "$envdir/bin/python" ]]; then python -m venv --system-site-packages "$envdir"; fi
source "$envdir/bin/activate"
# Keep AutoDL's global pip configuration untouched. Try one HTTPS index at a time.
deps=('transformers==4.51.3' 'huggingface-hub>=0.30.2,<1' 'accelerate>=1.6,<2' 'sentencepiece>=0.2' 'pyarrow>=16' 'av>=14' 'protobuf>=4' 'numpy>=1.26,<2.3')
install_deps() (
    export PIP_CONFIG_FILE=/dev/null
    unset PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_NO_INDEX PIP_TRUSTED_HOST PIP_FIND_LINKS
    for index in https://pypi.tuna.tsinghua.edu.cn/simple https://mirrors.aliyun.com/pypi/simple https://pypi.org/simple; do
        echo "Installing dependencies from $index"
        if python -m pip install --disable-pip-version-check --retries 1 --timeout 25 \
            --index-url "$index" "${deps[@]}"; then
            return 0
        fi
        echo "Installation failed via $index"
    done
    echo "所有 HTTPS 源安装失败，请检查上方 pip 日志"
    return 1
)
install_deps
python -m unittest -v
python -c 'from transformers import Qwen2_5_VLForConditionalGeneration, SiglipModel, SiglipProcessor'
rev=474c7fa9d2cdb4393a1e8683d0783cdb94e73fcd
src="$GIFT_ROOT/official-$rev"
mkdir -p "$src"
for name in irreplaceability siglip; do
    if [[ "$name" == siglip ]]; then sha=6859d14f42906a223604c66d4b2e93cd56175adf; else sha=079c2516252b04886d72fcfda803f6e608149ed7; fi
    file="$src/$name.py"
    if [[ ! -f "$file" ]] || [[ $(git hash-object "$file") != "$sha" ]]; then
        curl -fsSL --retry 3 -o "$file.tmp" "https://raw.githubusercontent.com/ylnxxts/GIFT/$rev/gift/$name.py"
        [[ $(git hash-object "$file.tmp") == "$sha" ]] || { echo "上游文件校验失败"; exit 1; }
        mv "$file.tmp" "$file"
    fi
done
export PYTHONPATH="$src"
python video_eval.py "$@"
