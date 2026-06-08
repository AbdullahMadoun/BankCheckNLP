#!/usr/bin/env bash
# Remote-side Part B trainer.
#   1. Download patches.zip from Google Drive (set GDRIVE_FILE_ID below or in env)
#   2. Unzip into dataset/patches/
#   3. Run scripts/train_partb.py
set -euo pipefail
cd /workspace/NLP_Project

GDRIVE_FILE_ID="${GDRIVE_FILE_ID:-1yx68H_YvLLTwv3Ipx8jeP2-iakRd9vbe}"
EPOCHS="${EPOCHS:-50}"
BATCH="${BATCH:-64}"
LR="${LR:-1e-3}"
RUN_NAME="${RUN_NAME:-partb_crnn_v1}"

if [[ ! -f dataset/patches/manifest.json ]]; then
    echo "[partb] downloading patches.zip from gdrive ($GDRIVE_FILE_ID)..."
    pip install --quiet gdown
    rm -f patches.zip
    gdown --quiet "$GDRIVE_FILE_ID" -O patches.zip
    DATA_SHA=$(sha256sum patches.zip | cut -d' ' -f1)
    echo "[partb] patches.zip sha256 = $DATA_SHA"
    # Append data hash to provenance file written by the launcher.
    if [[ -f "runs/$RUN_NAME/CODE_STATE.json" ]]; then
        python3 -c "
import json, pathlib
p = pathlib.Path('runs/$RUN_NAME/CODE_STATE.json')
d = json.loads(p.read_text())
d['patches_zip_sha256'] = '$DATA_SHA'
p.write_text(json.dumps(d, indent=2))
"
    fi
    unzip -q -o patches.zip
    ls -lh dataset/patches/manifest.json
    du -sh dataset/patches/courtesy dataset/patches/legal
fi

python3 -c "import torch; print(f'torch={torch.__version__} cuda={torch.cuda.is_available()} dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"

mkdir -p runs
python3 scripts/train_partb.py \
    --epochs "$EPOCHS" \
    --batch  "$BATCH" \
    --lr     "$LR" \
    --workers 8 \
    --out    "runs/$RUN_NAME"

echo "[partb] running val + test eval on best.pt..."
python3 scripts/eval_partb.py --checkpoint "runs/$RUN_NAME/best.pt" --split val
python3 scripts/eval_partb.py --checkpoint "runs/$RUN_NAME/best.pt" --split test
echo "[partb] done."
