#!/usr/bin/env bash
# Remote runner for the KHATT-pretrain + legal-finetune pipeline.
#   Phase 1: char-level CRNN pretrained on KHATT lines (Teklia/KHATT_v1.0)
#   Phase 2: warm-start, fine-tune on legal crops with focal CTC
set -euo pipefail
cd /workspace/NLP_Project

GDRIVE_FILE_ID="${GDRIVE_FILE_ID:-1yx68H_YvLLTwv3Ipx8jeP2-iakRd9vbe}"
RUN_NAME="${RUN_NAME:-partc_v3}"

# Phase 1 (KHATT pretrain)
P1_EPOCHS="${P1_EPOCHS:-60}"
P1_LR="${P1_LR:-1e-3}"
P1_BATCH="${P1_BATCH:-24}"

# Phase 2 (legal fine-tune)
P2_EPOCHS="${P2_EPOCHS:-80}"
P2_LR="${P2_LR:-3e-4}"
P2_BATCH="${P2_BATCH:-32}"
P2_N_SYNTH="${P2_N_SYNTH:-2000}"
GAMMA="${GAMMA:-1.0}"
BEAM_SIZE="${BEAM_SIZE:-8}"

# Always need legal data
if [[ ! -f dataset/patches/manifest.json ]]; then
    echo "[partc_v3] downloading patches.zip from gdrive..."
    python3 -m pip install --quiet gdown
    rm -f patches.zip
    gdown --quiet "$GDRIVE_FILE_ID" -O patches.zip
    DATA_SHA=$(sha256sum patches.zip | cut -d' ' -f1)
    echo "[partc_v3] patches.zip sha256 = $DATA_SHA"
    if [[ -f "runs/$RUN_NAME/CODE_STATE.json" ]]; then
        python3 -c "
import json, pathlib
p = pathlib.Path('runs/$RUN_NAME/CODE_STATE.json')
d = json.loads(p.read_text())
d['patches_zip_sha256'] = '$DATA_SHA'
p.write_text(json.dumps(d, indent=2))"
    fi
    unzip -q -o patches.zip
    du -sh dataset/patches/legal
fi

python3 -m pip install --quiet 'numpy<2' 'Pillow>=10' tensorboard \
    arabic-reshaper python-bidi datasets

python3 -c "import torch; print(f'torch={torch.__version__} cuda={torch.cuda.is_available()} dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"

mkdir -p runs

echo "================================================================"
echo "Phase 1 — KHATT char-level CRNN pretrain ($P1_EPOCHS ep, lr=$P1_LR)"
echo "================================================================"
python3 scripts/pretrain_khatt.py \
    --epochs "$P1_EPOCHS" \
    --batch  "$P1_BATCH" \
    --lr     "$P1_LR" \
    --workers 8 \
    --out    "runs/$RUN_NAME/khatt_pretrain"

echo "================================================================"
echo "Phase 2 — legal fine-tune from KHATT best.pt ($P2_EPOCHS ep, lr=$P2_LR, gamma=$GAMMA)"
echo "================================================================"
python3 scripts/finetune_legal.py \
    --init-from "runs/$RUN_NAME/khatt_pretrain/best.pt" \
    --epochs "$P2_EPOCHS" \
    --batch  "$P2_BATCH" \
    --lr     "$P2_LR" \
    --workers 8 \
    --n-synth "$P2_N_SYNTH" \
    --gamma "$GAMMA" \
    --beam-size "$BEAM_SIZE" \
    --out    "runs/$RUN_NAME/legal_finetune"

# Promote final best.pt for convenience
cp "runs/$RUN_NAME/legal_finetune/best.pt" "runs/$RUN_NAME/best.pt"
echo "[partc_v3] done."
