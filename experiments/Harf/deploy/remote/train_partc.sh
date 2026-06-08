#!/usr/bin/env bash
# Remote-side Part C trainer (char-level CRNN with CURRICULUM):
#   Phase 1 (synth-only):   pretrain backbone on rendered Arabic text
#   Phase 2 (real-only):    fine-tune from phase 1 weights on handwritten crops
# Set CURRICULUM=0 for the legacy single-phase real+synth flow.
set -euo pipefail
cd /workspace/NLP_Project

GDRIVE_FILE_ID="${GDRIVE_FILE_ID:-1yx68H_YvLLTwv3Ipx8jeP2-iakRd9vbe}"
RUN_NAME="${RUN_NAME:-partc_crnn_v3}"
CURRICULUM="${CURRICULUM:-1}"

# Phase 1 (synth-only pretrain)
P1_EPOCHS="${P1_EPOCHS:-80}"
P1_LR="${P1_LR:-1e-3}"
P1_N_SYNTH="${P1_N_SYNTH:-3000}"

# Phase 2 (real-only fine-tune)
P2_EPOCHS="${P2_EPOCHS:-80}"
P2_LR="${P2_LR:-3e-4}"        # lower LR — fine-tune

BATCH="${BATCH:-32}"

if [[ ! -f dataset/patches/manifest.json ]]; then
    echo "[partc] downloading patches.zip from gdrive..."
    python3 -m pip install --quiet gdown
    rm -f patches.zip
    gdown --quiet "$GDRIVE_FILE_ID" -O patches.zip
    DATA_SHA=$(sha256sum patches.zip | cut -d' ' -f1)
    echo "[partc] patches.zip sha256 = $DATA_SHA"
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
    du -sh dataset/patches/legal
fi

python3 -m pip install --quiet 'numpy<2' 'Pillow>=10' tensorboard arabic-reshaper python-bidi
python3 -c "import torch; print(f'torch={torch.__version__} cuda={torch.cuda.is_available()} dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"

mkdir -p runs

if [[ "$CURRICULUM" == "1" ]]; then
    echo "================================================================"
    echo "Phase 1 — synth-only pretrain ($P1_EPOCHS ep, n_synth=$P1_N_SYNTH, lr=$P1_LR)"
    echo "================================================================"
    python3 scripts/train_partc.py \
        --epochs "$P1_EPOCHS" \
        --batch  "$BATCH" \
        --lr     "$P1_LR" \
        --workers 8 \
        --n-synth "$P1_N_SYNTH" \
        --synth-only \
        --out    "runs/$RUN_NAME/phase1_synth"

    echo "================================================================"
    echo "Phase 2 — real-only fine-tune from phase1 best.pt ($P2_EPOCHS ep, lr=$P2_LR)"
    echo "================================================================"
    python3 scripts/train_partc.py \
        --epochs "$P2_EPOCHS" \
        --batch  "$BATCH" \
        --lr     "$P2_LR" \
        --workers 8 \
        --n-synth 0 \
        --init-from "runs/$RUN_NAME/phase1_synth/best.pt" \
        --out    "runs/$RUN_NAME/phase2_real"

    BEST_CKPT="runs/$RUN_NAME/phase2_real/best.pt"
    cp "$BEST_CKPT" "runs/$RUN_NAME/best.pt"
else
    EPOCHS="${EPOCHS:-120}"
    LR="${LR:-1e-3}"
    N_SYNTH="${N_SYNTH:-3000}"
    python3 scripts/train_partc.py \
        --epochs "$EPOCHS" --batch "$BATCH" --lr "$LR" --workers 8 \
        --n-synth "$N_SYNTH" --out "runs/$RUN_NAME"
    BEST_CKPT="runs/$RUN_NAME/best.pt"
fi

echo "[partc] greedy val eval on best.pt..."
python3 scripts/eval_partc.py --checkpoint "$BEST_CKPT" --split val

echo "[partc] done."
