#!/usr/bin/env bash
# Launch a vast.ai instance and train Part C (legal-amount CNN+Transformer+CTC).
#
# Same shipping policy as launch_partb.sh:
#   - code → tiny scp tarball (only what training/part_c_legal/train.py needs)
#   - data → gdown from Google Drive on the remote
#   - provenance → CODE_STATE.json on the remote captures git sha + data sha256
#
# Usage:
#   bash deploy/launch_partc.sh
#   GPU=RTX_4090 EPOCHS=30 BATCH=32 LR=3e-4 RUN_NAME=partc_v2 bash deploy/launch_partc.sh
set -euo pipefail
cd "$(dirname "$0")/.."

GPU="${GPU:-RTX_4090}"
PRICE_MAX="${PRICE_MAX:-0.6}"
DISK="${DISK:-30}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_vast_focus}"
SSH_KEY_PUB="${SSH_KEY_PUB:-${SSH_KEY}.pub}"
STATE_DIR="${STATE_DIR:-deploy/.state_partc_v3}"
GDRIVE_FILE_ID="${GDRIVE_FILE_ID:-1yx68H_YvLLTwv3Ipx8jeP2-iakRd9vbe}"
EPOCHS="${EPOCHS:-30}"
BATCH="${BATCH:-32}"
LR="${LR:-3e-4}"
BEAM="${BEAM:-16}"
RUN_NAME="${RUN_NAME:-partc_v3}"

mkdir -p "$STATE_DIR"
VASTAI=$(command -v vastai || echo /Library/Frameworks/Python.framework/Versions/3.13/bin/vastai)

# Files the remote needs to run training. Allow-list — append explicitly.
CODE_PATHS=(
    partc/
    training/__init__.py
    training/part_c_legal/__init__.py
    training/part_c_legal/vocabulary.py
    scripts/pretrain_khatt.py
    scripts/finetune_legal.py
    deploy/remote/train_partc_v3.sh
)
# Ensure namespace package files exist locally so the tarball has them.
for f in training/__init__.py training/part_c_legal/__init__.py; do
    [[ -f "$f" ]] || : > "$f"
done

GIT_SHA=$(git rev-parse HEAD 2>/dev/null || echo unknown)
GIT_DIRTY=$(git diff --quiet 2>/dev/null && echo clean || echo dirty)

echo "============================================================"
echo "Part C-v3 launcher  (gpu=$GPU price<=$PRICE_MAX  epochs=$EPOCHS  batch=$BATCH  lr=$LR)"
echo "  code rev: $GIT_SHA ($GIT_DIRTY)"
echo "============================================================"

echo
echo "[1/6] Searching for offers..."
QUERY="gpu_name=$GPU num_gpus=1 reliability>0.99 cuda_vers>=12.1 disk_space>=$DISK dph<$PRICE_MAX"
OFFERS_JSON=$("$VASTAI" search offers "$QUERY" -o "dph+" --raw)
OFFER_ID=$(echo "$OFFERS_JSON" | python3 -c "
import json,sys
offers = json.load(sys.stdin)
if not offers: sys.exit('No matching offers')
best = sorted(offers, key=lambda o: (o['dph_total'], -o['reliability2']))[0]
print(best['id'])
")
echo "  Selected offer: $OFFER_ID"
echo "$OFFERS_JSON" | python3 -c "
import json,sys
offers = json.load(sys.stdin)
o = next(o for o in offers if o['id']==$OFFER_ID)
print(f\"  GPU: {o['gpu_name']}  \$/hr: {o['dph_total']:.4f}  Reliability: {o['reliability2']:.3f}  Country: {o.get('geolocation','?')}\")
"

echo
echo "[2/6] Creating instance..."
CREATE_OUT=$("$VASTAI" create instance "$OFFER_ID" \
    --image pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel \
    --disk "$DISK" --ssh --direct \
    --label "ics472-partc-v3-$(date +%H%M%S)" --raw)
INSTANCE_ID=$(echo "$CREATE_OUT" | python3 -c "import json,sys; print(json.load(sys.stdin)['new_contract'])")
echo "  Instance ID: $INSTANCE_ID"
echo "$INSTANCE_ID" > "$STATE_DIR/current_instance"

echo
echo "[3/6] Waiting for instance..."
"$VASTAI" attach ssh "$INSTANCE_ID" "$(cat "$SSH_KEY_PUB")" >/dev/null 2>&1 || true
SSH_HOST=""; SSH_PORT=""
for i in $(seq 1 90); do
    sleep 5
    INFO=$("$VASTAI" show instance "$INSTANCE_ID" --raw 2>/dev/null || echo "{}")
    STATUS=$(echo "$INFO" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('actual_status','?'))" 2>/dev/null || echo "?")
    echo "  ($i) status=$STATUS"
    if [[ "$STATUS" == "running" ]]; then
        SSH_HOST=$(echo "$INFO" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('ssh_host',''))")
        SSH_PORT=$(echo "$INFO" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('ssh_port',''))")
        [[ -n "$SSH_HOST" && -n "$SSH_PORT" ]] && break
    fi
done
[[ -n "$SSH_HOST" ]] || { echo "Instance never came up"; exit 1; }
echo "  SSH: root@$SSH_HOST:$SSH_PORT"

cat > "$STATE_DIR/current_ssh" <<EOF
INSTANCE_ID=$INSTANCE_ID
SSH_HOST=$SSH_HOST
SSH_PORT=$SSH_PORT
SSH_KEY=$SSH_KEY
EOF

SSH_OPTS=(-i "$SSH_KEY" -p "$SSH_PORT"
          -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null
          -o ServerAliveInterval=30 -o ServerAliveCountMax=10)

for i in $(seq 1 30); do
    if ssh "${SSH_OPTS[@]}" -o ConnectTimeout=5 root@"$SSH_HOST" "echo ok" 2>/dev/null | grep -q ok; then break; fi
    sleep 5
done

echo
echo "[4/6] Bundling Part C code (allow-list)..."
TARBALL=$(mktemp -t partc_code.XXXXXX).tar.gz
tar --exclude='__pycache__' --exclude='*.pyc' \
    -czf "$TARBALL" "${CODE_PATHS[@]}"
ls -lh "$TARBALL"
echo "  Shipping..."
ssh "${SSH_OPTS[@]}" root@"$SSH_HOST" "mkdir -p /workspace/NLP_Project"
scp -i "$SSH_KEY" -P "$SSH_PORT" \
    -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    "$TARBALL" "root@$SSH_HOST:/workspace/NLP_Project/partc_code.tar.gz" >/dev/null
ssh "${SSH_OPTS[@]}" root@"$SSH_HOST" "
cd /workspace/NLP_Project &&
tar -xzf partc_code.tar.gz &&
rm partc_code.tar.gz
"
rm -f "$TARBALL"

echo
echo "[5/6] Recording provenance + installing deps..."
ssh "${SSH_OPTS[@]}" root@"$SSH_HOST" "
set -e
mkdir -p /workspace/NLP_Project/runs/$RUN_NAME
cat > /workspace/NLP_Project/runs/$RUN_NAME/CODE_STATE.json <<JSON
{
  \"git_sha\": \"$GIT_SHA\",
  \"git_dirty\": \"$GIT_DIRTY\",
  \"laptop_user\": \"$(whoami)\",
  \"laptop_host\": \"$(hostname)\",
  \"shipped_at_utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",
  \"gdrive_file_id\": \"$GDRIVE_FILE_ID\",
  \"epochs\": $EPOCHS,
  \"batch\": $BATCH,
  \"lr\": \"$LR\",
  \"beam\": $BEAM,
  \"run_name\": \"$RUN_NAME\"
}
JSON
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -yqq --no-install-recommends unzip tmux ca-certificates >/dev/null
python3 -m pip install --quiet --upgrade pip
chmod +x /workspace/NLP_Project/deploy/remote/train_partc_v3.sh
"

echo
echo "[6/6] Kicking off Part C training in tmux..."
ssh "${SSH_OPTS[@]}" root@"$SSH_HOST" "
cd /workspace/NLP_Project
tmux kill-session -t train 2>/dev/null || true
tmux new-session -d -s train \"GDRIVE_FILE_ID=$GDRIVE_FILE_ID EPOCHS=$EPOCHS BATCH=$BATCH LR=$LR BEAM=$BEAM RUN_NAME=$RUN_NAME bash deploy/remote/train_partc_v3.sh 2>&1 | tee runs/$RUN_NAME/partc_v3.log; echo DONE > runs/$RUN_NAME/.complete\"
sleep 3
tmux ls
"

cat <<EOF

============================================================
Part C training started.
============================================================
Instance:  $INSTANCE_ID
SSH:       root@$SSH_HOST:$SSH_PORT  (key: $SSH_KEY)
State:     $STATE_DIR
Code rev:  $GIT_SHA ($GIT_DIRTY) — see runs/$RUN_NAME/CODE_STATE.json on remote

Monitor:
    ssh -i $SSH_KEY -p $SSH_PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@$SSH_HOST 'tail -f /workspace/NLP_Project/runs/$RUN_NAME/partc_v3.log'

Fetch when done:
    bash deploy/fetch_partc.sh

Destroy when done:
    STATE_DIR=$STATE_DIR bash deploy/destroy.sh
EOF
