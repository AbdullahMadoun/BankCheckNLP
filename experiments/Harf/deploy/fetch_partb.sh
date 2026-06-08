#!/usr/bin/env bash
# Pull Part B artifacts (best.pt, last.pt, results.csv, predictions, reports) back.
set -euo pipefail
cd "$(dirname "$0")/.."

STATE_DIR="${STATE_DIR:-deploy/.state_partb}"
STATE_FILE="$STATE_DIR/current_ssh"
[[ -f "$STATE_FILE" ]] || { echo "No active Part B instance ($STATE_FILE missing)"; exit 1; }
# shellcheck source=/dev/null
source "$STATE_FILE"

SSH_OPTS=(-i "$SSH_KEY" -p "$SSH_PORT"
          -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null
          -o ServerAliveInterval=30 -o ServerAliveCountMax=10)

RUN_NAME="${RUN_NAME:-partb_crnn_v1}"
mkdir -p "runs/$RUN_NAME"

echo "[1/2] Pulling weights + metrics + logs..."
rsync -az -e "ssh ${SSH_OPTS[*]}" \
    "root@$SSH_HOST:/workspace/NLP_Project/runs/$RUN_NAME/" \
    "runs/$RUN_NAME/" \
    --include='best.pt' --include='last.pt' --include='results.csv' \
    --exclude='*'

scp "${SSH_OPTS[@]}" \
    "root@$SSH_HOST:/workspace/NLP_Project/runs/partb.log" \
    "runs/$RUN_NAME/partb.log" 2>/dev/null || true

echo "[2/2] Pulling val + test eval reports..."
rsync -az -e "ssh ${SSH_OPTS[*]}" \
    "root@$SSH_HOST:/workspace/NLP_Project/results/partb_$RUN_NAME/" \
    "results/partb_$RUN_NAME/" 2>/dev/null || true

ls -lh "runs/$RUN_NAME/"
echo
echo "============================================================"
echo "Part B artifacts in runs/$RUN_NAME/ and results/partb_$RUN_NAME/"
echo "Destroy with: STATE_DIR=$STATE_DIR bash deploy/destroy.sh"
echo "============================================================"
