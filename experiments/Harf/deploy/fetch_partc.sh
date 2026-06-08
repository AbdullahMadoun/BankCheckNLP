#!/usr/bin/env bash
# Pull Part C artifacts (best.pt, last.pt, results.csv, samples, log) back.
set -euo pipefail
cd "$(dirname "$0")/.."

STATE_DIR="${STATE_DIR:-deploy/.state_partc}"
STATE_FILE="$STATE_DIR/current_ssh"
[[ -f "$STATE_FILE" ]] || { echo "No active Part C instance ($STATE_FILE missing)"; exit 1; }
# shellcheck source=/dev/null
source "$STATE_FILE"

SSH_OPTS=(-i "$SSH_KEY" -p "$SSH_PORT"
          -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null
          -o ServerAliveInterval=30 -o ServerAliveCountMax=10)

RUN_NAME="${RUN_NAME:-partc_v1}"
mkdir -p "runs/$RUN_NAME"

echo "[1/2] Pulling weights + metrics + provenance..."
rsync -az -e "ssh ${SSH_OPTS[*]}" \
    "root@$SSH_HOST:/workspace/NLP_Project/runs/$RUN_NAME/" \
    "runs/$RUN_NAME/" \
    --include='best.pt' --include='last.pt' --include='results.csv' \
    --include='train_args.json' --include='CODE_STATE.json' --include='partc.log' \
    --include='samples/' --include='samples/*.json' \
    --exclude='*'

echo "[2/2] Pulling tensorboard event files (if present)..."
rsync -az -e "ssh ${SSH_OPTS[*]}" \
    "root@$SSH_HOST:/workspace/NLP_Project/runs/$RUN_NAME/tb/" \
    "runs/$RUN_NAME/tb/" 2>/dev/null || true

ls -lh "runs/$RUN_NAME/"
echo
echo "============================================================"
echo "Part C artifacts in runs/$RUN_NAME/"
echo "View metrics:    column -ts, runs/$RUN_NAME/results.csv"
echo "View tensorboard: tensorboard --logdir runs/$RUN_NAME/tb"
echo "Destroy with:    STATE_DIR=$STATE_DIR bash deploy/destroy.sh"
echo "============================================================"
