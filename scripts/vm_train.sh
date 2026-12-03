#!/usr/bin/env bash
# Full-data RF-DETR run on a GCP VM. Usage: BUCKET=gs://<private-bucket> bash scripts/vm_train.sh [--resume]
set -uo pipefail
RUN_DIR=artifacts/runs/nakul/rfdetr_seg_small/full_fashionpedia-v2_e8_seed0
: "${BUCKET:?set BUCKET=gs://your-private-bucket}"
sync() { gcloud storage rsync -r "$RUN_DIR" "$BUCKET/$(basename "$RUN_DIR")" || true; }
( while true; do sleep 1200; sync; done ) &
SYNC_PID=$!
wearwise-nakul seg train --dataset-version fashionpedia-v2 --subset full --epochs 8 \
  --batch-size 8 --grad-accum 2 --train-arg checkpoint_interval=1 --run-dir "$RUN_DIR" "$@"
STATUS=$?
kill "$SYNC_PID" 2>/dev/null || true
sync
echo "training exit status: $STATUS; powering off"
sudo shutdown -h now