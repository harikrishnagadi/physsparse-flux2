#!/usr/bin/env bash
# One-command GCP A100 80GB Spot VM launcher + remote trainer for GenEdit-ANE (318M SDXS-384).
# Usage:
#   bash /Volumes/SSD/cpugen/keyprop-edge/scripts/launch_gcp_a100.sh [PROJECT_ID] [ZONE] [MACHINE_TYPE]
# Default: clicky-513413, us-central1-a, a2-ultragpu-1g (1x A100 80GB Spot ~ $2/hr)
set -euo pipefail

PROJECT="${1:-clicky-513413}"
ZONE="${2:-us-central1-a}"
MACHINE="${3:-a2-ultragpu-1g}"
VM_NAME="genedit-ane-a100"
REPO_LOCAL="/Volumes/SSD/cpugen/keyprop-edge"

echo "=== [1/4] Creating Spot GPU VM: $VM_NAME ($MACHINE in $ZONE, project=$PROJECT) ==="
gcloud compute instances create "$VM_NAME" \
  --project="$PROJECT" \
  --zone="$ZONE" \
  --machine-type="$MACHINE" \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --maintenance-policy=TERMINATE \
  --boot-disk-size=120GB \
  --boot-disk-type=pd-balanced \
  --image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580 \
  --image-project=deeplearning-platform-release \
  --scopes=cloud-platform \
  --quiet

echo "=== [2/4] Waiting for SSH readiness ==="
for i in $(seq 1 30); do
  if gcloud compute ssh "$VM_NAME" --project="$PROJECT" --zone="$ZONE" --command="nvidia-smi" --quiet 2>/dev/null; then
    break
  fi
  sleep 5
done

echo "=== [3/4] Uploading GenEdit-ANE code + webcam validation reference ==="
gcloud compute ssh "$VM_NAME" --project="$PROJECT" --zone="$ZONE" --command="mkdir -p ~/genedit/src ~/genedit/scripts ~/genedit/demo/keyframes" --quiet
gcloud compute scp --project="$PROJECT" --zone="$ZONE" --quiet \
  "$REPO_LOCAL/src/genedit_ane.py" "$VM_NAME:~/genedit/src/"
gcloud compute scp --project="$PROJECT" --zone="$ZONE" --quiet \
  "$REPO_LOCAL/scripts/train_genedit_gpu.py" "$VM_NAME:~/genedit/scripts/"
if [ -f "$REPO_LOCAL/demo/keyframes/kf_1797433157_in.png" ]; then
  gcloud compute scp --project="$PROJECT" --zone="$ZONE" --quiet \
    "$REPO_LOCAL/demo/keyframes/kf_1797433157_in.png" "$VM_NAME:~/genedit/demo/keyframes/"
fi

echo "=== [4/4] Installing deps & starting BF16 A100 training in tmux ==="
gcloud compute ssh "$VM_NAME" --project="$PROJECT" --zone="$ZONE" --quiet --command="
pip install -q diffusers transformers accelerate datasets torchvision pillow && \
tmux new-session -d -s train 'python3 ~/genedit/scripts/train_genedit_gpu.py \
  --steps 10000 --batch_size 32 --precision bf16 --num_workers 8 --compile \
  --save_every 1000 --out_dir ~/genedit/run_a100 2>&1 | tee ~/genedit/train.log'
"

echo ""
echo "DONE! Training is running in tmux on $VM_NAME."
echo "Monitor live logs:"
echo "  gcloud compute ssh $VM_NAME --project=$PROJECT --zone=$ZONE --command='tail -f ~/genedit/train.log'"
echo "Download trained 640 MB FP16 weights to your Mac when done:"
echo "  gcloud compute scp --project=$PROJECT --zone=$ZONE $VM_NAME:~/genedit/run_a100/genedit_ane_ema_fp16.pt $REPO_LOCAL/results/"
echo "REMEMBER TO DELETE VM WHEN DONE:"
echo "  gcloud compute instances delete $VM_NAME --project=$PROJECT --zone=$ZONE --quiet"
