#!/usr/bin/env bash
# Create a 1x L4 VM on Google Cloud (g2-standard-8) with a Deep Learning VM image.
#   ZONE=us-central1-a bash scripts/gcp_l4.sh create
#   bash scripts/gcp_l4.sh ssh
#   bash scripts/gcp_l4.sh stop      # STOP when idle: L4 VMs bill by the hour
# On the VM: git clone / rsync this repo, then
#   bash scripts/setup_env.sh quant && bash scripts/run_gpu.sh sensor && bash scripts/run_gpu.sh first
# Colab Pro (L4 runtime) also works: !bash scripts/setup_env.sh, then run stages in a
# terminal or with nohup; sessions can be cut, but every stage resumes. Copy
# results/ to Drive after each stage.
set -euo pipefail
NAME=${NAME:-jpt-l4}
ZONE=${ZONE:-us-central1-a}
case "${1:?create|ssh|stop|start|delete}" in
  create)
    gcloud compute instances create "$NAME" --zone="$ZONE" \
      --machine-type=g2-standard-8 --accelerator=type=nvidia-l4,count=1 \
      --maintenance-policy=TERMINATE --boot-disk-size=200GB \
      --image-family=common-cu124-ubuntu-2204-py310 --image-project=deeplearning-platform-release \
      --metadata=install-nvidia-driver=True ;;
  ssh)    gcloud compute ssh "$NAME" --zone="$ZONE" ;;
  stop)   gcloud compute instances stop "$NAME" --zone="$ZONE" ;;
  start)  gcloud compute instances start "$NAME" --zone="$ZONE" ;;
  delete) gcloud compute instances delete "$NAME" --zone="$ZONE" ;;
esac
