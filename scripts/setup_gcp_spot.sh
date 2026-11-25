#!/usr/bin/env bash
# Reference helper to provision a GCP Spot NVIDIA L4 (24 GB VRAM) Deep Learning VM
# using the $300 Blaze/GCP credits cleanly in an isolated GCP project.
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-rogii-kaggle-2026}"
ZONE="${ZONE:-europe-west4-a}"       # Alternatives with good L4 Spot stock: us-central1-a, europe-west1-b
VM_NAME="${VM_NAME:-rogii-l4-spot}"

cat <<EOF
=== GCP Spot L4 Setup Checklist ($300 Credits, expires ~Dec 15, 2026) ===

1. Create isolated project & link your Blaze Billing Account in GCP Console (or CLI):
   gcloud projects create $PROJECT_ID
   # Link billing in Console -> Billing -> Link a billing account, and set Budget Alert at \$250 / \$290!

2. Check / request GPU quota (IAM & Admin -> Quotas & System Limits):
   Filter: "GPUs (all regions)" >= 1  AND  "NVIDIA L4 GPUs" >= 1 in europe-west4 (or us-central1).

3. Launch Spot VM with 1x NVIDIA L4 (24 GB BF16) + 8 vCPUs + 32 GB RAM + 250 GB balanced SSD:
   gcloud compute instances create $VM_NAME \\
     --project=$PROJECT_ID \\
     --zone=$ZONE \\
     --machine-type=g2-standard-8 \\
     --accelerator=type=nvidia-l4,count=1 \\
     --provisioning-model=SPOT \\
     --instance-termination-action=STOP \\
     --maintenance-policy=TERMINATE \\
     --image-family=pytorch-2-7-cu128-ubuntu-2204-nvidia-570 \\
     --image-project=deeplearning-platform-release \\
     --boot-disk-size=250GB \\
     --boot-disk-type=pd-balanced

4. IMPORTANT CLEANUP BEFORE CREDITS EXPIRE (~Dec 14, 2026):
   Deleting the instance deletes its boot disk too (stopping alone still bills for 250 GB disk!):
   gcloud compute instances delete $VM_NAME --project=$PROJECT_ID --zone=$ZONE
EOF
