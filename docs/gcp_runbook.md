# GCP runbook: full-data RF-DETR run (UNVERIFIED commands)
Budget: $100 credit; stop at $60 spent or $70 projected; time stop Dec 5 12:00 ET. No contributor photos on the VM or the bucket.
1. Quota: see the chat notes (NVIDIA T4 or L4 GPUs in us-central1, plus GPUs (all regions)). Billing must be a paid account.
2. Accelerator availability: gcloud compute accelerator-types list --filter="zone~us-central1 AND (name~nvidia-tesla-t4 OR name~nvidia-l4)"
3. Image: gcloud compute images list --project deeplearning-platform-release --no-standard-images --filter="name~pytorch"
4. VM (T4 example; an L4 uses a g2-standard-8 machine type and no --accelerator flag):
   gcloud compute instances create wearwise-train --zone=us-central1-a --machine-type=n1-standard-8 \
     --accelerator=type=nvidia-tesla-t4,count=1 --maintenance-policy=TERMINATE \
     --image-project=deeplearning-platform-release --image-family=<family from step 3> \
     --boot-disk-size=300GB --boot-disk-type=pd-balanced --metadata=install-nvidia-driver=True
5. SSH in: clone the repo, create a venv, install as in your Colab setup cell, `nvidia-smi` must show the GPU.
6. Data: download the Fashionpedia train/val zips and annotation JSONs (same sources as before) to ~/wearwise/dataset, set .env,
   run `data prepare-full`, `data export` (canonical + rfdetr, v2), then scripts/verify_full_train.py.
7. Smoke test: `seg train --subset smoke --epochs 1` (about 3 minutes), then `bash scripts/vm_train.sh`.
8. Afterwards: copy results to the bucket, `gcloud compute instances delete wearwise-train`, delete the disk and bucket.