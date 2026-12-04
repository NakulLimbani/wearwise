<!-- owner: Nakul | budget: 0.5 pages | hint: exactly what you did; commits/PRs -->
## Individual contributions (Nakul)

I handled the data and RF-DETR work: preparing and verifying the Fashionpedia manifests and exports, training the RF-DETR-Seg Small model, selecting the checkpoint and operating point on development/calibration data, and running its one final evaluation. I also built the DINOv2 retrieval evaluation, the contributor-held-out adapter and control studies, duplicate-suggestion checks, and the mirror-completion test.

I ran the YuNet face audit, evaluated the threshold and padding choices against the blind and adjudicated references, and connected the models in the local demo. I contributed to the shared core contracts and report evidence tools as well. The full-data v2 builder and runbook were merged in PR #68; my freeze record is in commit `c343a42`. Malhar's YOLO, attribute, MediaPipe, and outfit work is described separately in his sections.
