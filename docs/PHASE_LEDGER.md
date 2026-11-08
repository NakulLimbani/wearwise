# Phase ledger and verification

| Phase | Status | Verified by you? |
|---|---|---|
| 1 Foundation, contracts, Fashionpedia prep | code delivered | **not executed** |
| 2 RF-DETR-Seg gate/training/eval | pending | - |
| 3 Retrieval + personal data tools | pending | - |
| 4 YuNet audit | pending | - |
| 5 Backend/worker/storage | pending | - |
| 6 Notebooks/report scaffold | pending | - |

## Phase 1 verification

See the commands in the chat reply. Record observed outputs here (paste them in your own words/logs);
Expected-vs-observed rule: this file never contains numbers that you did not observe.
## Observed results (run by Nakul; dates 2026-11-07)
- Tests: core 19 + nakul 27 passed locally (Windows, Python 3.12); CI green on Ubuntu + Windows (Python 3.11).
- Final manifest fashionpedia-v1: content_sha256 b739878e2a814737970b79a96db6d8efff67ef6fdf689e5f94e7d888b2191ad3; train 3207 / dev 399 / calibration 394 images; 20 train images dropped for val similarity; 20 near-duplicate groups to review.
- RF-DETR-Seg Small gate (Colab T4, provisional dev9k manifest): overfit mask AP 0.973 (16 imgs, 40 ep, 16.6 s/epoch, peak 4348 MiB); smoke 128 imgs x 10 ep: dev mask AP 0.538 / AP50 0.620 (32 imgs), class-alignment offset 0 (accuracy 0.955 on train subset).
- Same checkpoint evaluated on laptop CPU: dev mask AP 0.5383 (score floor 0.05), 0.5424 (floor 0.001); trainer-internal best 0.5656 (unexplained 0.02 gap).
- CPU latency (laptop, 4 threads available, fp32, 384 px, unoptimized): p50 816 ms (1 thread), 486 ms (2), 361 ms (4).
- YOLO export of the provisional subset: 103/284 instances multi-component; polygon-vs-mask IoU mean 0.923, min 0.382.
