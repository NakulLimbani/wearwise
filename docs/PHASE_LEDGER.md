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
## Segmentation results (observed by Nakul, 2026-11-18)
- RF-DETR-Seg Small, 20 epochs, final manifest b739878e...ad3. Dev (399 imgs, 825 GT): mask AP 0.633, AP50 0.739, box AP 0.664, missed@0.3 0.241 (dev was used for best-epoch selection).
- Calibration (394 imgs, 826 GT), scripts/score_results.py == seg eval: mask AP 0.6104 / AP50 0.7272 / AP75 0.6643; box AP 0.6391; class-agnostic mask AP 0.7121. Per-class mask AP: trousers 0.758, dresses 0.698, shorts 0.696, skirts 0.655, tops 0.543, outerwear 0.541, jumpsuits 0.517, knitwear 0.476.
- 617/39400 predictions (1.6%) carry class ids outside 0..7 (ignored by class-aware AP).
- CPU latency (laptop, 4 threads, 16 smoke-val images, unoptimized fp32): p50 505 ms, p95 539 ms; first call ~7.7 s (model load). Eval of 394 images took 33 min under unknown machine load.
- YOLO export of the final split: 6331 garments, 2276 multi-component, polygon-vs-mask IoU mean 0.927 / p05 0.550 / min 0.250.
- Malhar setup (2026-11-18): hash verified, Kaggle 2x T4 (one used), Ultralytics 8.4.215, yolo26n-seg smoke run OK (3.06M params, 6.6 MB checkpoint).

## Retrieval mini-set and label ceiling (observed by Nakul, 2026-11-21)
- Contributor C01: 32 photos, 8 garments (3 tops, 2 trousers, knitwear, outerwear, shorts), all status ok; mean segmenter score worn 0.950 / hanger 0.941 / flat 0.874.
- Frozen DINOv2-S/14 (CLS): all->all R@1 / mAP: raw 0.719 / 0.468, masked-neutral 0.875 / 0.697, masked-mean 0.844 / 0.699. 1 contributor; pipeline check, not a conclusion.
- Label ceiling (calibration, 826 GT): 343 multi-component (41.5%), polygon-vs-mask IoU mean 0.898; outerwear 64% multi-part / IoU 0.772; knitwear 46% / 0.857; skirts 18% / 0.992.
