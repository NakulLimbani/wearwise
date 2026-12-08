# Phase ledger and verification

| Phase | Status | Verified by you? |
|---|---|---|
| 1 Foundation, contracts, Fashionpedia prep | code delivered | **not executed** |
| 2 RF-DETR-Seg gate/training/eval | final_eval complete once; scores recorded below | verified |
| 3 Retrieval + personal data tools | experiments and demo pipeline complete | verified |
| 4 YuNet audit | independent audit scored; fallback threshold 0.05 recorded below | verified |
| 5 Backend/worker/storage | pending | - |
| 6 Notebooks/report scaffold | report draft regenerated and executed; final team review pending | verified (draft) |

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

## YOLO26n-seg first scores (reported by Malhar 2026-11-19; not yet re-scored by Nakul)
- Calibration (394 imgs, 826 GT, scripts/score_results.py): mask AP 0.4027 / AP50 0.5386 / AP75 0.4298; box AP 0.3967; class-agnostic mask AP 0.5195. Per class: tops 0.402, knitwear 0.230, outerwear 0.172, trousers 0.608, shorts 0.559, skirts 0.484, dresses 0.499, jumpsuits 0.267. Dev mask AP 0.4611 (optimistic).
- Run: yolo26n-seg.pt, full 3207 train imgs, seed 0, 60 epochs (best epoch 48 on dev), AdamW lr0 0.001, batch 16, imgsz 640, Ultralytics 8.4.215, 1x T4, ~58 s/epoch, 4.3 GB peak. CPU latency not yet measured.
- Gap vs RF-DETR-Seg Small (0.610): -0.207 mask AP; class-agnostic gap -0.192. Confounded: params 3.06M vs 33.4M, imgsz 640 vs 384, epochs 60 vs 20, YOLO labels keep only the largest part per garment.

## Retrieval (10 contributors) and face audit (observed by Nakul, 2026-11-23)
- 354 reviewed photos / 90 garments / 10 contributors, frozen DINOv2-S/14 all->all R@1 [95% garment-cluster CI]: raw 0.370 [0.305, 0.434]; masked-neutral 0.636 [0.575, 0.692]; masked-mean 0.630 [0.573, 0.685]. mAP 0.203 / 0.373 / 0.373.
- Label ceiling (calibration): overall 0.7529, outerwear 0.4107, knitwear 0.5763 (YOLO 0.403/0.172/0.230; RF-DETR 0.610/0.541/0.476).
- YuNet 2026may (OpenCV 5.0.0.93), 60 public images / 97 faces: thr 0.6 recall 0.804, image leak 0.137; thr 0.3 recall 0.969, coverage 0.990, image leak 0.020, false-blur images 0.250. p50 28.9 ms / p95 43.5 ms (60 imgs, 4 threads).

## Independent YuNet face audit (observed by Nakul, 2026-11-27)
- Malhar's blind annotations re-keyed to the shared reference: 60 images, 55 faces (44 images with faces); no reference images missing. `uncertain.txt` is empty, so the certain subset is unchanged at 60 images.
- No tested threshold (0.05–0.8) met the fixed image-leak ceiling of 0.05. Per the pre-set fallback, threshold 0.05 is selected; at that value precision was 0.031, recall 0.800, image-miss rate 0.227, false-redaction image rate 0.967, coverage recall 0.836, and image-leak rate 0.182.
- The fallback does not meet the privacy target and has severe garment-only false blurring: at 0.05, 176/180 photos had false detections, with 4,738 regions and mean blurred-area share 0.712. The CLI and demo defaults follow the specified fallback, but 0.05 must not be presented as meeting the 5% leakage criterion.

## Calibration operating points and YOLO re-scores (observed by Nakul, 2026-11-25)

Calibration operating points: 394 images, 826 ground-truth garments. FP counts are split into duplicate, wrong-class, and spurious proposals.

**Without deduplication**

| Threshold | Precision | Recall | F1 | Proposals/image | TP | FP | FN | FP duplicate | FP wrong class | FP spurious |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 0.538 | 0.805 | 0.645 | 3.140 | 665 | 572 | 161 | 41 | 354 | 177 |
| 0.3 | 0.643 | 0.758 | 0.696 | 2.470 | 626 | 347 | 200 | 13 | 236 | 98 |
| 0.4 | 0.701 | 0.708 | 0.705 | 2.117 | 585 | 249 | 241 | 5 | 180 | 64 |
| 0.5 | 0.748 | 0.650 | 0.696 | 1.822 | 537 | 181 | 289 | 0 | 136 | 45 |
| 0.6 | 0.788 | 0.576 | 0.666 | 1.533 | 476 | 128 | 350 | 0 | 96 | 32 |
| 0.7 | 0.826 | 0.522 | 0.639 | 1.325 | 431 | 91 | 395 | 0 | 74 | 17 |
| 0.8 | 0.866 | 0.455 | 0.597 | 1.102 | 376 | 58 | 450 | 0 | 48 | 10 |

Best tested F1: 0.705 at threshold 0.4.

**With deduplication at IoU 0.9**

| Threshold | Precision | Recall | F1 | Proposals/image | TP | FP | FN | FP duplicate | FP wrong class | FP spurious |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 0.645 | 0.734 | 0.686 | 2.386 | 606 | 334 | 220 | 13 | 179 | 142 |
| 0.3 | 0.698 | 0.714 | 0.706 | 2.145 | 590 | 255 | 236 | 4 | 160 | 91 |
| 0.4 | 0.732 | 0.682 | 0.706 | 1.952 | 563 | 206 | 263 | 1 | 142 | 63 |
| 0.5 | 0.758 | 0.644 | 0.696 | 1.782 | 532 | 170 | 294 | 0 | 125 | 45 |
| 0.6 | 0.787 | 0.574 | 0.664 | 1.528 | 474 | 128 | 352 | 0 | 96 | 32 |
| 0.7 | 0.826 | 0.522 | 0.639 | 1.325 | 431 | 91 | 395 | 0 | 74 | 17 |
| 0.8 | 0.866 | 0.455 | 0.597 | 1.102 | 376 | 58 | 450 | 0 | 48 | 10 |

Best tested F1: 0.706 at threshold 0.3.

Malhar's calibration re-scores (SHA-256 hashes matched):

| Model | Configuration | SHA-256 | Mask AP |
|---|---|---|---:|
| YOLO26n | 640, multi-part labels | `5246a304be192a4bc756e935162b7985e385d6078e84b4cbe4451ce5a715aae1` | 0.4624 |
| YOLO26s | 640 | `4cf19da754168f83d6ec393fcef9b9eb0c27f388496879719582b7e7ae2f3d2c` | 0.4326 |

## RF-DETR final evaluation (observed by Nakul, 2026-11-25)

- Run once on the frozen RF-DETR-Seg Small checkpoint against all 1,158 final-evaluation images (2,031 GT garments); zero size-mismatch skips. Checkpoint SHA-256: `1f8a8c1a1b0b7325e0943b4d28f5247f2647df3c0bfc62f07a9cfe60a185cf0a`. Manifest SHA-256: `b739878e2a814737970b79a96db6d8efff67ef6fdf689e5f94e7d888b2191ad3`.
- Mask AP 0.5751 / AP50 0.6792 / AP75 0.6289; box AP 0.5974; class-agnostic mask AP 0.7661. The scorer flagged 1,895 predictions with unknown category IDs.
- At the frozen score threshold 0.3 and mask-dedupe IoU 0.9: precision 0.7528, recall 0.8050, F1 0.7780; 1,635 TP, 537 FP, 396 FN. FP breakdown: 20 duplicate, 290 wrong-class, 227 spurious.
- Evidence: `docs/experiments/nakul/rfdetr_eval_final_eval.json`, `rfdetr_scores_final_eval.json`, and `rfdetr_operating_point_final_eval.json`. No tuning was performed on the final split.

## Face-blur threshold decision (2026-11-27)
- Blind reference (Malhar): 60 images, 55 faces (assisted reference: 97). The references agree on 43 boxes at IoU>=0.5 (assisted-vs-blind precision 0.443, recall 0.782).
- YuNet vs blind reference: recall 0.800 for thr <=0.2 and 0.782 for 0.3-0.8; image leak 0.182 at 0.05 and 0.227 for 0.2-0.8. No threshold reaches leak <= 0.05.
- Pre-registered rule (highest thr with leak <= 0.05, else lowest tested) therefore selects 0.05. At 0.05 precision is 0.031, 96.7% of public images get a false blur and (reported by the local run) 176/180 garment-only photos are blurred with mean area 71.2%. NOT deployed.
- Post-hoc rule v2 (written after seeing the blind results): among thresholds whose garment-only false-blur share is <= 0.10, pick the lowest image-leak rate; ties -> lowest threshold. At pad 0.2, eligible thresholds 0.5, 0.6, and 0.7 tie at image leak 0.130, so 0.5 is selected. Garment-only false-blur share: 0.3 -> 0.206, 0.5 -> 0.072, 0.6 -> 0.033, 0.8 -> 0.000. Pipeline and redact score-threshold defaults are 0.5.

## Face redaction padding (observed by Nakul, 2026-11-28)
- At detector threshold 0.5 on the adjudicated reference (60 images, 46 with faces, 70 faces), padding 0.2 / 0.3 / 0.4 / 0.5 gave image-leak rates 0.130 / 0.065 / 0.043 / 0.022 and face coverage recall 0.914 / 0.957 / 0.971 / 0.986, respectively. Precision (0.738), recall (0.886), image-miss rate (0.174), and false-redaction image rate (0.267) do not change with padding.
- Select pad 0.4: it is the smallest tested pad meeting the <= 0.05 image-leak target; 0.2 and 0.3 do not. At score threshold 0.5 and pad 0.4, the garment-only run on 180 flat/hanger photos found 13 false-blurred images (0.072), 18 regions, and mean blurred-area share 0.0129.

## Face-blur threshold: result (2026-11-28)
- DECISION (rule v2): YuNet threshold 0.5. Rule v2 = among thresholds with garment-only false-blur share <= 0.10, the lowest image leak on the adjudicated reference, ties -> lowest threshold. Written after seeing the blind-reference results; the 0.10 guard is a judgment.
- Adjudicated reference: 60 images, 70 faces (27 large / 35 medium / 8 small), 46 images with faces. 43 agreed boxes plus 66 disputed boxes decided by two raters (differed on 18 of 66): 30 face, 19 not_face, 17 unsure (excluded).
- YuNet at 0.5: precision 0.738, recall 0.886, image leak 0.130 (6/46), false-blur images 0.267, coverage 0.914. At 0.3: leak 0.109 (5/46) but 20.6% of garment-only photos get a false blur (7.2% at 0.5, 3.3% at 0.6, 0% at 0.8).
- The 0.05 leak target is not met at any threshold (best 0.065 at thr 0.05, where 96.7% of public images get a false blur).
- Blind-reference diagnostics: IoU 0.3 lifts recall 0.782 -> 0.836; pad 0.4 lowers leak 0.227 -> 0.136.
- Pad rule (written before the sweep): smallest pad in {0.2,0.3,0.4,0.5} reaching the minimum adjudicated leak at thr 0.5; ties -> smaller pad.

## 2026-12-01
- Padding: literal pad rule (min leak) selects 0.5; 0.4 was committed using the <=5% target. Final choice per the retrieval/area check rule written on 2026-12-01 (0.5 if R@1 cost <= 2 points and garment-only blurred area < 2%, else 0.4).
- MediaPipe on 360 contributor photos (Malhar's file, floor 0.1, 933 detections): garment-only photos with a detection at score 0.3/0.5/0.7/0.9 = 41/6/1/0 of 180; worn photos with a detection = 158/122/100/46 of 180. YuNet at 0.5: 13/180 garment-only.
- Union rule (written before scoring): adopt YuNet 0.5 + MediaPipe t only if adjudicated image leak <= 4/46 AND garment-only false-blur share <= 0.10.
- Attribute final_eval go-ahead (conditions: PR #57 merged, command in PR before run, T=1.31 fixed, final_eval support counts, one run).

## 2026-12-02
- DECISION pad = 0.5 by the pre-registered rule (retrieval R@1 cost 1.1-1.2 points <= 2; garment-only blurred area 1.48% < 2%). Supersedes the 0.4 default committed earlier under the <=5% target reading.
- DECISION union: YuNet alone (union leak 5/46 at pad 0.2 for MediaPipe 0.3/0.5, no improvement at pad 0.4; MediaPipe found no worn-photo face that YuNet missed at any threshold; 7/46 at MediaPipe 0.7/0.9 is a box-merge artifact of scripts/face_union.py, not a real increase).
- Inter-rater agreement on 66 disputed boxes: 48/66 = 72.7%, Cohen's kappa 0.573 (face / not_face / unsure).
- Strict reference (unsure boxes counted as faces; 87 faces, 47 images), YuNet pad 0.2: thr 0.3 leak 5/47, thr 0.5 leak 9/47 (adjudicated: 6/46).
- Report format: one team report with individual contribution statements (professor/TA).
- GCP: $100 credit active (Dec 1, 2026 - Nov 13, 2027). Full-data run pre-registered in docs/experiments/fulldata_plan.md.

## 2026-12-02 (evening)
- Face blur FINAL: YuNet threshold 0.5, pad 0.5. Adjudicated reference: image leak 1/46 (Wilson 95% CI 0.4-11%), coverage 0.986, recall 0.886, false-blur images 0.267. Strict reference: leak 5/47 (4.6-23%), coverage 0.908, recall 0.828. Garment-only: 13/180 photos (7.2%), mean blurred area 1.48%. 5% target met on the adjudicated reference only.
- Completion baseline (mirror symmetry, per-contributor galleries): 97/177 worn masks changed; R@1 0.915 -> 0.927 (diff +0.011, 95% CI -0.023 to +0.044); mAP 0.923 -> 0.921 (-0.002, CI -0.013 to +0.007). No detectable effect; raw R@1 is near ceiling (0.915).
- Contributors verbally agreed to completion-example figures (garment crops only).

## FREEZE MANIFEST (v1.0-freeze)
- RF-DETR-Seg Small checkpoint_best_total.pth sha256: 1F8A8C1A1B0B7325E0943B4D28F5247F2647DF3C0BFC62F07A9CFE60A185CF0A ; operating point score >= 0.3, mask-dedupe IoU 0.9
- YOLO26n multi-part best.pt sha256: 9aa93574106fc494d62d9c69a8ff64bd7b3a2dddd7a2267a53b0e7ad33642e06 (final_eval results sha256 630d1c3e3742b02acc460cf5ac51106c0a2cb7e924b34387d23562aec567d156)
- DINOv2-small (facebook/dinov2-small) HF snapshot: ed25f3a31f01632728cabb09d1542f84ab7b0056 ; retrieval: frozen, masked-neutral-fill crops
- YuNet face_detection_yunet_2026may.onnx sha256: EBAFCE4E3C118D6554634BE5C27AB333B4C047A9A8C3FAF1D7CF93101C22F0F0 ; threshold 0.5, pad 0.5
- MediaPipe BlazeFace short range sha256: b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f (not shipped; YuNet alone)
- Attribute model: see members/malhar/configs/attribute_deploy_v1.json (sha256 and T = 1.31)
- Manifest fashionpedia-v1 sha256: b739878e2a814737970b79a96db6d8efff67ef6fdf689e5f94e7d888b2191ad3

## Attributes final_eval (2026-12-02, Malhar, one run, T=1.31, --confirm-final)
- Model attribute_model_v1.zip, 17,088,825 bytes, sha256 522cb0d2b82270b3629919d32e5be39aa6e7def9c7fa0f42ab41ac35a4c265b3 (matches attribute_deploy_v1.json per Malhar).
- Macro-AP / baseline / macro-F1: GT 0.552/0.298/0.471 (n 2031); YOLO crops, predicted class 0.544/0.295/0.479 (n 1739); RF-DETR crops, predicted class 0.552/0.296/0.481 (n 1881). 14/14 pooled attributes reportable; 37-38/64 class-attribute cells reportable. ECE 0.020-0.029.

## Completion study, pooled gallery (2026-12-02)
- Mirror-symmetry completer, 177 worn queries vs 177 flat/hanger gallery items (all contributors): R@1 0.644 -> 0.650 (+0.006, 95% contributor CI -0.034 to +0.039); mAP 0.659 -> 0.659 (+0.000, CI -0.013 to +0.013). 97 of 177 masks changed. No detectable effect; not used for matching. Mirrored-edge artifacts seen in the 12 examples.

## YOLO26n-seg full-data v2 (observed by Malhar, 2026-12-07; exploratory, post-freeze)

- Training: Fashionpedia v2, 44,439 images, multipart-converted labels; YOLO26n-seg initialized from `yolo26n-seg.pt`; 20 epochs, best epoch 20, patience 20, image size 640, batch 16, AdamW, lr0 0.001, seed 0; one Tesla T4; Ultralytics 8.4.215, PyTorch 2.11.0+cu130.
- Recorded training wall time: 16,722.9 seconds (approximately 4.65 elapsed GPU hours on one T4). The dataset already contained converted multipart labels; no second conversion was applied. The exact converter version is not recorded in the run metadata.
- Development (399 images, 825 GT): mask AP 0.6027. Calibration (394 images, 826 GT): mask AP 0.5840, AP50 0.7181, AP75 0.6421, box AP 0.6170, class-agnostic mask AP 0.6935.
- Final evaluation, run once with `--confirm-final` (1,158 images, 2,031 GT): mask AP 0.5803, AP50 0.7027, AP75 0.6309, box AP 0.6036, class-agnostic mask AP 0.7641.
- Checkpoint SHA-256: `e122bfd4bfba9bc3079e6cbc03d898f3ddd52e25285b35fcf306147df25dd994`.
- Final prediction file SHA-256: `1ea5fab7b37f1cacba84f3ae3145259be52f832564f174db28d9bb6939ddf750`.
- Final score file SHA-256: `9856a37e172404b1f0c8f5888b7ccd236562043bef66308fc1e62f430da0f443`.
- Limitations: one seed per recipe; v1 and v2 are not identical experimental recipes; the near-duplicate filter excluded 353 images but does not remove same-photoshoot images. This run is exploratory and post-freeze, not a replacement for the frozen v1 result.
## Full-data RF-DETR v2 (2026-12-06)
- Trained on fashionpedia-v2 (44,439 train images; manifest sha256 563fc6ea54d55987e2dac7973fddde414257e3fe802f0d6a5bb1245d7ef2e2bf), 8 epochs, 1x L4, bf16, batch 8x2, 18,669.5 s (38.9 min/epoch), peak 7.7 GB. Checkpoint sha256 1ae64e3264794af6c2f7d5014fa528e95bc0c85bd5dbb9444f6f3b00e5309e3b. Credit used so far about $5.46.
- Dev (selection split, our scorer): mask AP 0.7357 / AP50 0.838 / AP75 0.793; box 0.772; class-agnostic 0.775; missed 0.170. v1 dev: 0.633 / 0.739 / 0.684 / 0.664 / 0.705 / 0.241.
- Deviations from pre-registration: bf16 vs 16-bit AMP; micro-batch 8x2 vs 4x4; augmentation backend (v1 log: Albumentations, v2 log: torchvision default); 8 vs 20 epochs; L4 vs T4.
- Known limitation: dev/calibration come from the same train2020 pool as the v2 training images (hash filter removed 353 near-duplicates, not same-shoot images); final_eval is the cleaner test.

## DECISION 2026-12-07: RF-DETR v2 adopted for Studio and the pipeline

- Calibration mask AP reached 0.7224 (v1 0.6104), exceeding the registered 0.630 adoption gate. Calibration selected threshold 0.4 by maximum F1 (0.796), with mask-dedupe IoU 0.9.
- The single RF-DETR v2 final evaluation on the L4 covered 1,158 images and 2,031 garments. Mask AP increased from 0.5751 to 0.6977. At threshold 0.4, precision was 0.858, recall 0.862, and F1 0.860. The v1 evaluation used the laptop CPU.
- Deployed checkpoint SHA-256: 1ae64e3264794af6c2f7d5014fa528e95bc0c85bd5dbb9444f6f3b00e5309e3b. Training manifest SHA-256: 563fc6ea54d55987e2dac7973fddde414257e3fe802f0d6a5bb1245d7ef2e2bf.
- The default Studio launch processed a consented upload. Evidence displayed mask AP 0.698, AP50 0.808, and F1 0.860 at threshold 0.4. Missing consent and unreadable image content each produced a visible rejection message. Both demo batches had zero inbox entries and zero residual .bin files after processing.
- Malhar's exploratory post-freeze YOLO26n-seg run used the same training manifest. Mask AP was 0.6027 on DEV, 0.5840 on calibration, and 0.5803 on final_eval.
- The pooled CPU mirror_wide control changed 149/177 queries. Recall@1 stayed at 0.6441 and mAP changed from 0.6589 to 0.6559. Both paired intervals included zero. Raw crops remain the retrieval default.
- Release validation: Ruff passed, 146 tests passed, and the rebuilt report numbers matched the verified operating point.

## 2026-12-08 — RF-DETR v2 final-evaluation record and confusion tables

- The original RF-DETR v2 run directory contained one timestamped final-evaluation record, `eval_final_eval_20261207T060551Z.json` (2026-12-07 06:05:51 UTC).
- Recovered 39,400 calibration predictions and 115,800 final-evaluation predictions from the training VM disk. Both laptop copies matched the source SHA-256 hashes.
- Generated calibration and final-evaluation class confusion tables from the saved predictions at score threshold 0.4 and mask IoU >= 0.5. The final-evaluation analysis was post hoc and descriptive. No additional inference was run.
- Both tables appear in the generated numbers registry. Ruff passed. Pytest reported 147 passed and 17 warnings.
