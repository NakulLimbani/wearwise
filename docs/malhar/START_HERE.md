# Malhar: start here

## 1. WearWise in 60 seconds
Photos -> blur faces -> detect + segment each garment -> cutouts, colour, attributes, embeddings -> duplicate suggestions -> user review -> wardrobe -> outfit suggestions from confirmed items only.
Rules: never auto-merge duplicates; never use unconfirmed items; a failed privacy step stops the pipeline; planned outfit != worn.
Graded on experiments (fine-tuning, data work, comparisons, honest evaluation), not app polish.

## 2. What already exists
- Contracts + Protocols: packages/wearwise_core (GarmentProposal, SegmentationResult, AttributePrediction, ProposalReviewDecision, DuplicateDecision, Outfit, WearEvent; Protocols GarmentSegmenter, AttributePredictor, FaceDetector). A component that cannot run returns an explicit UNAVAILABLE state; never fake output.
- Data split (do not change): data_manifests/fashionpedia-v1/split_manifest.json. 3,207 train / 399 dev / 394 calibration images; official validation is reserved for the final evaluation. 8 classes (index = YOLO class id = category_id): 0 tops, 1 knitwear, 2 outerwear, 3 trousers, 4 shorts, 5 skirts, 6 dresses, 7 jumpsuits.
- Ground truth (COCO format): data_manifests/fashionpedia-v1/canonical/{train,dev,calibration,final_eval}.coco.json. Image records have file_name + source_split (train2020 | val2020).
- Attribute frequencies: data_manifests/fashionpedia-v1/attribute_stats.csv|json.
- Baseline to compare with: Nakul's RF-DETR-Seg Small, calibration mask AP 0.610 (AP50 0.727), CPU ~0.5 s/image at 4 threads.
- Metric script: scripts/score_results.py (same code scores both of us).

## 3. Your work (priority order)
| # | Task | Deliverable | Target |
|---|---|---|---|
| M1 | Setup | repo cloned, manifest hash verified, images downloaded, YOLO export received, 3-epoch smoke run works | Nov 19 |
| M2 | YOLO26n-seg fine-tune | trained weights (not in Git), run record, results_calibration.json, scores_calibration.json, runtime numbers | Nov 27 |
| M3 | Attributes (MobileNetV3-Large) + colour + calibration | attributes_v1.json (PR), model, metrics on reference vs predicted crops, reliability + precision-coverage | Dec 1 |
| M4 | MediaPipe face-blur audit | FaceDetector adapter + audit metrics (same set/metrics as Nakul's YuNet) | Dec 1 |
| M5 | Outfit rules engine, then minimal review/wardrobe UI | engine + tests first; UI after | Dec 3 |

### M2 details
- Model: Ultralytics `yolo26n-seg.pt` (COCO-pretrained). Licence AGPL-3.0: fine for the course; a product needs Ultralytics' enterprise licence or open-sourcing. Verify current model names/args in the Ultralytics docs.
- Data: the YOLO-format zip from Nakul (images/{train,val}, labels, data.yaml, conversion_report.json). Rewrite `path:` in data.yaml to your folder; names are the 8 classes above. Labels keep only the largest connected region per garment (see conversion_report.json), so YOLO trains on slightly degraded masks: disclose it, and score against the canonical masks.
- Record for every run: seed, imgsz, epochs, batch, optimizer/lr, augmentation, weights, hardware, seconds/epoch, peak GPU memory. Pick the best epoch on dev only. Optional ablation: imgsz 384 (RF-DETR uses 384).
- Predict for scoring: conf=0.001, max_det=100, retina_masks=True (full-resolution masks). Encode each mask with pycocotools (`mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))`, counts decoded to ascii) and write the results JSON described at the top of scripts/score_results.py. image_id comes from the canonical JSON (match by file_name).
- Score: `python scripts/score_results.py --gt data_manifests/fashionpedia-v1/canonical/calibration.coco.json --results results_calibration.json --out scores_calibration.json`. Warnings about unknown categories or mask size mean a bug in your export.
- Latency protocol (comparable with Nakul): 16 first files (sorted by name) of the smoke val folder; CPU; torch.set_num_threads(4); batch 1; fp32; 3 warm-up images excluded; measure image array in -> full-resolution masks out (no RLE encoding); report p50/p95, parameters, checkpoint size, your CPU model.

### M3 details
- Pick 8-15 attributes from attribute_stats.csv using TRAIN/DEV statistics only (frequent, visually observable). Commit the id list as members/malhar/configs/attributes_v1.json via PR. Attribute ids are sparse (0..340): build an explicit id -> output-index map.
- Fashionpedia gives positive labels only: absence is not proof of a negative. Decide and document a known/unknown (masked-loss) policy.
- Train on crops from GT masks; evaluate on reference crops AND on predicted crops (your YOLO outputs). MobileNetV3-Large (ImageNet-pretrained) + multilabel head; consider limited encoder fine-tuning.
- Metrics: per-attribute F1, macro-F1, average precision, with support counts.
- Calibrate on the calibration split (temperature scaling or isotonic); reliability diagram, precision-coverage curve, review thresholds. Detection score is not mask quality.
- Colour: k-means in Lab on masked pixels -> named colour, editable by the user. No learned model needed.
- Output contract: AttributePrediction (UNKNOWN is different from ABSENT).

### M4 details
- Wrap MediaPipe face detection as a FaceDetector (no training). Audit set (about 100 photos with annotated face boxes, including small and occluded faces) and the metric script will come from Nakul; metrics: recall, precision, false redactions, share of photos with a missed face, CPU latency.

### M5 details
- Rules engine: slots top/bottom/outerwear, colour harmony (HSV), warmth, formality tags, recency penalty from wear history. Validate every suggestion: ids exist, belong to the user, confirmed, available. Planned outfit (Outfit) and worn (WearEvent) are different things.
- Review UI creates ProposalReviewDecision / DuplicateDecision payloads. Accept requires ownership_confirmed=true.

## 4. Setup (your own virtualenv)
```
git clone https://github.com/NakulLimbani/wearwise.git
cd wearwise
git checkout integration
git checkout -b malhar/setup
python -m venv .venv-malhar          # Windows: py -3.11 -m venv .venv-malhar
# activate it, then:
python -m pip install -U pip
pip install -e "packages/wearwise_core[dev]"
pip install -e "members/malhar[dev]"
pytest packages/wearwise_core/tests members/malhar/tests -q
```
Heavy packages (ultralytics, torch, torchvision, mediapipe) are NOT dependencies of the base package; install them yourself into .venv-malhar when needed.

Verify you have the shared split (must print b739878e2a814737970b79a96db6d8efff67ef6fdf689e5f94e7d888b2191ad3):
```python
import json, hashlib
m = json.load(open("data_manifests/fashionpedia-v1/split_manifest.json"))
body = {k: v for k, v in m.items() if k not in ("created_utc", "tool_versions", "content_sha256")}
print(hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
```
Images (research use; verify terms): https://s3.amazonaws.com/ifashionist-dataset/images/train2020.zip and https://s3.amazonaws.com/ifashionist-dataset/images/val_test2020.zip. Extract both (nested folders are fine). val_test2020 holds val AND test images; the canonical JSONs decide which are used.

## 5. Working agreements
- Branches: malhar/yolo26, malhar/attributes, malhar/faces, malhar/outfits; PR into `integration`; CI green; Nakul reviews. Shared areas: separate PR.
- Put small result files (scores_*.json, run records) in docs/experiments/malhar/. Never weights, images or .env.
- Two 15-minute syncs a week; send Nakul your scores JSON as soon as you have it.
- Your report is your own: describe what you built, cite everything reused, include failures and limitations.
- Questions about contracts, splits or metrics: open an issue or message Nakul before changing anything shared.
## Gotchas (found during setup, 2026-11-18)
- The YOLO zip must use forward slashes (rebuild with Python zipfile on Windows). data.yaml 'path:' must be rewritten to your own folder.
- Calibration images come from train2020.zip (same images as train/dev); val_test2020.zip is needed only for final_eval.
- Scorer warning 'unknown_category_results' means category ids outside 0..7 in your results (check 0/1-based ids).
