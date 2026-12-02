# Full-data RF-DETR run: pre-registration (2026-12-02, written before training)
- Data: fashionpedia-v2 = all official train2020 images passing the SAME class mapping/filters as v1, minus v1 dev and calibration images, minus near-duplicates of dev/calibration/final_eval; every v1 train image kept. dev/calibration/final_eval are byte-identical to v1 (checked by scripts/verify_full_train.py).
- Model/hyper-parameters as v1 (RF-DETR-Seg Small, 384, lr 1e-4, EMA 0.993, AMP, effective batch 16). Only epochs (8) and data change. One seed.
- Checkpoint selection: best EMA mask AP on dev (as v1).
- Adoption: the v2 model replaces v1 only if calibration mask AP >= 0.630 (v1: 0.6104, +0.020). The operating threshold is re-chosen on calibration by the same max-F1-with-dedupe rule.
- final_eval: run ONCE for v2 regardless of adoption (a new frozen model), reported next to v1. Deployment uses calibration only.
- Stop rule: stop and report as incomplete if spend exceeds $60 or the projected total exceeds $70.
- Weak-label OOD check (leak-free): contributor-photo class-match rate with the garment sheet (retr prepare-photos), v1 vs v2.
- Known limitation: near-duplicate filtering does not remove same-photoshoot images, so v2 calibration/final gains may include shoot-level leakage; the OOD check guards against over-claiming.
