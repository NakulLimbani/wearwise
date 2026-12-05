# Full-Data YOLO26n-Seg Training Plan

## Run status and purpose

This is an **exploratory, post-freeze** full-data training run. It is
not a replacement for the previously frozen result.

## Dataset

-   Dataset: Fashionpedia v2 full YOLO export.
-   Training: 44,439 images with multipart-converted garment labels.
-   Validation: 399 images with the original validation labels.
-   Classes: 8, using the existing `data.yaml` class IDs and names.
-   Training labels are already multipart-converted in the uploaded
    dataset. Do not apply the multipart overlay a second time.

## Training configuration

Use the existing `fulldata_yolo_train.py` helper and preserve its frozen
training settings:

-   Model: `yolo26n-seg.pt`
-   Image size: 640
-   Optimizer: AdamW
-   Initial learning rate: 0.001
-   Batch size: 16
-   Random seed: 0
-   Patience: 20
-   Epochs: 20
-   Device: one GPU

Run the setup and validation checks, then a 1-epoch smoke test on 2% of
the training data before starting the full run. Record the smoke-test
runtime and confirm that the training labels are read from
`/kaggle/working` (including the label-cache check). If per-file image
symlinks do not work, rerun setup with `--copy-images` if storage
permits.

## Data integrity and leakage checks

-   Check that training and validation image/label filenames match and
    that train and validation do not overlap.
-   Check training filenames against the canonical `dev`, `calibration`,
    and `final_eval` annotations.
-   Run `verify_full_train.py` for the near-duplicate check; the
    helper's filename check alone does not detect near-duplicates.

## Evaluation protocol

-   Score this exploratory run on the **calibration split only**.
-   **Do not use `final_eval` for training, model selection, threshold
    tuning, or scoring. Keep `final_eval` untouched.**
-   The `final_eval` annotations may be supplied to the setup leakage
    check solely to verify that no final-evaluation images entered
    training.

## Checkpoints and interruption recovery

Save checkpoints as configured by the training helper. If a Kaggle
session stops, resume using the same 20-epoch run configuration and run
name with `--resume`. If the checkpoint is not retained, attach the
prior notebook output as an input and restore `last.pt` before resuming.

## Prediction and reporting

Update the prediction notebook's checkpoint/weights filter so it selects
the new full-data run rather than relying on the old `"e60"` filename
match. Keep the existing prediction settings (`conf=0.001`,
`max_det=100`, and `retina_masks`) and use the shared `score_results.py`
workflow.
