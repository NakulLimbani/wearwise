# WearWise

Privacy-first digital wardrobe built from photos users already have. COMS W4995 final project
(Nakul Limbani, Malhar Mangtani) and a foundation for continued product work.

| Path | Owner | Purpose |
|---|---|---|
| `packages/wearwise_core` | shared (reviewed) | Versioned contracts, taxonomy, component protocols. Pydantic only. |
| `members/nakul` | Nakul | Data prep, RF-DETR-Seg, retrieval, privacy audit, backend (later phases) |
| `members/malhar` | Malhar | YOLO26-seg, attributes, calibration, UI, outfits |
| `contracts/` | shared | JSON-schema snapshots and example payloads |
| `data_manifests/` | shared | Committed split manifests (hashes and IDs, never images) |

Quickstart (Phase 1): see `members/nakul/README.md`. Rules: `CONTRIBUTING.md`.
Each member has their own virtualenv; neither imports the other's package.

## Live demo (Windows)

WearWise processes wardrobe photos through face blurring, garment detection and
segmentation, attribute and duplicate suggestions, human review, and outfit
recommendations for confirmed items. Duplicate suggestions are never merged
automatically. Face blurring does not guarantee anonymity.

### Install the demo environment

After extracting the GitHub ZIP, open Command Prompt in the extracted
repository folder. Python 3.11 is recommended.

```cmd
py -3.11 -m venv .venv-demo
call .venv-demo\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -e packages\wearwise_core
python -m pip install -e "members\nakul[rfdetr]"
```

### Prepare the model files

The GitHub ZIP does not include model weights. Obtain the trained
`checkpoint_best_total.pth` from the project authors and download the YuNet
model from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).
Create a `demo_assets` folder in the repository root. Copy the included outfit
engine there, then place the two separately obtained model files in the same
folder:

```cmd
if not exist demo_assets mkdir demo_assets
copy /Y members\malhar\src\wearwise_malhar\outfits\engine.py demo_assets\engine.py
```

```text
demo_assets\engine.py
demo_assets\checkpoint_best_total.pth
demo_assets\face_detection_yunet_2023mar.onnx
```

The outfit engine is source code copied from
`members\malhar\src\wearwise_malhar\outfits\engine.py`; refresh the copy when
that source changes. The model weights are excluded from Git and must be
downloaded separately.

The live studio creates the batch directory automatically. Run the command
below from the repository root; all paths are relative to that folder.

```cmd
wearwise-nakul studio live --batch ".\artifacts\demo_batch" --checkpoint ".\demo_assets\checkpoint_best_total.pth" --yunet-model ".\demo_assets\face_detection_yunet_2023mar.onnx" --threshold 0.4 --numbers ".\docs\reports\numbers.json" --outfit-engine ".\demo_assets\engine.py:suggest"
```

Open the local URL printed by the command in a browser, upload a photo, and
review the processed wardrobe and outfit suggestions. Stop the server with
`Ctrl+C`. Keep personal photos, model weights, and `.env` files out of Git.
