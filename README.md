# WearWise

Privacy-first digital wardrobe built from photos users already have. COMS W4995 final project

(Nakul Ramesh Limbani, Malhar Paresh Mangtani) and a foundation for continued product work.

## Project Links

- [Public GitHub repository](https://github.com/NakulLimbani/wearwise)
- [Final presentation recording on YouTube](https://youtu.be/EUttgkE3rqg?si=qLq6qkqGJVuZJrd8)


| Path | Owner | Purpose |
|---|---|---|
| `packages/wearwise_core` | shared (reviewed) | Versioned contracts, taxonomy, component protocols. Pydantic only. |
| `members/nakul` | Nakul | Data preparation, RF-DETR-Seg, retrieval, privacy audit, local backend and Studio |
| `members/malhar` | Malhar | YOLO26-seg, attributes, calibration, UI, outfits |
| `contracts/` | shared | JSON-schema snapshots and example payloads |
| `data_manifests/` | shared | Committed split manifests (hashes and IDs, never images) |

Quickstart: see `members/nakul/README.md`. Rules: `CONTRIBUTING.md`.
Each member has their own virtualenv; neither imports the other's package.

## Live demo (Windows)

WearWise processes wardrobe photos through face blurring, garment detection and
segmentation, attribute and duplicate suggestions, human review, and outfit
recommendations for confirmed items. Duplicate suggestions are never merged
automatically. Face blurring does not guarantee anonymity.

### Install the demo environment

After extracting the GitHub ZIP, open PowerShell in the extracted repository
folder. Python 3.11 is recommended.

```powershell
py -3.11 -m venv .venv-demo
.\.venv-demo\Scripts\python.exe -m pip install --upgrade pip
.\.venv-demo\Scripts\python.exe -m pip install -e .\packages\wearwise_core
.\.venv-demo\Scripts\python.exe -m pip install -e ".\members\nakul[rfdetr]"
```

### Prepare the model files

The root `demo_assets` folder includes the outfit engine and YuNet model.
Download the trained segmentation checkpoint
[`checkpoint_best_total.pth` from this Google Drive folder](https://drive.google.com/file/d/1y8gRJHj9cG1NHVCeoPTmB7kYK9BSq_il/view?usp=drive_link)
and save it in `demo_assets` with that filename.

```text
demo_assets\engine.py
demo_assets\checkpoint_best_total.pth
demo_assets\face_detection_yunet_2023mar.onnx
```

The live studio creates the batch directory automatically. Run the command
below from the repository root; all paths are relative to that folder.

```powershell
.\.venv-demo\Scripts\wearwise-nakul.exe studio live --batch ".\artifacts\demo_batch" --checkpoint ".\demo_assets\checkpoint_best_total.pth" --yunet-model ".\demo_assets\face_detection_yunet_2023mar.onnx" --threshold 0.4 --numbers ".\docs\reports\numbers.json" --outfit-engine ".\demo_assets\engine.py:suggest"
```

Open the local URL printed by the command in a browser, upload a photo, and
review the processed wardrobe and outfit suggestions. Stop the server with
`Ctrl+C`. Keep personal photos, model weights, and `.env` files out of Git.