# members/nakul (Nakul's workstreams)

Phase 1 = data pipeline. Later phases add segmentation (RF-DETR-Seg), retrieval, privacy audit, backend.
Independent of Malhar's environment: this package never imports his code or his model dependencies.

Commands and verification: see `docs/PHASE_LEDGER.md` section "Phase 1 verification".
Outputs go to `artifacts/` (ignored) except the split manifest in `data_manifests/<dataset_version>/` (committed).
Requires ~8 GB RAM to load the full training annotation JSON.

To derive the full-data v2 train split while keeping v1's evaluation partitions frozen:

```powershell
wearwise-nakul data prepare-full --base-version fashionpedia-v1 --dataset-version fashionpedia-v2
wearwise-nakul data export --dataset-version fashionpedia-v2 --format canonical
wearwise-nakul data export --dataset-version fashionpedia-v2 --format rfdetr --subset full
```

The canonical export reuses v1's dev, calibration, and final-evaluation JSON files byte-for-byte.
The builder writes the v2 manifest and `prepare_report.json` under `data_manifests/fashionpedia-v2/`.