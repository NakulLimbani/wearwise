# members/nakul (Nakul's workstreams)

Phase 1 = data pipeline. Later phases add segmentation (RF-DETR-Seg), retrieval, privacy audit, backend.
Independent of Malhar's environment: this package never imports his code or his model dependencies.

Commands and verification: see `docs/PHASE_LEDGER.md` section "Phase 1 verification".
Outputs go to `artifacts/` (ignored) except the split manifest in `data_manifests/<dataset_version>/` (committed).
Requires ~8 GB RAM to load the full training annotation JSON.