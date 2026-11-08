# members/malhar (reserved for Malhar)

Malhar owns this directory (YOLO26n-seg, attributes + calibration, MediaPipe audit, review UI, outfits).
Setup pattern: own `pyproject.toml`, own virtualenv, depend only on `wearwise-core` plus his model libraries.
He must read the committed split manifest in `data_manifests/` instead of regenerating it,
and verify his checkout with `wearwise-nakul data verify-manifest` hash comparison (see integration guide).