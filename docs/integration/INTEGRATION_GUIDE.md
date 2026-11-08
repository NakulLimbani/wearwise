# Integration guide (Phase 1)

1. Malhar implements the Protocols in `wearwise_core.interfaces` inside `members/malhar/` and returns only
   `wearwise_core` contract objects. Missing weights => `availability()` returns `unavailable(...)`.
2. Both of us use the SAME committed `data_manifests/fashionpedia-v1/split_manifest.json`. After pulling, each runs
   `wearwise-nakul data verify-manifest` (or Malhar's own hash check of `content_sha256`) and confirms equal hashes.
   Source JSON SHA-256 values in the manifest must match your downloads (the export command checks this).
3. Evaluate every segmenter against `artifacts/exports/canonical/<version>/{dev,calibration,final_eval}.coco.json`.
4. Contract changes: see CONTRIBUTING.md. Run `pytest packages/wearwise_core/tests` before every merge.
5. Separate virtualenvs: `.venv-nakul`, `.venv-malhar`. Never `pip install` both member packages into one env.