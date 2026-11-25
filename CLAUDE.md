# WearWise: context for any AI assistant (read first)

COMS W4995 Deep Learning for Computer Vision (Columbia, Fall 2026). Two students, one repo.
- Nakul Limbani (@NakulLimbani): RF-DETR-Seg segmentation, same-garment retrieval, YuNet audit, data tooling, backend.
- Malhar Mangtani (@MalharMangtani): YOLO26n-seg, garment attributes + calibration, MediaPipe audit, outfit rules + review UI.
Deadlines: models frozen Dec 3; presentations Dec 8/10 (3 min each); reports + videos Dec 14 (each student: own ipynb + PDF, >=10 pages).
Grading: report 70%, presentation/video 20%. Experiments, data work and honest analysis matter more than app polish.

## Rules for assistants
1. The student must be able to explain every line (course AI policy). Explain; do not just paste.
2. Never invent results. Mark anything not run as "not executed" until real output is shown.
3. Edit only members/<student>/. Shared areas (packages/wearwise_core, contracts/, data_manifests/, docs/decisions, scripts/) change only by a separate PR reviewed by the other student. Never import the other student's package.
4. Never commit datasets, personal photos, weights, .env, run outputs (see .gitignore).
5. One virtualenv per student; install `packages/wearwise_core` first, then your own member package. Do not mix opencv-python and opencv-python-headless.
6. Tune on train/dev only; calibration split for thresholds/calibration; `final_eval` is used once after the Dec 3 freeze.
7. Privacy: face blur never guarantees anonymity; research-photo consent is separate from product uploads.
8. Read docs/TASKS.md first; do not draft report prose; do not invent numbers.

## Map
- packages/wearwise_core: pydantic contracts, taxonomy (8 classes), Protocols for components. No ML deps.
- members/nakul, members/malhar: each student's code, configs, tests.
- data_manifests/fashionpedia-v1: split_manifest.json (content_sha256 b739878e2a814737970b79a96db6d8efff67ef6fdf689e5f94e7d888b2191ad3), canonical/*.coco.json ground truth, attribute_stats.*
- scripts/score_results.py: the ONE metric script for segmentation results (both students).
- docs/malhar/START_HERE.md: Malhar's task brief. docs/decisions, docs/attribution: decisions and licences.
- contracts/: JSON-schema snapshots + example payloads (regenerate with `python -m wearwise_core.schema_export --out contracts/schemas`).

## Commands
- Tests: `pytest packages/wearwise_core/tests members/<you>/tests -q`; lint: `ruff check --fix packages/wearwise_core members/<you>`
- Branches: main <- integration <- <you>/<topic>; PR into integration; CI must be green; never force-push shared branches.