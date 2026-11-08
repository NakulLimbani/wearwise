# ADR 0001: Architecture and ownership (supersedes older prompts)

Status: accepted (2026-11-06).
- Layout: `packages/wearwise_core`, `members/<name>`, `apps/*`, `contracts/`, `data_manifests/` (V4 handoff layout). The older `nakul/ malhar/ shared/` layout is superseded.
- Jobs: PostgreSQL job table with leases/attempt limits. Redis/Celery/Kafka are not dependencies until measured need.
- Segmentation: RF-DETR-Seg Small (Nakul) primary, Mask R-CNN R50-FPN v2 fallback only if local feasibility results justify; YOLO26n-seg (Malhar).
- Attributes: Fashionpedia localized attributes (8-15 frozen after `attribute-stats`); colour estimated separately.
- Test doubles must be labelled and test-only; missing components return explicit UNAVAILABLE states.
- Official Fashionpedia validation is reserved for final public evaluation; never exported to a trainer-visible folder.
- Product vision: build for evolution (versioned artifacts/contracts, migrations, per-user isolation); add infrastructure only on measured need.

Product-vs-course tiers: (1) course minimum = proposal + evidence; (2) working product release = beta pipeline; (3) later = scale/features.