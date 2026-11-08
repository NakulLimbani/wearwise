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