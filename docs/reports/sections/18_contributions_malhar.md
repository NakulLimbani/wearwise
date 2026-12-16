<!-- owner: Malhar | budget: 0.5 pages | hint: exactly what you did; commits/PRs -->
## Individual contributions (Malhar)

- **Setup and data checks.** Cloned the repository, verified the shared data split using hashes, verified my Fashionpedia download against the manifest hashes, and prepared the calibration and final-evaluation image packs.

- **YOLO26 segmentation (M2).** Trained YOLO26n-seg at the default 640-pixel resolution, the 384-pixel variant, and the multi-part-label variant; also trained YOLO26s-seg and two additional seeds. Prepared prediction and scoring notebooks, run records, and CPU latency measurements. Contributed the default training and evaluation (PR #7), 384-pixel ablation (PR #12), multi-part-label ablation (PR #16), YOLO26s capacity probe (PR #18), and additional seed experiments (PR #37). Ran and submitted the final evaluation using the selected multi-part model (PR #49).

- **Full-data YOLO v2 (post-freeze).** Trained YOLO26n-seg on the shared v2 manifest, selected the checkpoint on dev, scored calibration, and ran the canonical final scorer once with `--confirm-final`. Documented the recipe, command, and SHA-256 hashes for the model, predictions, and scores in PR #77 (commit `835dea7`). The run used existing multipart labels whose converter version was absent from the metadata.

- **Label geometry.** Implemented the multi-part label converter, tests, and polygon-versus-mask IoU report (PR #13). Recomputed the IoU using Nakul's rasteriser to investigate and resolve a discrepancy.

- **Attributes (M3).** Selected 14 attributes using train and dev statistics and implemented the attribute configuration and builder (PR #11). Froze the attribute applicability, crop, matching, and calibration policy (PR #34). Implemented attribute data loading and crop generation (PR #43), metrics and evaluation tests (PR #52), and counts-only support tables for calibration and `final_eval` (PR #56). Completed the attribute model results, cross-fitted calibration, figures, and deployment configuration (PR #57). Implemented the fixed-temperature evaluation and CPU inference helper (PR #61), then completed the guarded `final_eval` run and submitted its results (PR #69). Added the Studio `attributes.json` writer for processed batches, using policy v1, fixed temperature 1.31, and display threshold 0.8 (PR #72).

- **Face redaction (M4).** Independently annotated 60 public images without detector outputs, participated in reference adjudication, and implemented the MediaPipe Tasks API face detector adapter and audit runner, including folder mode for private contributor photos. Ran the detector on the public audit set and 360 contributor photos and submitted the results (PR #48).

- **Outfits (M5).** Implemented the self-contained outfit suggestion engine and its unit tests, following Studio's expected interface (PR #55). Updated the engine to skip partial garments by default and integrated this behavior with Studio (PR #73). Nakul confirmed that the C01 workflow, including the Attributes and Outfits tabs, works in Studio.

- **Report documentation.** Finalized my individual project report sections and supporting documentation (PR #71).

- **Not my contributions.** RF-DETR-Seg, YuNet, shared data tooling, scoring infrastructure, Studio, and retrieval were developed by Nakul.

- **AI assistance.** AI assistance and its scope are documented separately in the attribution section.
