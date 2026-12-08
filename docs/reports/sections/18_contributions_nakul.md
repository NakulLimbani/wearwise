<!-- owner: Nakul | budget: 0.5 pages | hint: exactly what you did; commits/PRs -->
## Individual contributions (Nakul)

I built the Fashionpedia preparation and RF-DETR-Seg training/evaluation workflow, including the shared scorer and the one-time v1 `final_eval`. I trained RF-DETR v2, selected the checkpoint on dev, checked the adoption rule on calibration, and deployed the verified checkpoint and operating point in Studio (release `v1.1-fulldata`). I recovered the original prediction files, verified their checksums, and generated descriptive class-confusion tables (commit `606cddd`).

I implemented the retrieval experiments and duplicate-suggestion evaluation, including contributor-scoped folds, the shuffled control, and the threshold study. I built the YuNet audit and the local privacy-first demo pipeline, and worked on the shared typed contracts and report-number tools. The local commit history includes `7456e00` (data and RF-DETR tooling), `901e7c0` (contributor-scoped retrieval and duplicate study), `3860c28` (controlled retrieval), `6c0f45f` (YuNet and redaction), and `7556769` (report evidence tooling).

Related PRs include #6 (retrieval), #15 (face audit and redaction), #19 (controlled retrieval and duplicate analysis), #23 (report reproducibility), #25 (demo pipeline), and #63, #66, and #68 (completion/full-data tools and evidence).

For the completion study, I implemented the mirror baseline and external completer interface, ran the SDXL inpainting experiment, and evaluated the wider mirror control on garment-only crops. I built and exercised the local upload and review workflow with its SQLite queue, tested both upload refusal paths, and verified removal of temporary upload files. I used AI assistance for debugging and report editing, including this revision.
