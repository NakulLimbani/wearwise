<!-- owner: Nakul | budget: 0.5 pages | hint: exactly what you did; commits/PRs -->
## Individual contributions (Nakul)

I built the Fashionpedia preparation and RF-DETR-Seg training/evaluation workflow, including the shared scorer and the one-time v1 `final_eval`. I also ran the full-data v2 training and recorded its development result; the v2 calibration and final-evaluation work is not represented as complete here.

I implemented the retrieval experiments and duplicate-suggestion evaluation, including contributor-scoped folds, the shuffled control, and the threshold study. I built the YuNet audit and the local privacy-first demo pipeline, and worked on the shared typed contracts and report-number tools. The local commit history includes `7456e00` (data and RF-DETR tooling), `901e7c0` (contributor-scoped retrieval and duplicate study), `3860c28` (controlled retrieval), `6c0f45f` (YuNet and redaction), and `7556769` (report evidence tooling).

Related PRs include #6 (retrieval), #15 (face audit and redaction), #19 (controlled retrieval and duplicate analysis), #23 (report reproducibility), #25 (demo pipeline), and #63, #66, and #68 (completion/full-data tools and evidence).

For the completion study, I ran the mirror baseline and added the file-based completer hook and test. The result was not an improvement I could detect, and I did not run a generative completion model. The backend and job queue remain unimplemented.
