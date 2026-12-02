# Task runbook (WearWise, COMS W4995). Today: update the status column as you go.

Rules: never fabricate results ("not executed" until real output exists); each student writes their own report prose;
edit only your own member folder; final_eval is used ONCE per frozen model; no photos, weights or .env in Git.

## Report format (CONFIRM FIRST: blocks tasks 6 and 9)
Our notes say each student submits an individual >= 10-page report (notebook + PDF); a teammate note says one team report.
Check the assignment text; if unclear, ask the TA (draft email in the chat). Until confirmed: write sections as files in
docs/reports/sections/ (python scripts/report_sections.py status), each with one owner; every number comes from docs/reports/numbers.md;
run python scripts/build_numbers.py --check <file> before sharing a draft.

## Fixed decisions (made before final_eval was run)
- Segmentation: RF-DETR-Seg Small, checkpoint_best_total.pth of full_fashionpedia-v1_e20_seed0; operating point: score >= 0.3 with mask-dedupe IoU 0.9
  (max-F1 rule on calibration). YOLO final model = multi-part-label variant (highest dev AP among variants).
- Retrieval: frozen DINOv2-S/14 on masked-neutral-fill crops is the deployed baseline; adapter results are reported ONLY with controls;
  duplicate matches are suggestions, never merged. Claims limited to: masked > raw; adapter > frozen, shuffled-label control and label-free ABTT in this capture protocol.
- Face blur: threshold = highest value with image-leak rate <= 0.05 on the INDEPENDENT annotation; ties -> fewer false-blur images.

## Tasks
| # | Task | Owner | Due | Status (2026-11-25) | Done when | If blocked |
|---|---|---|---|---|---|---|
| 1 | `git status`; push + PR + merge open branches into integration, then integration -> main | Nakul | Nov 27 | Done: PRs #25 and #26 merged; all checks passed | CI green on main | send me the CI log |
| 2 | Send Malhar the message in the chat; ask him for his seed/ceiling/annotation status | Nakul | Nov 27 | Not sent from this workspace; no team-chat destination is available | he replies | after 24 h without reply, call/text him |
| 3 | Run the demo pipeline (below) on 20-30 photos; look at index.html | Nakul | Nov 28 | Done: 20/20 photos, 44 garments, 84 s; index generated | index.html shows overlays, cutouts, suggestions | if the segmenter or YuNet fails: paste the traceback; fall back to `seg demo` + `privacy redact` separately |
| 4 | Blind face annotation (60 images) -> `scripts/rekey_coco.py` -> `score_faces.py` for YuNet and MediaPipe | Malhar annotates, Nakul scores | Nov 27-29 | Waiting on independent annotation; it is not present in the workspace | scores for both detectors on the independent reference | if late: score YuNet on the assisted file and label it an upper bound |
| 5 | Choose the face-blur threshold with the fixed rule; write the number down before looking at anything else | Nakul | Nov 29 | Blocked on task 4; assisted-reference threshold remains provisional | threshold in docs/PHASE_LEDGER.md | |
| 6 | Report sections 1-4 (objectives, attribution, data, methods) in your OWN words | each | Nov 29 | In progress: Nakul wrote `01_overview`, `03_data`, and `05_seg_rfdetr`; remaining attribution and Malhar sections are pending | ~4 pages | |
| 6b | Confirm report format with the assignment text / TA | Nakul | Nov 26 | Pending external assignment/TA confirmation | answer recorded in this file | |
| 7 | final_eval, RF-DETR (laptop CPU, ~1-2 h, plugged in, nothing else running): see commands below | Nakul | Nov 29-30 | Done 2026-11-25: 1,158/1,158 images; final score and operating-point JSONs saved; do not rerun | scores_final_eval.json + operating_point_final_eval.json | if it crashes midway: rerun; the ledger counts attempts |
| 8 | final_eval, YOLO multi-part, same scorer | Malhar | Nov 30 | Pending Malhar's run and PR | his scores JSON in a PR | |
| 9 | Report sections 5-9 with the final numbers; every number copied from a JSON in docs/experiments | each | Dec 2 | In progress: 12 notebook code cells executed without errors; RF-DETR final evidence added; YOLO final numbers and independent face results remain pending | notebook runs top to bottom | |
| 10 | M3 attributes, M4 audit, M5 engine (Malhar's own report) | Malhar | Dec 1-3 | Pending Malhar | PRs merged | cut the UI first |
| 11 | FREEZE: tag v1.0-freeze on main; record checkpoint sha256 values in the ledger | Nakul | Dec 3 | Pending final team freeze and remaining model result | tag pushed | |
| 12 | Slides (3 min each: objective, what I built, how well it worked, what failed) and 3-min video; rehearse with a timer | each | Dec 4-7 | Pending | video file | record as screen capture + voice |
| 13 | Presentations (volunteering earns extra credit) | each | Dec 8/10 | Pending | | |
| 14 | Final polish: restart kernel, run all cells, export notebook + PDF (>= 10 pages incl. figures), re-read the AI-assistance statement | each | Dec 11-13 | Pending final report evidence | both files open correctly | if PDF export fails: print the notebook from the browser to PDF |
| 15 | Submit, then delete contributor photos by the date promised in the consent form; handle withdrawal requests | each | Dec 14+ | Pending | | |

### final_eval commands (task 7)
```
$run = "D:\CODER\Columbia\wearwise\artifacts\runs\nakul\rfdetr_seg_small\full_fashionpedia-v1_e20_seed0"
wearwise-nakul seg eval --checkpoint "$run\rfdetr_output\checkpoint_best_total.pth" --split final_eval --confirm-final --eval-threshold 0.001
python scripts\score_results.py --gt data_manifests\fashionpedia-v1\canonical\final_eval.coco.json --results "$run\results_final_eval.json" --confirm-final --out "$run\scores_final_eval.json"
python scripts\operating_point.py --gt data_manifests\fashionpedia-v1\canonical\final_eval.coco.json --results "$run\results_final_eval.json" --thresholds 0.3 --dedupe-iou 0.9 --confirm-final --out "$run\operating_point_final_eval.json"
```
Report these numbers as-is, even if lower than calibration. Do not tune anything afterwards.

## Optional (only if all of the above is on schedule)
CLIP encoder comparison (`retr eval --encoder clip_vitb16`, API unverified); data-scaling curve for YOLO; a 2-3 person pilot timing "confirm items in the contact sheet" vs "enter items manually".

## Known limits to state in the report
10 contributors with one capture protocol; single seeds; YuNet-assisted reference boxes (until the blind file replaces them);
YOLO labels keep the largest part (multi-part variant tested); AGPL-3.0 YOLO weights are course-only; blur does not guarantee anonymity;
the backend (API, Postgres job queue) was designed in contracts but not built.
## Report format (CONFIRMED 2026-12-02, professor/TA)
One team report with an individual contributions statement (sections 18_*). Build: python scripts/assemble_report.py -> docs/reports/team_report.ipynb;
export: jupyter nbconvert --to html, then print to PDF from a browser. Each author writes only their own section files; the other reviews numbers with
python scripts/build_numbers.py --check <file>. Confirm the minimum page count from the assignment text.
