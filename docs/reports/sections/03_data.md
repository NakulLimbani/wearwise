<!-- owner: Nakul | budget: 1.5 pages | hint: Fashionpedia, manifest hash, leakage checks, personal photos (aggregate only), consent -->
## Data and splits

Segmentation uses the versioned `fashionpedia-v1` manifest. The canonical split contains 3,207 training images, 399 development images, and 394 calibration images. The manifest also fixes the project split for reproducibility and records a content SHA-256 of `b739878e2a814737970b79a96db6d8efff67ef6fdf689e5f94e7d888b2191ad3`. The final evaluation set contains 1,158 images and 2,031 garment instances and was kept separate from model selection.

The retrieval study reviewed 354 photographs containing 90 garments from 10 contributors. The garments and photos follow one capture protocol: worn, flat, and hanger views are represented as allowed. Personal photos are not reproduced in this report; results are shown only at aggregate and contributor-bootstrap level.

The segmentation ground truth contains 826 calibration garments. Garment instances are unevenly distributed across classes: dresses have 123, tops 216, trousers 114, knitwear 72, outerwear 135, shorts 60, skirts 74, and jumpsuits 32. Final-evaluation counts differ from calibration and are reported alongside the per-class results.

The face-audit set contains 60 public images and 97 visually reviewed face boxes. The current YuNet reference was produced with proposal-assisted review, so it is used as a preliminary result rather than an independent privacy evaluation. Participant consent and the distinction between research-photo use and future product uploads remain separate requirements.
