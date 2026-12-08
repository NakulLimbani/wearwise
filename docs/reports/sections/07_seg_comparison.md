<!-- owner: Nakul | budget: 1.0 pages | hint: same GT and scorer; name every confound; no causal claims beyond the ablations -->
## Segmentation: head-to-head comparison

Both frozen v1 models were scored with the shared `scripts/score_results.py` against the same `final_eval` masks: 1,158 images and 2,031 garments.

| Model | Mask AP | AP50 | AP75 | Box AP | Class-agnostic mask AP |
|---|---:|---:|---:|---:|---:|
| RF-DETR-Seg | 0.5751 | 0.6792 | 0.6289 | 0.5974 | 0.7661 |
| YOLO26n-seg, multi-part labels | 0.4732 | 0.5907 | 0.5176 | 0.4820 | 0.6849 |

This is a comparison of these two trained systems, not a controlled test of architecture. RF-DETR used 384-pixel inputs and a 20-epoch Fashionpedia-v1 run; the selected YOLO model used 640-pixel inputs and 60 epochs. The models have different architectures and training implementations, and their training labels were not identical: the YOLO multi-part variant changes how disconnected polygon parts are represented. Each selected result is from one seed. The shared scorer and split make the reported scores comparable, but they do not remove those training differences.

RF-DETR had higher per-class mask AP in 7 of the 8 classes; YOLO was higher only on jumpsuits. Those smaller per-class results are in the RF-DETR and YOLO sections, and the low jumpsuit support should be kept in mind.

### Scaling on the same evaluation splits

RF-DETR and multi-part YOLO used the same v2 training manifest. The table expresses mask AP on a 0–100 scale. Each difference is in AP points. The ledger reports v1 RF-DETR dev AP to one decimal place on this scale.

| Split and purpose | RF-DETR gain (v2 minus v1) | YOLO26n gain (v2 minus v1) |
|---|---:|---:|
| Dev, checkpoint selection | 73.57 − 63.3 ≈ 10.3 | 60.27 − 48.41 = 11.86 |
| Calibration, adoption decision | 72.24 − 61.04 = 11.20 | 58.40 − 46.24 = 12.16 |
| Official validation, locked evaluation | 69.77 − 57.51 = 12.26 | 58.03 − 47.32 = 10.71 |

With training expanded from 3,207 to 44,439 images, both systems gained roughly eleven to twelve AP points on official validation. The gap between architectures stayed around ten to fifteen points across splits. Dev and calibration share the Fashionpedia training pool with the enlarged training set. A hash filter excluded 353 near-duplicates, but different images from the same shoot could still cross splits. RF-DETR's largest gain occurred on official validation, the cleaner split.

Each full-data recipe used one seed. YOLO trained for 20 epochs on v2 versus 60 on v1, and its final epoch was its best on dev. RF-DETR also changed its training budget and augmentation. The common improvement supports a benefit from scaling the training set, while the separate contributions of data, schedule, and seed remain uncertain. The YOLO v2 result is post-freeze. Re-scoring its fixed predictions reproduced mask AP 0.5803.
