<!-- owner: Nakul | budget: 1.0 pages | hint: same GT and scorer; name every confound; no causal claims beyond the ablations -->
## Segmentation: head-to-head comparison

Both selected models were scored with the shared `scripts/score_results.py` against the same `final_eval` masks: 1,158 images and 2,031 garments.

| Model | Mask AP | AP50 | AP75 | Box AP | Class-agnostic mask AP |
|---|---:|---:|---:|---:|---:|
| RF-DETR-Seg | 0.5751 | 0.6792 | 0.6289 | 0.5974 | 0.7661 |
| YOLO26n-seg, multi-part labels | 0.4732 | 0.5907 | 0.5176 | 0.4820 | 0.6849 |

This is a comparison of these two trained systems, not a controlled test of architecture. RF-DETR used 384-pixel inputs and a 20-epoch Fashionpedia-v1 run; the selected YOLO model used 640-pixel inputs and 60 epochs. The models have different architectures and training implementations, and their training labels were not identical: the YOLO multi-part variant changes how disconnected polygon parts are represented. Each selected result is from one seed. The shared scorer and split make the reported scores comparable, but they do not remove those training differences.

RF-DETR had higher per-class mask AP in 7 of the 8 classes; YOLO was higher only on jumpsuits. Those smaller per-class results are in the RF-DETR and YOLO sections, and the low jumpsuit support should be kept in mind.

I also completed the separate v2 RF-DETR run for 8 epochs. Its recorded development result was mask AP 0.7357, AP50 0.8384, and box AP 0.7716 on 399 images and 825 garments. This is development-only evidence. I do not have v2 calibration or `final_eval` scores in the report evidence, so I am not substituting that run into the final-evaluation table or claiming it passed the pre-registered adoption rule.
