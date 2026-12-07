<!-- owner: Malhar | budget: 1.5 pages | hint: variants, seeds, label geometry, latency, final_eval -->
## Segmentation with YOLO26 and ablations

### Setup

I fine-tuned the COCO-pretrained YOLO26n-seg model (3.09M parameters as loaded, 2.71M fused, 6.6 MB checkpoint) on 3,207 training images for 60 epochs at 640 px resolution, using batch size 16, AdamW, learning rate 0.001, seed 0, and patience 20. Early stopping was not triggered. Training was performed on one Kaggle T4 GPU.

The default run took 58.1 seconds per epoch, including validation, for a total of 3,484 seconds. Peak allocated GPU memory was 4.3 GB. All predictions use `conf=0.001`, `max_det=100`, and full-resolution masks. Evaluation uses the shared `scripts/score_results.py` against the canonical masks, allowing comparison with Nakul's RF-DETR-Seg results. Model selection uses Ultralytics' fitness on the development split; calibration is used only for reporting metrics.

### Ablation variants

Each variant changes one main configuration choice relative to the default run. Other settings, training images, and the seed are kept the same.

| Variant | Dev mask AP | Calibration mask AP | Calibration AP50 | Calibration AP75 |
|---|---:|---:|---:|---:|
| Default YOLO26n-seg, 640 px (seed 0) | 0.4611 | 0.4027 | 0.5386 | 0.4298 |
| (a) YOLO26n-seg, 384 px | 0.4199 | 0.3889 | 0.5405 | 0.4061 |
| (b) Multi-part training labels | 0.4841 | 0.4624 | 0.5914 | 0.5005 |
| (c) YOLO26s-seg (11.4M parameters) | 0.4558 | 0.4326 | 0.5797 | 0.4586 |

The multi-part-label variant achieved the strongest development and calibration mask AP among these experiments. Reducing the input resolution to 384 px lowered mask AP on both splits. The larger YOLO26s model produced mixed results: its development AP was within the default model's seed range, while its calibration AP was higher.

### Run-to-run variation

Two additional seeds of the default configuration were trained to estimate run-to-run variation.

| Split | Seed 0 | Seed 1 | Seed 2 | Mean | Standard deviation |
|---|---:|---:|---:|---:|---:|
| Development | 0.4611 | 0.4625 | 0.4496 | 0.4577 | 0.0071 |
| Calibration | 0.4027 | 0.4121 | 0.4186 | 0.4111 | 0.0080 |

With only three runs, these standard deviations provide a rough estimate of training variability rather than a precise confidence interval.

The multi-part variant exceeded the highest default-seed result on both splits: 0.4841 versus 0.4625 on development and 0.4624 versus 0.4186 on calibration. The 384 px variant fell below the lowest default-seed result on both splits. The YOLO26s variant was within the default-seed range on development (0.4558) but above it on calibration (0.4326).

Each ablation variant was trained only once, so its own run-to-run variation is unknown. These results support the observed differences but do not establish their causes independently of training variability.

### Label geometry and polygon-IoU analysis

The original YOLO export retains only the largest polygon part of each garment. However, 1,982 of the 5,506 training instances (36%) contain multiple polygon parts. Multi-part instances are particularly common in outerwear (57%) and jumpsuits (47%).

This creates a potential mismatch between the original annotations and the complete garment masks. When only the largest polygon is retained, smaller disconnected garment regions are omitted from the training labels.

To investigate this, variant (b) joins the polygon parts of a multi-part garment into one polygon using zero-width bridges between their nearest vertices. Other label lines are copied unchanged, and only the training labels are modified.

The geometry was evaluated using Nakul's rasterization method, `cv2.fillPoly`, by comparing the rasterized polygon labels against the canonical masks on the combined training and development data.

| Evaluation group | Original polygon IoU | Multi-part polygon IoU |
|---|---:|---:|
| All instances | 0.9270 | 0.9844 |
| Multi-part instances only | 0.8093 | 0.9677 |
| Outerwear | 0.8167 | 0.9803 |
| Knitwear | 0.8974 | 0.9849 |

The results show that joining polygon parts substantially improves agreement between the exported polygon labels and the canonical masks. The largest improvement among the reported groups occurs for multi-part instances, where mean IoU increases from 0.8093 to 0.9677.

There is an important limitation to this rasterization method: `cv2.fillPoly` draws the zero-width bridges as one-pixel lines. Consequently, the improved polygon IoU should be interpreted as agreement under this rasterization procedure, not as proof that the bridged polygon is a perfect representation of the original garment geometry.

The improvement in label geometry is consistent with the performance gain observed for the multi-part training variant. Its calibration mask AP increased from 0.4027 to 0.4624, a gain of 0.0597 (approximately 0.060). Outerwear calibration AP increased from 0.172 to 0.366. However, this does not prove that label geometry alone caused the performance improvement.

Nakul's separate label-ceiling diagnostic on calibration reported 0.753 for the largest-part labels, with outerwear at 0.411. The default model's calibration AP was 0.403, indicating that it remained below the reported label ceiling. Therefore, label geometry does not explain the entire performance gap relative to RF-DETR-Seg, which achieved calibration mask AP of 0.610.

One additional limitation is that the multi-part variant's epoch selection used Ultralytics' development fitness computed against the original, old-geometry development labels rather than the modified geometry.

### Runtime

Inference latency was measured on a Kaggle Xeon CPU at 2.20 GHz with four virtual CPUs, using FP32, batch size 1, and 16 images. Three warm-up images were used. Timing covered full-resolution mask generation without RLE encoding.

At four threads, the default YOLO26n-seg model achieved a median of 100 ms per image and a p95 of 147 ms at confidence threshold 0.3. At `conf=0.001`, the median was 101 ms.

Nakul measured RF-DETR-Seg at a median of 505 ms per image on a Windows laptop using unoptimised PyTorch. Since the measurements were taken on different hardware and under different implementation conditions, they are indicative only and should not be interpreted as a controlled speed comparison.

### Final evaluation

Based on its development results, the multi-part-label YOLO26n-seg variant was selected for final evaluation. It was evaluated once on the 1,158 `final_eval` images containing 2,031 garments, without additional tuning or retries.

| Metric | YOLO26n-seg (multi-part) | RF-DETR-Seg |
|---|---:|---:|
| Mask AP | 0.4732 | 0.5751 |
| Mask AP50 | 0.5907 | 0.6792 |
| Mask AP75 | 0.5176 | 0.6289 |
| Box AP | 0.4820 | 0.5974 |
| Class-agnostic mask AP | 0.6849 | 0.7661 |

RF-DETR-Seg achieved a mask AP of 0.5751 compared with 0.4732 for YOLO26n-seg, giving a difference of 0.1019 (approximately 0.102). The corresponding calibration gap was 0.148.

The per-class YOLO26n-seg final-evaluation results were:

| Garment class | YOLO26n-seg mask AP | Number of garments |
|---|---:|---:|
| Tops | 0.519 | — |
| Knitwear | 0.106 | 33 |
| Outerwear | 0.485 | — |
| Trousers | 0.681 | — |
| Shorts | 0.591 | — |
| Skirts | 0.522 | — |
| Dresses | 0.669 | — |
| Jumpsuits | 0.213 | 21 |

The weakest results were observed for knitwear and jumpsuits, although both classes have relatively small evaluation supports. Jumpsuits, in particular, contain only 21 garments, so the result should not be interpreted as a reliable estimate of general performance for that class.

The remaining performance gap between YOLO26n-seg and RF-DETR-Seg may involve differences in model capacity, input resolution, training budget, and label geometry. The ablations investigate selected YOLO configuration and label choices, but they do not isolate all these factors or establish a single explanation for the remaining gap.

### Exploratory full-data v2 run (post-freeze)

After the v1.0 freeze, I trained an additional YOLO26n-seg model using the Fashionpedia v2 full training set. This was an exploratory, post-freeze experiment and does not replace the frozen v1 result.

The v2 run used 44,439 training images, compared with 3,207 in the v1 multi-part experiment. It retained the same model family and core training configuration: COCO-pretrained YOLO26n-seg, image size 640, batch size 16, AdamW, initial learning rate 0.001, seed 0, and patience 20. The run was limited to 20 epochs rather than the 60 epochs used for v1. The best epoch was epoch 20.

Training ran on one Tesla T4 GPU using Ultralytics 8.4.215 and PyTorch 2.11.0+cu130. Recorded wall-clock training time was 16,722.9 seconds (approximately 4.65 hours). The v2 dataset already contained multipart-converted training labels; the conversion was not applied a second time. The exact converter version used to produce the dataset is not recorded in the run metadata.

The v2 model achieved a development mask AP of 0.6027 and calibration mask AP of 0.5840. On calibration, AP50 was 0.7181, AP75 was 0.6421, box AP was 0.6170, and class-agnostic mask AP was 0.6935.

The model was subsequently evaluated once on the final evaluation split, containing 1,158 images and 2,031 ground-truth garments. It achieved mask AP 0.5803, AP50 0.7027, AP75 0.6309, box AP 0.6036, and class-agnostic mask AP 0.7641.

| Garment class | Final-evaluation mask AP | Garments |
|---|---:|---:|
| Tops | 0.6339 | 575 |
| Knitwear | 0.1624 | 33 |
| Outerwear | 0.6267 | 314 |
| Trousers | 0.7859 | 314 |
| Shorts | 0.6433 | 105 |
| Skirts | 0.6801 | 161 |
| Dresses | 0.8151 | 508 |
| Jumpsuits | 0.2951 | 21 |

The full-data v2 run improved mask AP over the v1 multi-part YOLO26n-seg run across all three reported splits. Development mask AP increased from 0.4841 to 0.6027 (+0.1186), calibration mask AP increased from 0.4624 to 0.5840 (+0.1216), and final-evaluation mask AP increased from 0.4732 to 0.5803 (+0.1071). These consistent gains are encouraging, but they should not be attributed to training-data scale alone: the experiments used different training budgets and were each run with one seed.

The full-data v2 experiment differs from v1 in training-data scale and epoch budget. Although the model family and principal optimizer settings were retained, the results should not be interpreted as a controlled measurement of the effect of dataset size alone. There was one seed for each configuration, and the recipes were not identical in every respect.

The v2 dataset's near-duplicate filtering excluded 353 images, but this filtering does not guarantee removal of images from the same photoshoot. Consequently, same-shoot visual similarity may remain between training and evaluation data. This is an important limitation when interpreting the improvement.

This experiment was conducted after the v1.0 freeze and is reported as an exploratory result, not as a replacement for the frozen baseline.