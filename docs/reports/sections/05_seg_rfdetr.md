<!-- owner: Nakul | budget: 1.5 pages | hint: training, selection on dev, calibration, final_eval, operating point, per-class counts -->
## Segmentation with RF-DETR-Seg

The frozen v1 RF-DETR-Seg Small model was trained for 20 epochs with seed 0, batch size 4, gradient accumulation 4, and learning rate 1e-4. The development split was used for checkpoint selection. The selected checkpoint was `checkpoint_best_total.pth` from the `full_fashionpedia-v1_e20_seed0` run.

On the 394-image calibration set, the checkpoint reached mask AP 0.6104, AP50 0.7272, AP75 0.6643, box AP 0.6391, and class-agnostic mask AP 0.7121. Per-class mask AP was 0.758 for trousers, 0.698 for dresses, 0.696 for shorts, 0.655 for skirts, 0.543 for tops, 0.541 for outerwear, 0.517 for jumpsuits, and 0.476 for knitwear. These values use 826 calibration garments. The score file also identifies 617 predictions outside the configured eight-class taxonomy, which is one reason to keep cross-model comparisons cautious.

A calibration operating-point check tested thresholds from 0.2 to 0.8. Without deduplication, the best tested F1 was 0.704819 at threshold 0.4. With mask deduplication at IoU 0.9, the best tested F1 was 0.706163973668462 at threshold 0.3. The project fixed threshold 0.3 with dedupe IoU 0.9 before the final evaluation.

The frozen checkpoint and operating point were then applied once to final_eval. Across 1,158 images and 2,031 garments, the model reached mask AP 0.5751, AP50 0.6792, AP75 0.6289, box AP 0.5974, and class-agnostic mask AP 0.7661. No image was skipped for a size mismatch.

At threshold 0.3 with deduplication, the final operating point had precision 0.7528, recall 0.8050, and F1 0.7780. It produced 1,635 true positives, 537 false positives, and 396 false negatives. The false positives split into 20 duplicate, 290 wrong-class, and 227 spurious proposals.

### Full-data v2 and the deployment decision

The full-data run used 44,439 training images and seed 0. The registered recipe called for 20 epochs, 16-bit AMP, Albumentations, and a T4. The v2 run used eight epochs, bf16, torchvision augmentation, and an L4. Eight images per micro-batch with two accumulation steps preserved the effective batch size of 16. The dev-selected checkpoint reached mask AP 0.7357.

Calibration mask AP reached 0.7224 and cleared the registered adoption gate of 0.63. At mask-deduplication IoU 0.9, calibration F1 peaked at 0.7956 at a score threshold of 0.4. We locked that operating point for official validation and adopted v2 for Studio. The original run directory contained one timestamped final-evaluation record, `eval_final_eval_20261207T060551Z.json`. Across 1,158 images, mask AP reached 0.6977. At the locked threshold, precision was 0.8578, recall 0.8616, and F1 0.8597 (1,750 true positives, 290 false positives, 281 false negatives).

| Official validation class | GT garments | v1 mask AP | v2 mask AP |
|---|---:|---:|---:|
| Tops | 575 | 0.626 | 0.727 |
| Knitwear | 33 | 0.274 | 0.578 |
| Outerwear | 314 | 0.661 | 0.746 |
| Trousers | 314 | 0.797 | 0.859 |
| Shorts | 105 | 0.672 | 0.751 |
| Skirts | 161 | 0.630 | 0.765 |
| Dresses | 508 | 0.822 | 0.881 |
| Jumpsuits | 21 | 0.119 | 0.274 |

A post hoc analysis of the saved v2 predictions at score 0.4 and mask IoU ≥ 0.5 shows where class errors persisted. Nine of 33 knitwear garments matched tops. Of 21 jumpsuits, nine matched dresses and five matched jumpsuits. The small class counts limit the precision of both comparisons.
