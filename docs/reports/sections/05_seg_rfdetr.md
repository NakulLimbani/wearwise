<!-- owner: Nakul | budget: 1.5 pages | hint: training, selection on dev, calibration, final_eval, operating point, per-class counts -->
## Segmentation with RF-DETR-Seg

RF-DETR-Seg Small was trained for 20 epochs with seed 0, batch size 4, gradient accumulation 4, and learning rate 1e-4. The development split was used for checkpoint selection. The selected checkpoint was `checkpoint_best_total.pth` from the `full_fashionpedia-v1_e20_seed0` run.

On the 394-image calibration set, the checkpoint reached mask AP 0.6104, AP50 0.7272, AP75 0.6643, box AP 0.6391, and class-agnostic mask AP 0.7121. Per-class mask AP was 0.758 for trousers, 0.698 for dresses, 0.696 for shorts, 0.655 for skirts, 0.543 for tops, 0.541 for outerwear, 0.517 for jumpsuits, and 0.476 for knitwear. These values use 826 calibration garments. The score file also identifies 617 predictions outside the configured eight-class taxonomy, which is one reason to keep cross-model comparisons cautious.

A calibration operating-point check tested thresholds from 0.2 to 0.8. Without deduplication, the best tested F1 was 0.704819 at threshold 0.4. With mask deduplication at IoU 0.9, the best tested F1 was 0.706163973668462 at threshold 0.3. The project fixed threshold 0.3 with dedupe IoU 0.9 before the final evaluation.

The frozen checkpoint and operating point were then applied once to final_eval. Across 1,158 images and 2,031 garments, the model reached mask AP 0.5751, AP50 0.6792, AP75 0.6289, box AP 0.5974, and class-agnostic mask AP 0.7661. No image was skipped for a size mismatch.

At threshold 0.3 with deduplication, the final operating point had precision 0.7528, recall 0.8050, and F1 0.7780. It produced 1,635 true positives, 537 false positives, and 396 false negatives. The false positives split into 20 duplicate, 290 wrong-class, and 227 spurious proposals.

Final per-class mask AP was 0.626 for tops (575 garments), 0.274 for knitwear (33), 0.661 for outerwear (314), 0.797 for trousers (314), 0.672 for shorts (105), 0.630 for skirts (161), 0.822 for dresses (508), and 0.119 for jumpsuits (21). The lower-knitwear and lower-jumpsuit results should be interpreted cautiously because those classes have small final-evaluation supports. The final-evaluation result is reported as the primary segmentation number; no tuning or repeat evaluation was performed on this split.

The shared final-evaluation comparison with YOLO is in Section 07. RF-DETR was higher in 7 of 8 per-class mask AP results; YOLO was higher for jumpsuits.
