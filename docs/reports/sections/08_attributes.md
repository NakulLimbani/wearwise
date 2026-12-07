<!-- owner: Malhar | budget: 2.0 pages | hint: policy for positive-only labels, metrics with supports, reliability, precision-coverage -->
## Attributes, colour and calibration

### Attributes and policy

From the Fashionpedia attribute statistics (training and development label counts only), I fixed 14 visible attributes: three lengths (above-the-hip, hip, mini), single breasted, fly, two fits (regular, tight), straight, four patterns/finishes (printed, plain, floral, stripe), and two waistlines (high, low). The policy was committed before any attribute model was trained (`configs/attribute_policy_v1.json`).

Fashionpedia lists only the attributes that apply, so an absent label is not necessarily proof of a negative. An attribute is considered applicable to a garment class when at least 5% of that class's training garments carry it. Within applicable classes, an absent label is treated as a negative; outside applicable classes, the attribute is masked out of the loss and predicted as UNKNOWN.

This policy covers 56% of garment-attribute pairs on the calibration split. A cell (attribute, class) or a pooled attribute is reported only when there are at least 20 positive and 20 negative garments. Otherwise, it is labelled "insufficient support." UNKNOWN pairs are excluded from precision, recall, F1, and AP, and are reported separately as coverage. Calibration data are used for headline metrics, development data for hyperparameter selection, and `final_eval` is evaluated once after the freeze.

### Crops and model

Each garment is cut out using its segmentation mask. Ground-truth masks are used for training, while predicted masks are used for deployment-style evaluation. The crop is generated using a tight bounding box, with a neutral grey background outside the mask, padded to a square and resized to 224 × 224 pixels.

The classifier is MobileNetV3-Large with ImageNet-pretrained weights and a 14-output classification head. It is trained using masked binary cross-entropy on 5,506 crops, with AdamW, a backbone learning rate of 1e-4, a head learning rate of 1e-3, batch size 64, and horizontal flips.

Training loss decreased from 0.47 to 0.06 over 12 epochs. However, development mean average precision peaked at epoch 4 (0.560) and subsequently declined to approximately 0.53, indicating overfitting. Therefore, epoch 4 was selected using the development split alone.

### Calibration

A single global temperature was fitted using five-fold cross-fitting by image within the calibration split. For each fold, the temperature was fitted on the other four folds and applied to the held-out fold. This ensures that no image is evaluated using a temperature fitted on that same image.

The fitted temperatures ranged from 1.26 to 1.34, indicating mild overconfidence. Expected calibration error (ECE) was calculated using 10 equal-width probability bins over applicable garment-attribute pairs.

### Calibration evaluation

Three crop sets were evaluated:

1. Ground-truth crops from 826 calibration garments.
2. Crops from YOLO multi-part predictions, containing 631 distinct garments.
3. Crops from Nakul's RF-DETR predictions, containing 726 distinct garments.

Predicted detections were required to have a confidence score of at least 0.3 and mask IoU of at least 0.5 with a ground-truth garment. One crop was retained per matched garment, with attribute labels taken from the matched ground-truth garment.

For predicted crops, both oracle-class and predicted-class applicability were evaluated. The oracle-class row uses the ground-truth garment class to determine attribute applicability, while the predicted-class row uses the detector's predicted class. The latter is the deployment-relevant evaluation.

| Calibration, cross-fitted | Garments | Macro-AP | Macro-F1 (threshold 0.5) | Attributes reported | Cells reported | ECE |
|---|---:|---:|---:|---:|---:|---:|
| GT crops (oracle class) | 826 | 0.600 | 0.501 | 14/14 | 30/64 | 0.026 |
| YOLO multi-part crops (predicted class) | 631 | 0.594 | 0.499 | 13/14 | 21/64 | 0.027 |
| RF-DETR crops (predicted class) | 726 | 0.575 | 0.489 | 12/14 | 24/64 | 0.030 |

The three rows use different garment subsets and should not be interpreted as a direct ranking of the detectors. A wrong predicted class changes attribute applicability. For RF-DETR calibration crops, 310 of 10,164 applicable pairs became UNKNOWN because of an incorrect predicted class, while 278 non-applicable pairs were shown.

### Final evaluation

After the evaluation configuration was frozen, the attribute model was evaluated once on `final_eval` using a fixed temperature of 1.31. The evaluation used the same three crop-set types: ground-truth crops, YOLO-predicted crops, and RF-DETR-predicted crops. Predicted-crop results use the predicted-class applicability rule for deployment-relevant metrics.

| Final evaluation | Garments | Macro-AP | Prevalence baseline | AP lift | Macro-F1 (threshold 0.5) | Attributes reported |
|---|---:|---:|---:|---:|---:|---:|
| GT crops | 2,031 | 0.552 | 0.298 | +0.254 | 0.471 | 14/14 |
| YOLO crops | 1,739 | 0.544 | 0.295 | +0.248 | 0.479 | 14/14 |
| RF-DETR crops | 1,881 | 0.552 | 0.296 | +0.256 | 0.481 | 14/14 |

RF-DETR produced 142 more evaluation crops than YOLO (1,881 compared with 1,739).

The prevalence baseline is the macro-average of the per-attribute positive prevalence, which is the expected AP of a random ranking. AP lift is the difference between macro-AP and this baseline. All three crop sets achieve macro-AP substantially above the prevalence baseline.

The following table gives per-attribute AP and AP lift for each crop set. AP lift is calculated as the attribute's AP minus its corresponding prevalence baseline. The YOLO and RF-DETR columns use predicted-class applicability.

| Attribute | GT crops AP (lift) | YOLO crops AP (lift) | RF-DETR crops AP (lift) |
|---|---:|---:|---:|
| above-the-hip (length) | 0.711 (+0.164) | 0.716 (+0.162) | 0.701 (+0.151) |
| hip (length) | 0.257 (+0.104) | 0.275 (+0.124) | 0.279 (+0.131) |
| mini (length) | 0.456 (+0.167) | 0.452 (+0.172) | 0.450 (+0.164) |
| single breasted | 0.637 (+0.420) | 0.588 (+0.371) | 0.594 (+0.383) |
| fly (opening) | 0.876 (+0.176) | 0.888 (+0.191) | 0.883 (+0.178) |
| regular (fit) | 0.549 (+0.087) | 0.515 (+0.079) | 0.537 (+0.084) |
| tight (fit) | 0.625 (+0.306) | 0.631 (+0.332) | 0.626 (+0.322) |
| straight | 0.389 (+0.154) | 0.362 (+0.145) | 0.368 (+0.140) |
| printed | 0.514 (+0.455) | 0.522 (+0.462) | 0.514 (+0.454) |
| plain (pattern) | 0.970 (+0.210) | 0.975 (+0.220) | 0.975 (+0.216) |
| floral | 0.460 (+0.354) | 0.462 (+0.347) | 0.472 (+0.367) |
| stripe | 0.672 (+0.601) | 0.622 (+0.550) | 0.705 (+0.630) |
| high waist | 0.265 (+0.100) | 0.262 (+0.086) | 0.267 (+0.095) |
| low waist | 0.348 (+0.254) | 0.339 (+0.236) | 0.357 (+0.264) |

The strongest results include plain, fly, and stripe. The weaker attributes include hip, high waist, and low waist. AP lift is positive for every reported attribute, although the magnitude varies considerably by attribute.

The predicted-class evaluation also shows the effect of incorrect garment classes on attribute applicability. For YOLO crops, 515 applicable pairs became UNKNOWN and 740 non-applicable pairs were shown. For RF-DETR crops, 455 applicable pairs became UNKNOWN and 591 non-applicable pairs were shown.

### Reliability and review thresholds

Temperature scaling improves calibration overall, but the model remains overconfident in the middle probability bins. For RF-DETR predicted-class crops, the calibration reliability results are:

| Predicted probability bin | Mean predicted probability | Fraction positive | Number of pairs |
|---|---:|---:|---:|
| 0.7–0.8 | 0.7513 | 0.7021 | 235 |
| 0.8–0.9 | 0.8492 | 0.7211 | 190 |
| 0.9–1.0 | 0.9664 | 0.9611 | 489 |

On `final_eval`, the corresponding RF-DETR predicted-class reliability results are:

| Predicted probability bin | Mean predicted probability | Fraction positive | Number of pairs |
|---|---:|---:|---:|
| 0.7–0.8 | 0.7507 | 0.6792 | 480 |
| 0.8–0.9 | 0.8526 | 0.8168 | 453 |
| 0.9–1.0 | 0.9661 | 0.9574 | 1,220 |

The ECE is 0.02955 on calibration and 0.02517 on `final_eval`. Although the top probability bin is well calibrated, the middle bins remain overconfident. ECE should therefore be interpreted alongside the reliability curves because a single aggregate value can hide errors in individual confidence ranges.

A probability threshold of 0.8 was selected as a conservative review/display threshold. On calibration RF-DETR crops, this threshold gives precision of approximately 0.894 while showing 11.9% of candidate tags. On `final_eval`, it gives precision of 0.919, or approximately 0.92, while showing 11.7% of candidate tags, or approximately 12%. Recall at this threshold on `final_eval` is 0.345.

This threshold prioritizes precision over coverage: only a relatively small fraction of candidate tags are displayed, but the displayed tags are more likely to be correct. It is a practical display threshold rather than evidence that all unshown attributes are absent.

Figures:
- `docs/experiments/malhar/attributes/figures/reliability.png`
- `docs/experiments/malhar/attributes/figures/precision_coverage.png`
- `docs/experiments/malhar/attributes/figures/ap_vs_prevalence.png`

### Colour

The outfit engine estimates dominant garment colour using k-means clustering with k = 3 in Lab colour space. Clustering is performed on garment pixels, excluding transparent pixels. The largest cluster is selected as the dominant colour and converted to HSV for hue-based colour-harmony analysis.

The resulting colour relationships are grouped into neutral, analogous, complementary, triadic, and contrast categories. This is a heuristic colour-analysis method rather than a learned colour classifier. It has not been evaluated against ground-truth colour labels, so the colour-harmony categories should be interpreted as descriptive suggestions rather than validated predictions.

### Limitations

There was one attribute-model training run, so the results have no multi-seed error bars. Fashionpedia's positive-only annotation scheme means that some absent labels may be missing annotations rather than true negatives. The global temperature scaling reduces overall calibration error but does not eliminate overconfidence in the middle probability bins.

Per-class support remains limited: 30 of 64 class-attribute cells are reportable on calibration. On `final_eval`, 37 of 64 cells are reportable for GT crops, 38 of 64 for YOLO crops, and 37 of 64 for RF-DETR predicted-class crops. Results for cells below the support threshold should not be interpreted as reliable per-class performance estimates.

Finally, predicted-crop evaluation covers only garments detected and matched by the segmentation models. It does not measure attribute performance on garments missed by the detectors. Incorrect predicted garment classes can also change which attributes are considered applicable, producing UNKNOWN outputs for applicable pairs and displaying attributes for non-applicable pairs.
