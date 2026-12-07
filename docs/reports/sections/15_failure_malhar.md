<!-- owner: Malhar | budget: 1.0 pages | hint: same rule -->
## Failure analysis (YOLO, attributes)

**Where YOLO fails.**

1. **Knitwear and outerwear.** On the calibration split, the default YOLO model achieves AP of 0.230 on knitwear and 0.172 on outerwear, compared with 0.608 on trousers. On `final_eval`, knitwear AP is 0.106 across 33 garments. Outerwear is also the class with the largest proportion of multi-part masks: 57% of its training garments have multiple parts. Joining these parts improves outerwear calibration AP from 0.172 to 0.366, indicating that label geometry contributes to the original weakness. However, knitwear remains difficult, with AP of 0.272 even after the multi-part label change.

2. **Small garments.** On calibration, the default model achieves AP of 0.04 for small objects, 0.14 for medium objects, and 0.44 for large objects using COCO size ranges. This substantial difference indicates that the model performs much better on large garments than on small ones. Small garments are therefore an important source of missed or poorly segmented detections.

3. **Class confusion.** The gap between class-agnostic and class-aware mask AP is 0.117 for the default model on calibration, 0.149 for the multi-part model on calibration, and 0.212 for the multi-part model on `final_eval`. This indicates that the model can locate a garment while assigning it an incorrect class. The larger gap on `final_eval` suggests that classification errors account for a greater share of the remaining performance loss in that evaluation.

4. **Tiny classes.** Jumpsuits have only 21 garments in `final_eval`. Their AP ranges from 0.119 for RF-DETR to 0.213 for my YOLO model. With such limited support, these results are noisy and should not be interpreted as a reliable ranking of model performance.

**Qualitative YOLO failure examples.**

Three examples from the calibration predictions show outerwear garments classified as tops. The predictions were matched against ground-truth masks, and all three examples have high mask IoU, indicating that the garment was localized reasonably well even though its category was incorrect.

| Calibration image ID | Ground-truth class | Predicted class | Prediction confidence | Mask IoU |
|---|---|---|---:|---:|
| 2259 | Outerwear | Tops | 0.5568 | 0.9387 |
| 17942 | Outerwear | Tops | 0.7180 | 0.8693 |
| 5725 | Outerwear | Tops | 0.3518 | 0.9456 |

These cases illustrate a category-classification failure rather than primarily a localization failure: the predicted masks overlap strongly with the corresponding ground-truth masks, but the model assigns the wrong garment class. The examples are taken from the calibration split, using predictions with confidence of at least 0.30 and matched ground-truth masks with IoU of at least 0.20.

**Where the attribute model fails.**

1. **Overfitting.** The training loss decreased to 0.06, while dev mean average precision peaked at epoch 4. Later epochs continued to fit the 5,506 training crops better but did not improve generalization. This indicates overfitting, which is why epoch 4 was selected using the dev split.

2. **Rare attributes.** On calibration, high waist has AP of 0.36 against a prevalence of 0.14, straight has AP of 0.38, and low waist has AP of 0.42 with an F1 score of only 0.05 at the fixed threshold of 0.5. On final evaluation, RF-DETR predicted-class crops achieve AP values of 0.267 for high waist, 0.368 for straight, and 0.357 for low waist. Although these attributes are ranked above their prevalence baselines, their predictions remain unreliable, particularly at a fixed classification threshold.

3. **Overconfidence in the middle probability range.** Global temperature scaling does not fully correct the model's calibration. For predictions between 0.8 and 0.9, the mean predicted probability is 0.8492, while the observed positive fraction is 0.7211 (190 pairs). This indicates that confidence remains higher than the observed positive frequency in this range, which matters when probabilities are used to decide which attributes to display. The same pattern persists on final evaluation: for the 0.8–0.9 bin, the mean predicted probability is 0.8526, compared with an observed positive fraction of 0.8168 across 453 pairs.

4. **Errors inherited from the detector.** Incorrect predicted garment classes can change which attributes are considered applicable. For RF-DETR crops, 310 of 10,164 applicable pairs became UNKNOWN because of predicted-class applicability, while 278 non-applicable pairs were shown. Thus, some attribute-prediction limitations arise from upstream garment-class errors rather than the attribute classifier alone. On final evaluation, 455 applicable pairs became UNKNOWN and 591 non-applicable pairs were shown.

5. **Limited evaluation support.** Stripe and floral have only 21 and 23 positive examples, respectively, in the calibration evaluation. Their reported metrics may therefore vary substantially with a different evaluation sample and should be interpreted cautiously.

**What I did not test.** Stronger data augmentation or regularisation for the attribute model, a larger input resolution for small garments, and per-attribute or isotonic calibration are plausible ways to investigate the observed weaknesses. However, none of these alternatives was tested, so I do not claim that they would improve performance.
