<!-- owner: Malhar | budget: 2.0 pages | hint: policy for positive-only labels, metrics with supports, reliability, precision-coverage -->
## Attributes, colour and calibration

**Attributes and policy.** From the Fashionpedia attribute statistics (train and dev label counts only), I fixed 14 visible attributes: three lengths (above-the-hip, hip, mini), single breasted, fly, two fits (regular, tight), straight, four patterns/finishes (printed, plain, floral, stripe), and two waistlines (high, low). The policy was committed before any attribute model was trained (`configs/attribute_policy_v1.json`). Fashionpedia lists only the attributes that apply, so absence is not proof of a negative. An attribute therefore counts as applicable to a class when at least 5% of that class's training garments carry it; there, an absent label is treated as a negative (some of these negatives may be missing labels). Elsewhere, the pair is masked out of the loss and predicted as UNKNOWN. Applicability covers 56% of garment-attribute pairs on the calibration split. A cell (attribute, class) or a pooled attribute is reported only with at least 20 garments with the attribute and 20 without; otherwise, it is labelled "insufficient support." UNKNOWN pairs are excluded from every metric and reported as coverage. Calibration data are used only for headline metrics, dev only for hyperparameters, and `final_eval` is used once.

**Crops and model.** Each garment is cut out with its mask (ground truth for training; predicted masks for deployment-style evaluation): tight box, neutral grey outside the mask, padded to a square, and resized to 224 × 224. The classifier is a MobileNetV3-Large (ImageNet-pretrained) with a 14-output head and masked binary cross-entropy, trained on 5,506 crops (AdamW, backbone learning rate 1e-4, head learning rate 1e-3, batch size 64, horizontal flips). The training loss fell from 0.47 to 0.06 over 12 epochs, but dev mean average precision peaked at epoch 4 (0.560) and then declined to about 0.53, indicating overfitting; epoch 4 was selected using the dev split alone.

**Calibration.** I fit one global temperature by 5-fold cross-fitting by image inside the calibration split: fitted on four folds and applied to the held-out fold, so no probability uses a temperature that saw its image. The fitted temperatures lie between 1.26 and 1.34, indicating mild overconfidence. Expected calibration error (ECE) uses 10 equal-width bins over applicable pairs.

**Calibration evaluation sets.** (i) Ground-truth crops of the 826 calibration garments; (ii) crops from my YOLO multi-part predictions; and (iii) crops from Nakul's RF-DETR predictions. Predicted detections use a score of at least 0.3 and mask IoU of at least 0.5 with a ground-truth garment, with one crop per matched garment and labels from the matched garment. The YOLO and RF-DETR sets contain 631 and 726 distinct garments, respectively. Each predicted set is reported with oracle-class and predicted-class applicability; the predicted-class row is the deployment-relevant one.

| Calibration, cross-fitted | Garments | Macro-AP | Macro-F1 (threshold 0.5) | Attributes reported | Cells reported | ECE |
|---|---:|---:|---:|---:|---:|---:|
| GT crops (oracle class) | 826 | 0.600 | 0.501 | 14/14 | 30/64 | 0.026 |
| YOLO multi-part crops (predicted class) | 631 | 0.594 | 0.499 | 13/14 | 21/64 | 0.027 |
| RF-DETR crops (predicted class) | 726 | 0.575 | 0.489 | 12/14 | 24/64 | 0.030 |

The three rows use different garment subsets, so they should not be interpreted as a direct ranking of the detectors. A wrong predicted class changes applicability for about 6% of pairs: for the RF-DETR crops, 310 of 10,164 applicable pairs became UNKNOWN and 278 non-applicable pairs were shown.

| Attribute | Positive / negative (GT crops) | AP GT | F1 GT | AP YOLO crops | AP RF-DETR crops |
|---|---:|---:|---:|---:|---:|
| above-the-hip (length) | 192 / 231 | 0.66 | 0.67 | 0.64 | 0.65 |
| hip (length) | 109 / 314 | 0.52 | 0.35 | 0.56 | 0.53 |
| mini (length) | 129 / 367 | 0.48 | 0.46 | 0.52 | 0.54 |
| single breasted | 113 / 342 | 0.66 | 0.62 | 0.63 | 0.64 |
| fly (opening) | 94 / 80 | 0.82 | 0.73 | 0.77 | 0.77 |
| regular (fit) | 269 / 360 | 0.55 | 0.42 | 0.54 | 0.54 |
| tight (fit) | 186 / 443 | 0.59 | 0.47 | 0.61 | 0.59 |
| straight | 68 / 275 | 0.38 | 0.34 | 0.36 | 0.40 |
| printed | 69 / 643 | 0.52 | 0.43 | 0.54 | 0.56 |
| plain (pattern) | 641 / 185 | 0.97 | 0.94 | 0.97 | 0.97 |
| floral | 23 / 206 | 0.72 | 0.65 | 0.77 | n/a |
| stripe | 21 / 299 | 0.76 | 0.67 | n/a | n/a |
| high waist | 87 / 532 | 0.36 | 0.22 | 0.35 | 0.31 |
| low waist | 40 / 208 | 0.42 | 0.05 | 0.45 | 0.40 |

Every attribute is ranked above chance (the AP of a random ranking equals the attribute's prevalence). The strongest results are for plain (AP 0.97, prevalence 0.78), fly, stripe, and floral. The weakest are high waist (AP 0.36 against prevalence 0.14), straight, and low waist. Stripe and floral have only 21 and 23 positives, respectively, close to the minimum support. F1 at a fixed threshold of 0.5 is poor for rare attributes (low waist: 0.05), which is why average precision is the main metric discussed.

**Reliability and review threshold.** After temperature scaling, the model remains overconfident in the middle probability bins: for probabilities from 0.7 to 0.8, the mean predicted probability is 0.749 while 65.4% of pairs are positive; for 0.8 to 0.9, the mean is 0.846 while 76.4% are positive. The top bin is better calibrated (mean probability 0.966, with 96.5% positive). ECE of 0.026 hides the middle-bin issue because easy negatives dominate the metric. Figure 1 shows the reliability curves, and Figure 2 shows precision against coverage.

For RF-DETR crops, a tag shown at probability at least 0.5 covers 26% of applicable pairs with precision 0.72; at 0.8, coverage is 12% with precision 0.89; at 0.9, coverage is 8.6% with precision 0.96. I selected **0.8 as the review threshold** because it provides a more conservative, precision-oriented balance: the tags shown are more likely to be correct, while retaining more coverage than the 0.9 threshold. This is a calibration-based operating choice, not a guarantee of the same precision on arbitrary personal wardrobe images.

Figures: `docs/experiments/malhar/attributes/figures/reliability.png`, `precision_coverage.png`, and `ap_vs_prevalence.png`.

**Colour.** The outfit engine estimates a garment's dominant colour using k-means clustering with k=3 in Lab colour space on the garment pixels. Transparent pixels are ignored, and the largest cluster is selected as the dominant colour. This colour is converted to HSV for the outfit engine's hue-based colour-harmony calculations. The implementation uses colour-harmony categories such as neutral, analogous, complementary, triadic, and contrast. The colour method was not evaluated against ground-truth colour labels, so these outputs should be understood as heuristic features for outfit ranking rather than validated colour predictions.

**Final evaluation.** After calibration and model selection, I ran the final evaluation once using the fixed temperature of 1.31, without refitting or retrying. It evaluated three crop sets: ground-truth (GT), YOLO26-seg predicted crops, and RF-DETR-Seg predicted crops. The predicted-crop sets contain 1,739 YOLO crops and 1,881 RF-DETR crops, compared with 2,031 GT crops. Both oracle-class and predicted-class applicability were evaluated for the predicted-crop sets. The results are:

| Metric | GT | YOLO26-seg | RF-DETR-Seg |
|---|---:|---:|---:|
| Evaluation crops | 2,031 | 1,739 | 1,881 |
| Oracle macro-AP | 0.552 | 0.545 | 0.549 |
| Oracle prevalence baseline | 0.298 | 0.305 | 0.303 |
| Oracle macro-F1 | 0.471 | 0.477 | 0.473 |
| Predicted-class macro-AP | 0.552 | 0.544 | 0.552 |
| Predicted-class prevalence baseline | 0.298 | 0.295 | 0.296 |
| Predicted-class macro-F1 | 0.471 | 0.479 | 0.481 |
| Reported pooled attributes | 14/14 | 14/14 | 14/14 |

The final evaluation reports all 14 pooled attributes for each crop set. The GT evaluation has sufficient support for 37 of the 64 class-attribute cells. YOLO26-seg and RF-DETR-Seg results are based on their respective detected and matched garment crops, so differences in crop counts reflect differences in the evaluated detections and matching, not a controlled comparison on identical crops. The predicted-class results are the more deployment-relevant measurements because they use the predicted garment classes to determine attribute applicability.

**Limitations.** The attribute model uses one training run and has no reported error bars. Some absent Fashionpedia labels are treated as negatives even though they may be missing annotations. The global temperature scaling leaves the middle probability bins overconfident. Calibration support is limited (30 of 64 class-attribute cells are reportable on the calibration GT crops, compared with 37 of 64 on final-evaluation GT crops). Predicted-crop evaluation covers only garments detected and matched by the respective segmentation models. Finally, the 0.8 review threshold is a precision-oriented operating point selected from calibration results; it reduces coverage and should not be interpreted as a guarantee of accuracy on unseen wardrobe images.
