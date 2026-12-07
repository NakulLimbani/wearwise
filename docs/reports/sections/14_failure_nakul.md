<!-- owner: Nakul | budget: 1.0 pages | hint: show failures with hypotheses; say which were tested -->
## Failure analysis (segmentation, retrieval, privacy)

One clear RF-DETR weakness is class confusion. On `final_eval`, class-agnostic mask AP was 0.7661 while class-aware mask AP was 0.5751. In the score-at-0.3 confusion table, only 8 of 33 knitwear garments were classified as knitwear: 15 were called tops, 7 outerwear, and 3 had no matched prediction. This supports checking classification separately from mask overlap, but it does not prove that the mask itself is correct in every confused case. The low support for knitwear also makes that class result unstable.

For retrieval, I tested whether the learned adapter's gain could be explained by generic feature changes by comparing it with ABTT and shuffled-label controls. The shuffled control was itself above the frozen model on mAP, but the learned model also beat the shuffled control with contributor-bootstrap intervals above zero in the reported conditions. That is evidence for a useful signal in this set, not a guarantee for new contributors. I did not test a larger external wardrobe set.

The face-redaction results show a different kind of failure. On the adjudicated reference, YuNet at the selected threshold of 0.5 had an image leak rate of 0.0217 and false-blur image rate of 0.2667. On the stricter reference, the leak was 5 of 47 images. The threshold sweep tested the false-blur trade-off: at 0.8 no garment-only photos were falsely blurred, but the adjudicated-reference leak rose to 0.1304. So a low leak on one reference should not be read as proof that faces are always covered. Blurring also does not make an image anonymous.

I tested the segmentation confusion, retrieval controls, and multiple face thresholds. I did not test whether more training data, different class sampling, or a stronger face detector would fix these failures; those remain hypotheses rather than results.
