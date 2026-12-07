<!-- owner: Nakul | budget: 2.0 pages | hint: masked vs raw, controlled study, what the controls rule out, thresholds -->
## Same-garment retrieval and duplicate suggestions

The retrieval set has 354 queries from 10 contributors. I compared raw garment crops with crops where pixels outside the garment mask were filled with a neutral background. These are separate runs, so the difference between their scores is not by itself a causal estimate of what masking does.

The controlled study used contributor-level folds, five folds, and seeds 0, 1, and 2. The encoder was frozen DINOv2-S/14. I compared it with centering, all-but-the-top (ABTT), an adapter trained with garment labels, and a shuffled-label control.

| Crop condition | Frozen R@1 / mAP | ABTT R@1 / mAP | Shuffled R@1 / mAP | Learned R@1 / mAP |
|---|---:|---:|---:|---:|
| Raw | 0.6723 / 0.4607 | 0.6638 / 0.6460 | 0.6535 / 0.6217 | 0.8898 / 0.8581 |
| Masked, neutral fill | 0.8559 / 0.7239 | 0.9011 / 0.8404 | 0.8719 / 0.7865 | 0.9708 / 0.9516 |

The learned adapter was above the frozen encoder in both conditions. For the raw crops, learned minus frozen was +0.2175 R@1 (95% contributor CI +0.1756 to +0.2608) and +0.3974 mAP (CI +0.3631 to +0.4252). For masked crops the corresponding differences were +0.1149 (CI +0.0871 to +0.1464) and +0.2277 (CI +0.1757 to +0.2858).

The shuffled control also scored above the frozen encoder on mAP. That is why I do not use the frozen-versus-learned gap alone as evidence that the labels caused the improvement. The more relevant learned-versus-shuffled comparisons were still positive: in the masked condition the differences were +0.0989 R@1 (CI +0.0707 to +0.1305) and +0.1651 mAP (CI +0.1203 to +0.2129). These intervals are bootstrapped over contributors; they do not make a 10-contributor set representative of a larger wardrobe population.

### Duplicate suggestions

For duplicate proposals, the pre-set minimum precision target was 0.90. Thresholds were fit on validation contributors, and the adapter was trained on a disjoint contributor group. In the masked condition, the learned result averaged 0.8363 precision, 0.4718 recall, and a 0.0697 false-proposal rate on new items over the three seeds. It did not meet the precision target. The raw-crop learned result averaged 0.7263 precision and 0.1356 recall. These scores support showing candidates for review, not automatically merging garments.

### Completion baseline

I also tested the mirror-symmetry completer through the file-based plug-in point. It changed 97 of 177 masks. In the pooled gallery, R@1 moved from 0.6441 to 0.6497 and mAP from 0.6589 to 0.6593; the contributor-bootstrap intervals for both differences include zero. In per-contributor galleries, R@1 moved from 0.9153 to 0.9266 and mAP from 0.9233 to 0.9211, again with intervals that include zero. I therefore recorded no detectable effect and did not use mirror completion for matching. A generative completion model was not evaluated.

The detector comparison is separate from this retrieval experiment; the shared `final_eval` table is in Section 07.
