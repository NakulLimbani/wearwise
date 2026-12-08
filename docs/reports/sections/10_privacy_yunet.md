<!-- owner: Nakul | budget: 1.25 pages | hint: reference provenance, leak rate vs false blur, threshold rule -->
## Face redaction: YuNet

I report YuNet at score threshold 0.5 and padding 0.5 against three references. The blind reference was annotated without detector outputs; the adjudicated reference resolves disputed boxes; the strict reference counts unsure boxes as faces. Leak intervals below are Wilson 95% intervals over images that contain reference faces.

| Reference | Leak images / images with faces | Image leak (95% interval) | Precision | Recall | False-blur image rate |
|---|---:|---:|---:|---:|---:|
| Blind | 5 / 44 | 11.4% (5.0%–24.0%) | 0.5119 | 0.7818 | 0.3833 |
| Adjudicated | 1 / 46 | 2.2% (0.4%–11.3%) | 0.7381 | 0.8857 | 0.2667 |
| Strict | 5 / 47 | 10.6% (4.6%–22.6%) | 0.8571 | 0.8276 | 0.1833 |

The 5% leak target is met on the adjudicated reference, but not on the blind or strict reference. The result depends on how uncertain boxes are handled, so I would not describe this as a general guarantee that faces are covered.

On 180 flat and hanger photos with no person assumed, the final settings falsely blurred 13 photos (7.2%); the mean blurred-area share was 1.48%. A separate threshold sweep showed the expected trade-off: higher thresholds reduce false blurs but can leave more faces uncovered. The assisted reference, where YuNet helped create annotations, is not used as the independent result here. Blurring reduces exposure but does not guarantee anonymity.


Studio requires consent before accepting an upload and refuses a file with a JPEG extension when its contents cannot be decoded as an image. Both refusal paths displayed a message. During processing the original is staged temporarily on local disk. Face redaction precedes creation of overlays and garment cutouts. After processing, both demo batches had empty upload inboxes and zero residual `.bin` files. Cleanup uses ordinary file deletion and provides no secure-erasure guarantee.
