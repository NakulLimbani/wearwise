<!-- owner: Nakul | budget: 1.25 pages | hint: reference provenance, leak rate vs false blur, threshold rule -->
## Face redaction: YuNet

We evaluated YuNet on an assisted reference containing 60 images and 97 annotated faces: 52 medium, 18 large, and 27 small. Because YuNet helped produce this reference, these results are exploratory; they are not an independent estimate of detector performance.

At the 0.3 threshold, precision was 0.7231 and recall was 0.9691. Image leak was 0.0196 and coverage recall was 0.9897, while the false-blur image rate was 0.2500. At 0.6, precision rose to 0.9750 and the false-blur image rate fell to 0.0333, but recall fell to 0.8041, image leak rose to 0.1373, and coverage recall fell to 0.8247. The two operating points show the trade-off: stricter detection reduces false blurs but leaves more faces insufficiently covered.

These assisted-reference results do not establish a final operating threshold. Independent blind-reference results are recorded separately in the phase ledger and must be incorporated into the generated report numbers before stating a final operating point. Face blurring reduces exposure but does not guarantee anonymity.
