<!-- owner: Nakul | budget: 1.0 pages | hint: pipeline order, privacy gate, contracts, what is built vs designed -->
## System design and contracts

The local demo runs in this order: face detection and redaction, garment segmentation, cutouts, embeddings, then duplicate suggestions. It will not start if YuNet or the segmenter is unavailable. If face detection fails on an image, that image is skipped. Segmentation uses the original image in memory, while the saved image, overlays, and garment cutouts are made from the redacted copy. Matches are suggestions; nothing is merged without a person confirming it.

The shared Pydantic contracts make the boundaries between components explicit. Image coordinates refer to the EXIF-oriented original image. Boxes use XYXY coordinates, masks are represented as COCO RLE or an artifact reference, and model metadata can carry a checkpoint hash. The segmentation contract also treats an empty proposal list as a valid result and checks that mask dimensions match the image. A model's detection score is not presented as a mask-quality score.

These contracts, the local demo, scoring tools, and Studio review interface are implemented. The multi-user backend, persistent service storage, and job queue are still design work, not a deployed service. The privacy step is a useful gate in this local demo, but blur is not a guarantee of anonymity and the code should not be described as a complete production privacy system.
