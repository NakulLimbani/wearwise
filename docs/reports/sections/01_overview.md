<!-- owner: Nakul | budget: 1.0 pages | hint: what WearWise does, the 8 classes, the privacy-first pipeline, who built what -->
## Overview and goals

WearWise is a privacy-first wardrobe system for organizing personal clothing photos and helping a user find, compare, and review garments. The project combines garment segmentation, same-garment retrieval, duplicate review, face redaction, and a small review interface. It is a research prototype rather than a completed consumer application.

Fashionpedia provides the eight garment classes used for segmentation: tops, knitwear, outerwear, trousers, shorts, skirts, dresses, and jumpsuits. Nakul developed the data preparation, RF-DETR-Seg model, retrieval study, and YuNet privacy audit. Malhar worked on the YOLO26 segmentation variants, garment attributes and calibration, MediaPipe face audit, outfit rules, and the review interface.

The system is designed around a privacy gate. Upload and inspection should produce redacted copies and garment cutouts, while duplicate matches remain ranked suggestions rather than automatic merges. The report evaluates the components at their current stage and distinguishes measured results from planned or unbuilt product behavior.
