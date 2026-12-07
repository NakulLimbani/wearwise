<!-- owner: Nakul | budget: 0.75 pages | hint: every dataset/model/library with licence; AI-assistance statement -->
## Attribution and licences (data, RF-DETR, DINOv2, YuNet, tools)

I used Fashionpedia for garment masks and labels. Our dataset register reports CC BY 4.0 for the annotations, but says the images are third-party. I have not treated the annotation licence as permission to redistribute every image.

The segmentation model is RF-DETR-Seg Small. For retrieval I used Meta's DINOv2 ViT-S/14 checkpoint (`facebook/dinov2-small`), and the face audit used YuNet from OpenCV Zoo. The project register still marks the RF-DETR checkpoint's size-specific terms, the DINOv2 weights, and the YuNet model licence for verification. A package licence does not automatically settle the licence for its pretrained weights, so I am not claiming these are cleared for commercial use.

My package lists NumPy, Pillow, pycocotools, OpenCV, and PyYAML; the shared contracts use Pydantic, and the training environment uses PyTorch and RF-DETR. I have not finished a separate licence check for every dependency. Malhar's attribution section covers his YOLO, MobileNetV3, and MediaPipe stack.

I used Copilot for coding help, debugging, and wording suggestions while preparing this work. I checked the report's numeric claims against the run outputs and evidence files, and the unresolved licence items above still need a human check before redistribution.
