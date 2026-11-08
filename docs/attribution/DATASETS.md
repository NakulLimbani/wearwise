# Dataset and checkpoint provenance (living document)

| Asset | Source | Role | Terms (VERIFY before use; academic != commercial) | Ships in product weights? |
|---|---|---|---|---|
| Fashionpedia images + instance/attribute JSON | https://github.com/cvdfoundation/fashionpedia ; arXiv 2004.12276 | Segmentation, attributes | Annotation licence reported as CC BY 4.0; images are third-party. Re-check exact terms on the official page. | Weights trained on it: decide before any commercial release |
| COCO-pretrained RF-DETR-Seg / YOLO26 / Mask R-CNN | Roboflow / Ultralytics / torchvision | Initialisation | Ultralytics code/weights are AGPL-3.0 or enterprise licence: academic bake-off OK, commercial use needs review. Check RF-DETR checkpoint licence per size. | TBD |
| DINOv2 ViT-S/14 | Meta | Retrieval encoder | Verify weight licence | TBD |
| YuNet / MediaPipe BlazeFace | OpenCV Zoo / Google | Face redaction audit | Verify | TBD |
| Personal photo set (6-8 adults) | Own collection | Retrieval + domain-gap evaluation | Written consent; research consent kept SEPARATE from product uploads; never in Git | No |

Record checkpoint SHA-256 and exact version for every row when used.