<!-- owner: Nakul | budget: 0.75 pages | hint: every dataset/model/library with licence; AI-assistance statement -->
## Attribution and licences (data, RF-DETR, DINOv2, YuNet, tools)

The segmentation data came from Fashionpedia. Our provenance note reports CC BY 4.0 for the annotations, but the images are third-party material, so that does not settle the rights for the images themselves. We kept the dataset images out of Git.

My segmentation model was RF-DETR-Seg Small. The code repository lists Apache-2.0, but the project has not verified the redistribution terms for the exact pretrained checkpoint. For retrieval I used Meta's `facebook/dinov2-small`; the snapshot recorded in the phase ledger is `ed25f3a31f01632728cabb09d1542f84ab7b0056`. The face audit used OpenCV Zoo YuNet, checkpoint `face_detection_yunet_2026may.onnx`, SHA-256 `ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0`. The repository still says to verify the DINOv2 and YuNet weight licences before product use. These hashes identify files; they are not licence approvals.

The Nakul package lists NumPy, Pillow, pycocotools, OpenCV, PyYAML, and tqdm; the shared core uses Pydantic. The retrieval and model code also uses PyTorch and Transformers. The package manifests give dependency ranges, but this repository does not contain a complete licence audit for those libraries. They, and any transitive dependencies, need their own notices checked before redistribution.

AI assistance was used to help draft and edit this report. I checked the technical statements against the repository's result files and records; the writing tool did not produce the experiment results.
