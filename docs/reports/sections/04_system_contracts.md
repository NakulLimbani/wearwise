<!-- owner: Nakul | budget: 1.0 pages | hint: pipeline order, privacy gate, contracts, what is built vs designed -->
## System design and contracts

The prototype runs locally on a folder of photos. It checks that YuNet is available, detects faces, and makes a redacted copy. Segmentation then runs on the original image held in memory; the original is not written to the output folder. Garment cutouts are made from the redacted copy, embedded with the selected image encoder, and compared only with items from other photos. The result is a ranked list of similar items for review, not an automatic merge.

The shared `wearwise_core` package defines the data passed between components. Its Pydantic contracts use oriented RGB images, boxes in original-image coordinates, and COCO RLE masks. A segmentation score is a detection confidence, not a measure of mask quality. Embeddings include the encoder, preprocessing mode, dimension, and similarity metric so vectors from different spaces are not silently compared. Contract schemas are exported under `contracts/schemas`; the example JSON files there are fixtures, not model output.

The privacy contract is intended to fail closed: a downstream stage may use an image only when the privacy stage returns `OK` with a redacted reference. The local demo follows this rule in practice: if face detection fails for an image, it skips the rest of that image. Blurring is still not a promise of anonymity.

What is built is a local demo pipeline, the shared contracts and schemas, the data and evaluation tools, and a small Studio output. The larger service design in the architecture notes—such as a PostgreSQL job table and workers—is not a running backend. There is no deployed API, job queue, or production storage service in this repository.
