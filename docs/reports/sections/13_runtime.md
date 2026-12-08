<!-- owner: Nakul | budget: 0.75 pages | hint: hardware, threads, image set next to every latency -->
## Runtime and deployment

The RF-DETR CPU timing was measured on a Windows laptop with four threads, FP32, and no inference optimisation. On 16 smoke-validation images, p50 latency was 505 ms and p95 was 539 ms; the first call took about 7.7 seconds while the model loaded. The exact CPU model was not recorded, so this is not a hardware-independent speed claim.

YuNet was timed separately on an Intel64 Family 6 Model 140 CPU, with four threads and OpenCV 5.0.0, using 60 public audit images at score threshold 0.3. Its p50 was 28.9 ms and p95 was 43.5 ms. This measures YuNet on that audit set, not the whole privacy-and-segmentation pipeline.

RF-DETR v2 trained for 18,669.5 seconds on one NVIDIA L4 (5.19 hours, averaging 38.9 minutes per epoch over eight epochs). Peak GPU memory was 7,714 MiB. The ledger recorded about $5.46 of cumulative project credit use at that point. The cost of the training job alone was not itemized. RF-DETR v2 evaluation ran on the L4, while v1 evaluation ran on the laptop CPU. Both used the shared scorer.

YOLO v2 trained for 16,722.9 seconds on one Tesla T4 with AMP, about 4 hours 39 minutes for 20 epochs. The two training times describe runs with different hardware, input sizes, and epoch counts. The project has no end-to-end upload latency or concurrent-user throughput benchmark.
