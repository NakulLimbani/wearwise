<!-- owner: Nakul | budget: 0.75 pages | hint: hardware, threads, image set next to every latency -->
## Runtime and deployment

The RF-DETR CPU timing was measured on a Windows laptop with four threads, FP32, and no inference optimisation. On 16 smoke-validation images, p50 latency was 505 ms and p95 was 539 ms; the first call took about 7.7 seconds while the model loaded. The exact CPU model was not recorded, so this is not a hardware-independent speed claim.

YuNet was timed separately on an Intel64 Family 6 Model 140 CPU, with four threads and OpenCV 5.0.0, using 60 public audit images at score threshold 0.3. Its p50 was 28.9 ms and p95 was 43.5 ms. This measures YuNet on that audit set, not the whole privacy-and-segmentation pipeline.

The full Fashionpedia-v2 training run completed 8 epochs on an L4; its run record reports 18,669.5 seconds. That is training time, not per-image inference latency. I do not have an end-to-end production throughput or concurrent-user benchmark, and the local demo is not a deployed service.
