<!-- owner: Nakul | budget: 0.75 pages | hint: hardware, threads, image set next to every latency -->
## Runtime and deployment

The recorded detector timing is for YuNet alone, not the full pipeline. On the 60-image face-audit set, with four OpenCV threads on the Intel CPU identified in the run record, the detector took 28.9 ms at the median and 43.5 ms at the 95th percentile per image. The audit code warms up the detector before timing and excludes that warm-up call.

I have not treated the local demo's wall time as a benchmark. It combines model loading, face detection, segmentation, crop creation, and embedding, and the repository does not record a comparable hardware-and-thread setup for it. The final RF-DETR evaluation also records inference timings, but not enough matching hardware context to compare them fairly with YuNet's audit timing.

The system currently runs as a local command and writes files for Studio to display. The API, persistent job queue, and production storage described in the architecture notes were not built, so these measurements are not service-level performance results.
