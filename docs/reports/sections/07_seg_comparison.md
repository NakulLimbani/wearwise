<!-- owner: Nakul | budget: 1.0 pages | hint: same GT and scorer; name every confound; no causal claims beyond the ablations -->
## Segmentation: head-to-head comparison

For the comparison I used the same Fashionpedia ground truth and shared scorer for both models. On calibration (394 images, 826 garments), RF-DETR-Seg Small scored mask AP 0.6104 and the YOLO26n multi-part model scored 0.4624. On final_eval (1,158 images, 2,031 garments), their mask AP was 0.5751 and 0.4732, respectively. Neither final result had an image-size mismatch recorded.

This is a comparison of the selected project runs, not a controlled test of architecture. The models differ in architecture and parameter count (33.4M versus 3.06M), input resolution (384 versus 640), training duration (20 versus 60 epochs), batch size and optimization setup. Their training labels also take different paths: the YOLO multi-part run uses converted polygon labels, while RF-DETR was trained from the project's RF-DETR export. The final YOLO result is one seed; RF-DETR also has one final selected checkpoint. The same scorer makes the evaluation comparable, but it does not remove these training differences.

The results show that RF-DETR scored higher on these held-out splits. They do not establish that one architecture is generally better, or explain why the gap occurred. No causal claim is made from this comparison.
