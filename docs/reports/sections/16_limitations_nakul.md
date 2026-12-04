<!-- owner: Nakul | budget: 0.75 pages | hint: contributors, capture protocol, seeds, consent, blur not anonymity -->
## Limitations and ethics (Nakul)

The personal-photo study is small: 10 contributors, 90 garments, and one capture protocol. The retrieval results are useful for checking the pipeline on these wardrobes, but they do not tell us how it will work for different people, phones, lighting, or clothing styles. The selected segmentation runs also have limited seed coverage, and the smallest final classes—knitwear and jumpsuits—have only 33 and 21 garments.

The face audit uses 60 public images and manually prepared references. Adjudication helps resolve disagreements, but it does not make the reference error-free; a stricter treatment of uncertain boxes gives a different leak count. The threshold was selected using a trade-off rule after seeing audit results. Face blur can leave a face visible and can blur non-face regions; it does not make a photo anonymous.

The collection protocol in the repository is a draft with blank consent dates and signature fields. The phase ledger records verbal permission for the completion-example figures, but that is not the same as a complete written consent record. The project keeps contributor photos out of Git and reports aggregate results, but the consent and deletion records still need to be handled as promised before wider sharing.

Finally, the dataset, pretrained checkpoints, and some dependencies have terms that are not fully verified in the repository. Academic use here should not be treated as permission to redistribute images or weights or to launch a commercial service. The backend is also still a design, not a deployed product.
