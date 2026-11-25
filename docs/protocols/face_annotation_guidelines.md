# Face annotation guidelines (face-blur audit)
Goal: independent ground truth for "which faces must be blurred". Annotate WITHOUT looking at any detector output, and do not discuss boxes with anyone before exporting.
1. Annotate every real human face visible, including people in the background.
2. Box = tight around the visible face: top of forehead (hairline) to chin, ear edge to ear edge; for a profile, forehead to chin and nose tip to ear. Exclude hair, neck and hats.
3. Partly visible: annotate if at least about half of the face is visible (turned away, cut by the image border, behind sunglasses or a hand); clip the box at the image border. Under half: skip.
4. Looking down, sideways, tilted, profile: annotate.
5. Back of head, ears or hair only: no.
6. Mannequins, dolls, drawings, cartoons, logos, printed photos of faces (posters, T-shirt prints, magazine covers): do NOT annotate. A detector firing there counts as a false blur, which is intended.
7. Reflections of a real person in a mirror or window: annotate, and list the file in reflections.txt.
8. Tiny faces: annotate if the shorter side is at least 10 px at 100% zoom; list skipped smaller ones in too_small.txt.
9. In doubt: annotate and list the file in uncertain.txt.
Output: COCO JSON (single category "face") plus reflections.txt, too_small.txt, uncertain.txt.