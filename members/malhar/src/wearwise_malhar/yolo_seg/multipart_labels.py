"""Ablation (b): keep ALL parts of a garment mask in the YOLO label (one polygon per instance).

The current export keeps only the largest part of each garment. Here, the parts of an instance that has
several polygon rings in the canonical COCO file are joined into ONE polygon through zero-width bridges.
Every other label line (single-part garments, RLE garments) is copied unchanged.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils


def rings_from_segmentation(seg):
    """COCO polygon list -> list of (n, 2) float arrays; rings with fewer than 3 points are dropped."""
    if not isinstance(seg, list):
        return []
    return [np.asarray(r, dtype=float).reshape(-1, 2) for r in seg if len(r) >= 6]


def ring_area(ring):
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def nearest_pair(a, b):
    """Indices (i, j) of the closest vertex pair between rings a and b, and their distance."""
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    i, j = np.unravel_index(int(np.argmin(d)), d.shape)
    return int(i), int(j), float(d[i, j])


def order_rings(rings):
    """Greedy chain: start from the largest ring, then always add the remaining ring nearest to the last one."""
    remaining = sorted(range(len(rings)), key=lambda k: -ring_area(rings[k]))
    order = [remaining.pop(0)]
    while remaining:
        last = rings[order[-1]]
        best = min(remaining, key=lambda k: nearest_pair(last, rings[k])[2])
        remaining.remove(best)
        order.append(best)
    return [rings[k] for k in order]


def walk(ring, start, stop, full_if_equal):
    """Vertices from index start forward (wrapping) to index stop, both included."""
    n = len(ring)
    steps = (stop - start) % n
    if steps == 0 and full_if_equal:
        steps = n
    return [ring[(start + s) % n] for s in range(steps + 1)]


def join_rings(rings):
    """Join several rings into one closed ring. Consecutive rings are linked at their nearest vertices;
    each link is walked there and back, so it adds no area (a zero-width bridge)."""
    if len(rings) == 1:
        return rings[0]
    rings = order_rings(rings)
    last = len(rings) - 1
    out_idx, in_idx = [0] * len(rings), [0] * len(rings)
    for k in range(last):
        out_idx[k], in_idx[k + 1], _ = nearest_pair(rings[k], rings[k + 1])
    in_idx[0] = out_idx[0]                      # the walk starts and ends at ring 0's own link vertex
    path = []
    for k in range(last):                       # go out: ring k from its entry vertex to its exit vertex
        path += walk(rings[k], in_idx[k], out_idx[k], full_if_equal=False)
    path += walk(rings[last], in_idx[last], in_idx[last], full_if_equal=True)   # last ring: full loop
    for k in range(last - 1, -1, -1):           # come back: rest of ring k, from exit vertex to entry vertex
        path += walk(rings[k], out_idx[k], in_idx[k], full_if_equal=True)
    path = np.asarray(path)
    return path[:-1] if np.array_equal(path[0], path[-1]) else path


def to_yolo_line(class_id, ring, w, h):
    xy = np.clip(ring / np.array([w, h]), 0.0, 1.0)
    return str(class_id) + " " + " ".join(f"{v:.6f}" for v in xy.reshape(-1))


def gt_mask(ann, h, w):
    seg = ann["segmentation"]
    if isinstance(seg, list):
        return mask_utils.decode(mask_utils.merge(mask_utils.frPyObjects(seg, h, w))).astype(bool)
    if isinstance(seg["counts"], list):
        seg = mask_utils.frPyObjects(seg, h, w)
    return mask_utils.decode(seg).astype(bool)


def line_mask(line, h, w):
    xy = np.asarray(line.split()[1:], dtype=float).reshape(-1, 2) * np.array([w, h])
    return mask_utils.decode(mask_utils.merge(mask_utils.frPyObjects([xy.reshape(-1).tolist()], h, w))).astype(bool)


def iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def process_split(canonical_json, labels_dir, out_dir=None):
    """Return one record per instance (old/new IoU vs the canonical mask); write new label files if out_dir."""
    data = json.loads(Path(canonical_json).read_text(encoding="utf-8"))
    anns = defaultdict(list)
    for a in data["annotations"]:
        anns[a["image_id"]].append(a)
    records = []
    for im in data["images"]:
        h, w = im["height"], im["width"]
        src = Path(labels_dir) / (Path(im["file_name"]).stem + ".txt")
        lines = src.read_text(encoding="utf-8").strip().splitlines()
        image_anns = anns[im["id"]]
        assert len(lines) == len(image_anns), f"{src.name}: {len(lines)} lines vs {len(image_anns)} annotations"
        new_lines = []
        for line, ann in zip(lines, image_anns):
            assert int(line.split()[0]) == ann["category_id"], f"{src.name}: class order differs"
            rings = rings_from_segmentation(ann["segmentation"])
            multipart = len(rings) > 1
            new_line = to_yolo_line(ann["category_id"], join_rings(rings), w, h) if multipart else line
            gt = gt_mask(ann, h, w)
            records.append({"class": ann["category_id"], "multipart": multipart,
                            "iou_old": iou(line_mask(line, h, w), gt), "iou_new": iou(line_mask(new_line, h, w), gt)})
            new_lines.append(new_line)
        if out_dir is not None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / src.name).write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return records


def summarize(records):
    def stats(values):
        v = np.asarray(values)
        return {"n": len(v), "mean": round(float(v.mean()), 4), "p05": round(float(np.percentile(v, 5)), 4),
                "min": round(float(v.min()), 4)} if len(v) else {"n": 0}
    out = {}
    for name, subset in (("all", records), ("multipart_only", [r for r in records if r["multipart"]])):
        out[name] = {"old": stats([r["iou_old"] for r in subset]), "new": stats([r["iou_new"] for r in subset])}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--canonical-dir", required=True, help="folder with train.coco.json and dev.coco.json")
    ap.add_argument("--export-dir", required=True, help="extracted YOLO export 'full' folder (has labels/train, labels/val)")
    ap.add_argument("--out-dir", required=True, help="where the new labels/train files are written")
    ap.add_argument("--report", required=True, help="path of the JSON report")
    args = ap.parse_args()
    canonical, export = Path(args.canonical_dir), Path(args.export_dir)
    train = process_split(canonical / "train.coco.json", export / "labels" / "train", args.out_dir)
    dev = process_split(canonical / "dev.coco.json", export / "labels" / "val", None)   # dev labels stay unchanged
    report = {"train": summarize(train), "dev": summarize(dev), "train_plus_dev": summarize(train + dev)}
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
