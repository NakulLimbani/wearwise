"""Re-key a COCO annotation file to the image ids of a reference COCO file (images matched by base file name).
usage: python scripts/rekey_coco.py --reference faces.coco.json --target blind_export.json --out faces_blind.coco.json
Images present in the reference but absent from the target are kept WITHOUT faces; they are listed as a warning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def rekey(reference: dict, target: dict) -> tuple[dict, list[str]]:
    ref_by_name = {Path(i["file_name"]).name: i for i in reference["images"]}
    id_map = {}
    for im in target["images"]:
        ref = ref_by_name.get(Path(im["file_name"]).name)
        if ref is not None:
            id_map[im["id"]] = ref["id"]
    anns = []
    for a in target["annotations"]:
        if a["image_id"] in id_map:
            w, h = float(a["bbox"][2]), float(a["bbox"][3])
            anns.append({"id": len(anns) + 1, "image_id": id_map[a["image_id"]], "category_id": 1,
                         "bbox": [float(v) for v in a["bbox"]], "area": w * h, "iscrowd": 0})
    names_in_target = {Path(i["file_name"]).name for i in target["images"]}
    missing = sorted(set(ref_by_name) - names_in_target)
    out = {"images": [dict(i) for i in reference["images"]], "annotations": anns,
           "categories": [{"id": 1, "name": "face"}]}
    return out, missing


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--target", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    out, missing = rekey(json.loads(a.reference.read_text(encoding="utf-8")),
                         json.loads(a.target.read_text(encoding="utf-8")))
    a.out.write_text(json.dumps(out), encoding="utf-8")
    print(f"{len(out['images'])} images, {len(out['annotations'])} faces written to {a.out}")
    if missing:
        print(f"WARNING: {len(missing)} reference images are not in the target and count as having NO faces: {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())