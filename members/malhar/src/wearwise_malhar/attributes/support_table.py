"""Counts-only support table: which (attribute, class) cells and pooled attribute rows can be reported.

Uses ONLY labels and the frozen policy: no model, no prediction, no metric. For each attribute and class, counts the
distinct garments where the attribute applies (policy) and is present (n_pos) or absent (n_neg); a cell or pooled row is
reportable when both counts reach the minimum support (20 positives AND 20 negatives).
python -m wearwise_malhar.attributes.support_table --canonical calibration.coco.json --out support_calibration.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from wearwise_malhar.attributes.data import CLASSES, attribute_targets, load_policy

MIN_SUPPORT = 20


def support_from_rows(y, known, classes, policy, min_support=MIN_SUPPORT):
    """y, known: (N, A); classes: (N,) class index. One row = one distinct garment."""
    y, known, classes = np.asarray(y), np.asarray(known), np.asarray(classes)
    names = [a["name"] for a in policy["attributes"]]
    pooled, cells, reportable_cells, applicable_cells = [], {}, 0, 0
    for a, name in enumerate(names):
        sel = known[:, a] == 1
        n_pos, n_neg = int((y[sel, a] == 1).sum()), int((y[sel, a] == 0).sum())
        pooled.append({"attribute": name, "n_pos": n_pos, "n_neg": n_neg,
                       "reportable": n_pos >= min_support and n_neg >= min_support})
        cells[name] = {}
        for c, cname in enumerate(CLASSES):
            m = sel & (classes == c)
            if not m.any():
                continue
            p, n = int((y[m, a] == 1).sum()), int((y[m, a] == 0).sum())
            ok = p >= min_support and n >= min_support
            cells[name][cname] = {"n_pos": p, "n_neg": n, "reportable": ok}
            applicable_cells += 1
            reportable_cells += int(ok)
    return {"min_support": min_support, "n_garments": int(len(y)),
            "pooled_reportable": f"{sum(r['reportable'] for r in pooled)}/{len(pooled)}",
            "cells_reportable": f"{reportable_cells}/{applicable_cells}", "pooled": pooled, "cells": cells}


def support_from_canonical(canonical_json, policy):
    data = json.loads(Path(canonical_json).read_text(encoding="utf-8"))
    ys, ks, cs = [], [], []
    for ann in data["annotations"]:
        y, k = attribute_targets(ann.get("attribute_ids", []), CLASSES[ann["category_id"]], policy)
        ys.append(y); ks.append(k); cs.append(ann["category_id"])
    return support_from_rows(np.array(ys), np.array(ks), np.array(cs), policy)


def support_from_labels_csv(labels_csv, policy, class_column="gt_class", known_prefix="known_oracle_"):
    """Counts for a crop set built by build_crops (for example the matched predicted crops); labels only."""
    import csv
    rows = list(csv.DictReader(open(labels_csv, newline="", encoding="utf-8")))
    ids = [a["id"] for a in policy["attributes"]]
    y = np.array([[float(r[f"y_{i}"]) for i in ids] for r in rows])
    known = np.array([[float(r[f"{known_prefix}{i}"]) for i in ids] for r in rows])
    classes = np.array([CLASSES.index(r[class_column]) for r in rows])
    return support_from_rows(y, known, classes, policy)


def to_markdown(table, title):
    lines = [f"### {title}: {table['n_garments']} garments, pooled reportable {table['pooled_reportable']}, "
             f"cells reportable {table['cells_reportable']}", "",
             "| attribute | pooled pos / neg | ok | cells (class: pos/neg, * = reportable) |", "|---|---|---|---|"]
    by_cell = defaultdict(list)
    for name, cells in table["cells"].items():
        for cname, v in cells.items():
            by_cell[name].append(f"{cname}: {v['n_pos']}/{v['n_neg']}{'*' if v['reportable'] else ''}")
    for r in table["pooled"]:
        lines.append(f"| {r['attribute']} | {r['n_pos']} / {r['n_neg']} | {'yes' if r['reportable'] else 'no'} | "
                     f"{'; '.join(by_cell[r['attribute']])} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--canonical", help="canonical COCO JSON of the split (calibration or final_eval)")
    ap.add_argument("--labels-csv", help="labels.csv of a crop set (predicted crops); counts only")
    ap.add_argument("--class-column", default="gt_class", help="gt_class (oracle) or pred_class")
    ap.add_argument("--policy", default=None)
    ap.add_argument("--title", default="support")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    policy = load_policy(args.policy) if args.policy else load_policy()
    if args.canonical:
        table = support_from_canonical(args.canonical, policy)
    else:
        prefix = "known_oracle_" if args.class_column == "gt_class" else "known_pred_"
        table = support_from_labels_csv(args.labels_csv, policy, args.class_column, prefix)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    Path(args.out).with_suffix(".md").write_text(to_markdown(table, args.title) + "\n", encoding="utf-8")
    print(to_markdown(table, args.title))


if __name__ == "__main__":
    main()
