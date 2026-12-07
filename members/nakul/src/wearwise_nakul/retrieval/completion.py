"""Garment completion: completer interface, a mirror-symmetry baseline, and the paired worn -> flat/hanger evaluation.
A completer is a callable (rgb HxWx3 uint8, mask HxW bool) -> (rgb, mask, meta dict with at least 'applied')."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from wearwise_nakul.retrieval.crops import make_crop
from wearwise_nakul.retrieval.dataset import Instance, load_mask, load_rgb
from wearwise_nakul.retrieval.stats import cluster_bootstrap_diff, per_query_metrics

Completer = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, dict]]


def identity_completer(rgb, mask):
    return rgb, np.asarray(mask).astype(bool), {"applied": False}


def mirror_completer(rgb, mask, *, min_symmetry: float = 0.75, max_gain: float = 0.6):
    """Fill missing pixels by mirroring across the vertical axis through the mask's bounding-box centre."""
    mask = np.asarray(mask).astype(bool)
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return rgb, mask, {"applied": False, "symmetry": 0.0, "gain": 0.0}
    h, w = mask.shape
    axis2 = int(xs.min()) + int(xs.max())
    sx = axis2 - xs
    ok = (sx >= 0) & (sx < w)
    flipped = np.zeros_like(mask)
    flipped[ys[ok], sx[ok]] = True
    union = int((mask | flipped).sum())
    sym = float((mask & flipped).sum() / union) if union else 0.0
    add = flipped & ~mask
    gain = float(add.sum() / mask.sum())
    if sym < min_symmetry or add.sum() == 0 or gain > max_gain:
        return rgb, mask, {"applied": False, "symmetry": sym, "gain": gain}
    ay, ax = np.nonzero(add)
    out = np.array(rgb, copy=True)
    out[ay, ax] = rgb[ay, axis2 - ax]
    return out, (mask | add), {"applied": True, "symmetry": sym, "gain": gain}


def mirror_wide_completer(rgb, mask):
    """Use the mirror proposal settings from the SD completion study."""
    return mirror_completer(rgb, mask, min_symmetry=0.6, max_gain=1.0)


COMPLETERS: dict[str, Completer] = {
    "identity": identity_completer,
    "mirror": mirror_completer,
    "mirror_wide": mirror_wide_completer,
}


def evaluate_completion(rows: list[Instance], root, encoder, completer: Completer, *,
                        mode: str = "masked_neutral_fill", n_resamples: int = 10000, seed: int = 0,
                        example_dir=None, max_examples: int = 12, scope: str = "contributor") -> dict:
    root = Path(root)
    static = [r for r in rows if r.photo_type != "worn" and r.mask_path]
    worn = [r for r in rows if r.photo_type == "worn" and r.mask_path]
    crops_s, crops_raw, crops_done, metas = [], [], [], []
    for r in static:
        img = load_rgb(root, r.photo_path)
        crops_s.append(make_crop(img, load_mask(root, r.mask_path, img.shape[:2]), mode))
    for r in worn:
        img = load_rgb(root, r.photo_path)
        mask = load_mask(root, r.mask_path, img.shape[:2])
        crops_raw.append(make_crop(img, mask, mode))
        rgb2, mask2, meta = completer(img, mask)
        crops_done.append(make_crop(rgb2, mask2, mode))
        metas.append(meta)
    fs, fr, fd = encoder.encode(crops_s), encoder.encode(crops_raw), encoder.encode(crops_done)
    raw = {"hit@1": [], "ap": []}
    done = {"hit@1": [], "ap": []}
    clusters: list[str] = []
    applied = 0
    if scope not in ("contributor", "pooled"):
        raise ValueError("scope must be 'contributor' or 'pooled'")
    groups = [None] if scope == "pooled" else sorted({r.contributor_id for r in worn})
    for c in groups:
        wi = [k for k, r in enumerate(worn) if c is None or r.contributor_id == c]
        si = [k for k, r in enumerate(static) if c is None or r.contributor_id == c]
        if not wi or not si:
            continue
        ql = np.array([worn[k].garment_id for k in wi])
        gl = np.array([static[k].garment_id for k in si])
        qp = np.array([worn[k].photo_id for k in wi])
        gp = np.array([static[k].photo_id for k in si])
        pr = per_query_metrics(fr[wi] @ fs[si].T, ql, gl, qp, gp)
        pd = per_query_metrics(fd[wi] @ fs[si].T, ql, gl, qp, gp)
        for key in raw:
            raw[key].append(pr[key])
            done[key].append(pd[key])
        clusters += [worn[wi[int(q)]].contributor_id for q in pr["query_index"]]
        applied += sum(1 for q in pr["query_index"] if metas[wi[int(q)]].get("applied"))
    arr_r = {k: np.concatenate(v) for k, v in raw.items()}
    arr_d = {k: np.concatenate(v) for k, v in done.items()}
    cl = np.array(clusters)
    result = {
        "n_queries": int(len(cl)), "n_applied": int(applied), "mode": mode, "scope": scope,
        "raw": {"recall@1": float(arr_r["hit@1"].mean()), "mAP": float(arr_r["ap"].mean())},
        "completed": {"recall@1": float(arr_d["hit@1"].mean()), "mAP": float(arr_d["ap"].mean())},
        "diff": {name: cluster_bootstrap_diff(arr_d[key], arr_r[key], cl, n_resamples, 0.95, seed)
                 for name, key in (("recall@1", "hit@1"), ("mAP", "ap"))},
    }
    if example_dir is not None:
        out = Path(example_dir)
        out.mkdir(parents=True, exist_ok=True)
        shown = 0
        for k, meta in enumerate(metas):
            if meta.get("applied") and shown < max_examples:
                Image.fromarray(np.concatenate([crops_raw[k], crops_done[k]], axis=1)).save(out / f"example_{shown:02d}.png")
                shown += 1
        result["examples_written"] = shown
    return result