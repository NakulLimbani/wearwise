import numpy as np
from PIL import Image
from test_retrieval import FakeEncoder

from wearwise_nakul.retrieval.completion import (
    evaluate_completion,
    identity_completer,
    mirror_completer,
)
from wearwise_nakul.retrieval.dataset import Instance


def test_mirror_fills_a_bite_from_the_opposite_side():
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[:, :, 0] = np.arange(64, dtype=np.uint8)[None, :]
    mask = np.zeros((64, 64), bool)
    mask[10:50, 10:50] = True
    mask[40:50, 40:50] = False
    out, new, meta = mirror_completer(rgb, mask)
    assert meta["applied"] is True and int(new.sum()) == 1600 and meta["symmetry"] > 0.8
    assert out[45, 45, 0] == 14  # copied from column 59 - 45
    assert np.array_equal(out[20, 20], rgb[20, 20])


def test_mirror_leaves_asymmetric_shapes_alone():
    rgb = np.zeros((64, 64, 3), np.uint8)
    mask = np.zeros((64, 64), bool)
    mask[10:50, 10:20] = True
    mask[10:20, 20:50] = True  # L shape: symmetry about its centre is only 0.4
    out, new, meta = mirror_completer(rgb, mask)
    assert meta["applied"] is False and np.array_equal(new, mask) and np.array_equal(out, rgb)


def test_mirror_handles_an_empty_mask():
    out, new, meta = mirror_completer(np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8), bool))
    assert meta["applied"] is False and not new.any()


def test_evaluate_completion_identity_has_zero_paired_difference(tmp_path):
    colors = {"G1": (220, 30, 30), "G2": (30, 40, 210)}
    rows = []
    for c in ("C01", "C02"):
        for g, col in colors.items():
            for t in ("worn", "flat"):
                name, mname = f"{c}_{g}_{t}.png", f"{c}_{g}_{t}_mask.png"
                Image.fromarray(np.full((32, 32, 3), col, np.uint8)).save(tmp_path / name)
                m = np.zeros((32, 32), np.uint8)
                m[4:28, 4:28] = 255
                Image.fromarray(m).save(tmp_path / mname)
                rows.append(Instance(f"{c}-{g}-{t}", name, c, f"{c}-{g}", t, name, mname, None))
    r = evaluate_completion(rows, tmp_path, FakeEncoder(), identity_completer, n_resamples=50)
    assert r["n_queries"] == 4 and r["n_applied"] == 0
    assert r["diff"]["recall@1"]["estimate"] == 0.0 and r["raw"] == r["completed"]

def test_pooled_scope_searches_all_contributors_at_once(tmp_path):
    colors = {"G1": (220, 30, 30), "G2": (30, 40, 210)}
    rows = []
    for c in ("C01", "C02"):
        for g, col in colors.items():
            for t in ("worn", "flat"):
                name, mname = f"{c}_{g}_{t}.png", f"{c}_{g}_{t}_mask.png"
                Image.fromarray(np.full((32, 32, 3), col, np.uint8)).save(tmp_path / name)
                m = np.zeros((32, 32), np.uint8)
                m[4:28, 4:28] = 255
                Image.fromarray(m).save(tmp_path / mname)
                rows.append(Instance(f"{c}-{g}-{t}", name, c, f"{c}-{g}", t, name, mname, None))
    r = evaluate_completion(rows, tmp_path, FakeEncoder(), identity_completer, n_resamples=50, scope="pooled")
    assert r["scope"] == "pooled" and r["n_queries"] == 4 and r["diff"]["recall@1"]["estimate"] == 0.0

def test_completer_can_be_loaded_from_a_file(tmp_path):
    from wearwise_nakul.cli import _resolve_completer

    f = tmp_path / "my_completer.py"
    f.write_text("def run(rgb, mask):\n    return rgb, mask, {'applied': False}\n")
    fn = _resolve_completer(f"{f}:run", {})
    assert fn(np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2), bool))[2] == {"applied": False}