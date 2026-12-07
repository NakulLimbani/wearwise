"""Generative completion: mirror-symmetry proposal, then SDXL inpainting repaints the proposed region.
Use: wearwise-nakul retr completion-study --completer scripts/completers/sd_inpaint.py:run --scope pooled ...
Needs a CUDA GPU and: pip install diffusers transformers accelerate safetensors
Model: diffusers/stable-diffusion-xl-1.0-inpainting-0.1 (CreativeML Open RAIL++-M; research use; read the model card).
Completed pixels are SYNTHETIC; they must never be shown as real garment pixels."""

from __future__ import annotations

import numpy as np
from PIL import Image

MODEL = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
SIZE, STEPS, GUIDANCE, STRENGTH, SEED = 1024, 25, 8.0, 0.85, 0
PROMPT = "a piece of clothing, consistent fabric colour and texture, plain neutral grey background, product photo"
NEGATIVE = "person, face, hands, mannequin, text, logo, blurry, distorted"
_PIPE = None


def _pipe():
    global _PIPE
    if _PIPE is None:
        import torch
        from diffusers import AutoPipelineForInpainting

        _PIPE = AutoPipelineForInpainting.from_pretrained(MODEL, torch_dtype=torch.float16, variant="fp16").to("cuda")
        _PIPE.set_progress_bar_config(disable=True)
    return _PIPE


def _letterbox(arr: np.ndarray, fill: int):
    h, w = arr.shape[:2]
    s = min(SIZE / h, SIZE / w)
    nh, nw = max(int(round(h * s)), 1), max(int(round(w * s)), 1)
    img = Image.fromarray(arr).resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new(img.mode, (SIZE, SIZE), fill)
    ox, oy = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas.paste(img, (ox, oy))
    return canvas, (ox, oy, nw, nh)


def run(rgb, mask):
    import torch
    from scipy.ndimage import binary_dilation

    from wearwise_nakul.retrieval.completion import mirror_completer

    mask = np.asarray(mask).astype(bool)
    mirrored, mask2, meta = mirror_completer(rgb, mask, min_symmetry=0.6, max_gain=1.0)
    if not meta.get("applied"):
        return rgb, mask, {**meta, "applied": False}
    region = binary_dilation(mask2 & ~mask, iterations=4) & ~mask   # repaint the proposal plus a thin seam band
    canvas, (ox, oy, nw, nh) = _letterbox(np.asarray(mirrored, np.uint8), 124)
    mcanvas, _ = _letterbox((region * 255).astype(np.uint8), 0)
    gen = torch.Generator("cuda").manual_seed(SEED)
    out = _pipe()(prompt=PROMPT, negative_prompt=NEGATIVE, image=canvas, mask_image=mcanvas, num_inference_steps=STEPS,
                  guidance_scale=GUIDANCE, strength=STRENGTH, generator=gen).images[0]
    h, w = mask.shape
    gen_crop = np.asarray(out.crop((ox, oy, ox + nw, oy + nh)).resize((w, h), Image.Resampling.BICUBIC))
    result = np.array(mirrored, copy=True)
    result[region] = gen_crop[region]
    return result, (mask | region), {**meta, "applied": True, "generative": True}