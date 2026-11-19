"""Frozen image encoders. torch/transformers are imported lazily so the base environment stays light."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from wearwise_core.embeddings import EmbeddingInputMode, EmbeddingProvenance
from wearwise_core.errors import ErrorCode, PipelineError, make_error

from wearwise_nakul.retrieval.crops import PREPROCESSING_VERSION
from wearwise_nakul.retrieval.metrics import l2_normalize

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    checkpoint_id: str
    dimension: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


SPECS = {
    "dinov2_vits14": EncoderSpec("dinov2_vits14", "facebook/dinov2-small", 384, *IMAGENET),
    "clip_vitb16": EncoderSpec("clip_vitb16", "openai/clip-vit-base-patch16", 512, *CLIP),
}


class FrozenEncoder:
    def __init__(self, name: str, *, device: str | None = None, pool: str = "cls") -> None:
        if name not in SPECS:
            raise ValueError(f"unknown encoder {name!r}; choose from {sorted(SPECS)}")
        if pool not in ("cls", "mean"):
            raise ValueError("pool must be 'cls' or 'mean'")
        self.spec, self.pool, self.device = SPECS[name], pool, device
        self.dimension = self.spec.dimension
        self.cache_id = f"{name}-{pool}"
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            import torch
            from transformers import AutoModel, CLIPModel
        except ImportError as exc:
            raise PipelineError(make_error(ErrorCode.MISSING_DEPENDENCY,
                                           "torch and transformers are required for retrieval encoders",
                                           component="retrieval-encoder")) from exc
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.spec.name.startswith("clip"):
            model = CLIPModel.from_pretrained(self.spec.checkpoint_id)
        else:
            model = AutoModel.from_pretrained(self.spec.checkpoint_id)
        model.eval().to(dev)
        for p in model.parameters():
            p.requires_grad_(False)
        self._model, self._dev, self._torch = model, dev, torch
        return model

    def _forward(self, model, x):
        torch = self._torch
        if self.spec.name.startswith("clip"):
            feats = model.get_image_features(pixel_values=x)
            if not torch.is_tensor(feats):
                feats = getattr(feats, "pooler_output", None)
            if feats is None:
                raise PipelineError(make_error(ErrorCode.MODEL_FAILURE, "unexpected CLIP output type",
                                               component="retrieval-encoder"))
            return feats
        hidden = model(pixel_values=x).last_hidden_state
        return hidden[:, 0] if self.pool == "cls" else hidden[:, 1:].mean(dim=1)

    def encode(self, crops: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        """(N, D) float32, L2-normalised. Crops are (224, 224, 3) uint8 from make_crop."""
        model = self._load()
        torch = self._torch
        mean = torch.tensor(self.spec.mean, device=self._dev).view(1, 3, 1, 1)
        std = torch.tensor(self.spec.std, device=self._dev).view(1, 3, 1, 1)
        out = []
        with torch.inference_mode():
            for s in range(0, len(crops), batch_size):
                batch = np.stack(crops[s : s + batch_size]).astype(np.float32) / 255.0
                x = torch.from_numpy(batch).permute(0, 3, 1, 2).to(self._dev)
                out.append(self._forward(model, (x - mean) / std).float().cpu().numpy())
        feats = np.concatenate(out, axis=0) if out else np.zeros((0, self.dimension), np.float32)
        return l2_normalize(feats)

    def provenance(self, input_mode: str | EmbeddingInputMode, projection_version: str | None = None):
        return EmbeddingProvenance(
            encoder_name=self.spec.name,
            encoder_checkpoint_id=self.spec.checkpoint_id,
            preprocessing_version=f"{PREPROCESSING_VERSION}-pool{self.pool}",
            input_mode=EmbeddingInputMode(input_mode),
            projection_version=projection_version,
            dimension=self.dimension,
        )