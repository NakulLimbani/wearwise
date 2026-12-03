"""CPU/GPU inference of the M3 attribute model on 224x224 crops (torch is imported lazily).

The architecture is rebuilt exactly as in training (MobileNetV3-Large, 14-output head); weights come from attribute_model_v1.pt.
"""
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_model(model_path, n_out=14, device="cpu"):
    import torch
    import torchvision

    model = torchvision.models.mobilenet_v3_large(weights=None)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, n_out)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    return model.to(device).eval()


def logits_for_crops(model, crops_uint8, batch_size=64, device="cpu"):
    """crops_uint8: (N, 224, 224, 3) uint8 array or list of such arrays -> (N, n_out) float32 logits."""
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(crops_uint8), batch_size):
            x = np.asarray(crops_uint8[i:i + batch_size], dtype=np.float32) / 255.0
            x = torch.from_numpy(((x - MEAN) / STD).transpose(0, 3, 1, 2).copy()).to(device)
            out.append(model(x).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)
