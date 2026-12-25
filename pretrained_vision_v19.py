"""
Pretrained Visual Cortex Backbone (v19):
Shared singleton ImageNet-pretrained MobileNetV3-Small (`torchvision`) extracting
576-dim rich visual semantics from 128x128 RGB camera frames (fast on CPU!).
"""

from __future__ import annotations
import threading
import torch
import torch.nn as nn
import torch.nn.functional as F

_LOCK = threading.Lock()
_BACKBONE: nn.Module | None = None
_BACKEND_NAME: str = "init"


def get_pretrained_visual_backbone(device: torch.device) -> tuple[nn.Module | None, str]:
    global _BACKBONE, _BACKEND_NAME
    if _BACKBONE is not None or _BACKEND_NAME == "scratch-fallback":
        return _BACKBONE, _BACKEND_NAME
    with _LOCK:
        if _BACKBONE is not None or _BACKEND_NAME == "scratch-fallback":
            return _BACKBONE, _BACKEND_NAME
        try:
            from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

            m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
            # Keep convolutional feature extractor + global avg pool -> 576-dim semantic vector
            feat = nn.Sequential(m.features, m.avgpool, nn.Flatten()).to(device)
            feat.eval()
            for p in feat.parameters():
                p.requires_grad_(False)
            _BACKBONE = feat
            _BACKEND_NAME = "mobilenet_v3_small(ImageNet-576d)"
        except Exception:
            _BACKBONE = None
            _BACKEND_NAME = "scratch-fallback"
    return _BACKBONE, _BACKEND_NAME


@torch.no_grad()
def extract_pretrained_features(x_rgb_01: torch.Tensor) -> tuple[torch.Tensor | None, str]:
    """Input: [B, 3, H, W] in [0, 1]. Output: L2-normalized [B, 576] feature tensor."""
    bb, name = get_pretrained_visual_backbone(x_rgb_01.device)
    if bb is None:
        return None, name
    if x_rgb_01.shape[-2:] != (128, 128):
        x = F.interpolate(x_rgb_01, size=(128, 128), mode="bilinear", align_corners=False)
    else:
        x = x_rgb_01
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    xn = (x - mean) / std
    f = bb(xn)
    f = F.normalize(f, p=2, dim=-1)
    return f, name
