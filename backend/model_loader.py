"""Shared PyTorch MobileNetV2 model definition and checkpoint loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
from torchvision import models, transforms

DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]


def build_mobilenet_v2(pretrained: bool = False) -> Tuple[nn.Module, nn.Module]:
    """Create a binary MobileNetV2 classifier and return (model, gradcam_target_layer)."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.25),
        nn.Linear(in_features, 1),
    )
    target_layer = model.features[-1]
    return model, target_layer


def build_eval_transform(
    image_size: int = 192,
    mean: list[float] | None = None,
    std: list[float] | None = None,
) -> transforms.Compose:
    """Create deterministic preprocessing transform matching training evaluation."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean or DEFAULT_MEAN, std=std or DEFAULT_STD),
        ]
    )


def load_tb_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | None = None,
) -> Tuple[nn.Module, nn.Module, transforms.Compose, Dict[str, Any]]:
    """Load trained TB MobileNetV2 checkpoint from disk."""
    resolved = Path(checkpoint_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {resolved}")

    target_device = device or torch.device("cpu")
    ckpt = torch.load(resolved, map_location=target_device, weights_only=False)

    arch = ckpt.get("arch", "mobilenet_v2")
    if arch != "mobilenet_v2":
        raise ValueError(f"Unsupported architecture in checkpoint: {arch}")

    model, target_layer = build_mobilenet_v2(pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(target_device)
    model.eval()

    image_size = int(ckpt.get("image_size", 192))
    mean = ckpt.get("mean", DEFAULT_MEAN)
    std = ckpt.get("std", DEFAULT_STD)
    transform = build_eval_transform(image_size=image_size, mean=mean, std=std)

    meta = {
        "arch": arch,
        "image_size": image_size,
        "threshold": float(ckpt.get("threshold", 0.5)),
        "class_names": ckpt.get("class_names", ["Normal", "TB"]),
        "checkpoint_path": str(resolved),
    }
    return model, target_layer, transform, meta
