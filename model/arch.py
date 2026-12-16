"""PyTorch MobileNetV2 architecture and transforms used during training and ONNX export."""

from __future__ import annotations

from typing import Tuple

import torch.nn as nn
from torchvision import models, transforms

DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]


def build_mobilenet_v2(pretrained: bool = False) -> Tuple[nn.Module, nn.Module]:
    """Create a binary MobileNetV2 classifier and return (model, target_conv_layer)."""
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
    """Create deterministic evaluation preprocessing matching ONNX runtime."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean or DEFAULT_MEAN, std=std or DEFAULT_STD),
        ]
    )
