"""Grad-CAM visualization utilities for PyTorch CNN TB classifiers."""

from __future__ import annotations

import base64
import io
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _apply_jet_colormap(cam: np.ndarray) -> np.ndarray:
    """Map a 2D array in [0, 1] to an RGB uint8 Jet colormap without OpenCV."""
    x = np.clip(cam, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


class GradCAM:
    """Compute Grad-CAM heatmaps for a binary classification CNN."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(
        self,
        _module: torch.nn.Module,
        _inputs: Tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self.activations = output.detach()

    def _save_gradient(
        self,
        _module: torch.nn.Module,
        _grad_input: Tuple[torch.Tensor | None, ...],
        grad_output: Tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_output and grad_output[0] is not None:
            self.gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        """Detach registered PyTorch hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def generate(self, input_tensor: torch.Tensor, threshold: float = 0.5) -> Tuple[float, np.ndarray]:
        """Run forward/backward pass and return (tb_probability, normalized_cam_2d).

        For a single-logit binary classifier, we backpropagate the positive (TB)
        logit when TB is predicted, or the negative (-logit) when Normal is predicted
        so Grad-CAM highlights the image evidence supporting the predicted class.
        """
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        with torch.enable_grad():
            x = input_tensor.clone().detach().requires_grad_(True)
            logit = self.model(x).squeeze()
            prob_tb = float(torch.sigmoid(logit).item())

            target_score = logit if prob_tb >= threshold else -logit
            target_score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam.squeeze(0).squeeze(0).cpu().numpy()

        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)
        return prob_tb, cam.astype(np.float32)


def render_gradcam_overlay(
    original_image: Image.Image,
    cam_2d: np.ndarray,
    alpha: float = 0.45,
    max_side: int = 768,
) -> str:
    """Blend a 2D Grad-CAM array over the original image and return a base64 PNG data URI."""
    rgb_img = original_image.convert("RGB")
    w, h = rgb_img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        rgb_img = rgb_img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
        w, h = rgb_img.size

    cam_img = Image.fromarray((np.clip(cam_2d, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    cam_resized = np.asarray(cam_img.resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0

    heatmap_rgb = _apply_jet_colormap(cam_resized).astype(np.float32)
    base_rgb = np.asarray(rgb_img, dtype=np.float32)

    # Weight alpha slightly by activation intensity so low-activation borders remain readable
    local_alpha = alpha * (0.25 + 0.75 * cam_resized[..., None])
    blended = np.clip((1.0 - local_alpha) * base_rgb + local_alpha * heatmap_rgb, 0, 255).astype(np.uint8)

    out_img = Image.fromarray(blended, mode="RGB")
    buf = io.BytesIO()
    out_img.save(buf, format="PNG", optimize=True)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
