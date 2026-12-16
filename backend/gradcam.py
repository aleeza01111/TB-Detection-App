"""Backward-free Class Activation Map (CAM) visualization using NumPy + Pillow."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image


def _apply_jet_colormap(cam: np.ndarray) -> np.ndarray:
    """Map a 2D array in [0, 1] to an RGB uint8 Jet colormap without OpenCV."""
    x = np.clip(cam, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def compute_cam_from_features(
    feature_maps: np.ndarray,
    classifier_weights: np.ndarray,
    prob_tb: float,
    threshold: float = 0.5,
) -> np.ndarray:
    """Compute exact Grad-CAM equivalent for GAP + Linear models without backward pass.

    For GlobalAveragePooling -> Linear(C, 1), d(logit)/d(A_{k,i,j}) = w_k / (H * W),
    so global-average-pooling the gradients yields w_k / (H * W), making
    ReLU(sum_k (+/- w_k) * A_k) identical to Grad-CAM after min-max normalization.
    """
    fmap = feature_maps[0]  # (C, H, W)
    signed_weights = classifier_weights if prob_tb >= threshold else -classifier_weights
    cam = np.maximum(0.0, (signed_weights * fmap).sum(axis=0))

    cam_min, cam_max = float(cam.min()), float(cam.max())
    if cam_max - cam_min > 1e-8:
        cam = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam = np.zeros_like(cam, dtype=np.float32)
    return cam.astype(np.float32)


def render_gradcam_overlay(
    original_image: Image.Image,
    cam_2d: np.ndarray,
    alpha: float = 0.45,
    max_side: int = 768,
) -> str:
    """Blend a 2D CAM array over the original image and return a base64 PNG data URI."""
    rgb_img = original_image.convert("RGB")
    w, h = rgb_img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        rgb_img = rgb_img.resize(
            (max(1, int(w * scale)), max(1, int(h * scale))),
            Image.Resampling.BILINEAR,
        )
        w, h = rgb_img.size

    cam_img = Image.fromarray(
        (np.clip(cam_2d, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L"
    )
    cam_resized = (
        np.asarray(cam_img.resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32)
        / 255.0
    )

    heatmap_rgb = _apply_jet_colormap(cam_resized).astype(np.float32)
    base_rgb = np.asarray(rgb_img, dtype=np.float32)

    local_alpha = alpha * (0.25 + 0.75 * cam_resized[..., None])
    blended = np.clip(
        (1.0 - local_alpha) * base_rgb + local_alpha * heatmap_rgb, 0, 255
    ).astype(np.uint8)

    out_img = Image.fromarray(blended, mode="RGB")
    buf = io.BytesIO()
    out_img.save(buf, format="PNG", optimize=True)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
