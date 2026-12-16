"""ONNX Runtime model loader and NumPy/Pillow preprocessing (no PyTorch dependency)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image

DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]


def preprocess_image(
    rgb_image: Image.Image,
    image_size: int = 192,
    mean: list[float] | None = None,
    std: list[float] | None = None,
) -> np.ndarray:
    """Resize and normalize an RGB PIL image into NCHW float32 tensor for ONNX Runtime."""
    resized = rgb_image.convert("RGB").resize(
        (image_size, image_size), Image.Resampling.BILINEAR
    )
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    mean_arr = np.array(mean or DEFAULT_MEAN, dtype=np.float32)[:, None, None]
    std_arr = np.array(std or DEFAULT_STD, dtype=np.float32)[:, None, None]
    arr = (arr - mean_arr) / std_arr
    return arr[None, ...].astype(np.float32)


def load_tb_onnx(
    model_path: str | Path,
    meta_path: str | Path,
) -> Tuple[ort.InferenceSession, np.ndarray, Dict[str, Any]]:
    """Load the exported ONNX model session and CAM metadata."""
    resolved_model = Path(model_path)
    resolved_meta = Path(meta_path)
    if not resolved_model.exists():
        raise FileNotFoundError(f"ONNX model not found at {resolved_model}")
    if not resolved_meta.exists():
        raise FileNotFoundError(f"Model metadata not found at {resolved_meta}")

    with open(resolved_meta, "r", encoding="utf-8") as f:
        meta = json.load(f)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(resolved_model),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    classifier_weights = np.array(
        meta["classifier_weights"], dtype=np.float32
    )[:, None, None]

    runtime_meta = {
        "arch": meta.get("arch", "mobilenet_v2"),
        "image_size": int(meta.get("image_size", 192)),
        "threshold": float(meta.get("threshold", 0.5)),
        "class_names": meta.get("class_names", ["Normal", "TB"]),
        "mean": meta.get("mean", DEFAULT_MEAN),
        "std": meta.get("std", DEFAULT_STD),
        "model_path": str(resolved_model),
        "runtime": "onnxruntime",
    }
    return session, classifier_weights, runtime_meta
