"""Export trained PyTorch MobileNetV2 TB checkpoint to self-contained ONNX + CAM metadata.

Outputs:
- /model/tb_model.onnx and /backend/tb_model.onnx (input -> [logit, feature_maps])
- /model/tb_model_meta.json and /backend/model_meta.json (includes linear classifier weights for backward-free CAM)
- Copies /model/metrics.json -> /backend/metrics.json for self-contained backend deployment on Vercel.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "model"
BACKEND_DIR = ROOT_DIR / "backend"
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from arch import DEFAULT_MEAN, DEFAULT_STD, build_mobilenet_v2  # noqa: E402


class TBOnnxWrapper(nn.Module):
    """Wrap MobileNetV2 to emit both classification logit and last conv feature maps."""

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.features = base_model.features
        self.linear = base_model.classifier[1]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feature_maps = self.features(x)
        pooled = feature_maps.mean(dim=(2, 3))
        logit = self.linear(pooled)
        return logit, feature_maps


def _preprocess_numpy(img: Image.Image, image_size: int, mean: list[float], std: list[float]) -> np.ndarray:
    resized = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    mean_arr = np.array(mean, dtype=np.float32)[:, None, None]
    std_arr = np.array(std, dtype=np.float32)[:, None, None]
    arr = (arr - mean_arr) / std_arr
    return arr[None, ...].astype(np.float32)


def export() -> None:
    ckpt_path = MODEL_DIR / "tb_model.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pt_model, _ = build_mobilenet_v2(pretrained=False)
    pt_model.load_state_dict(ckpt["state_dict"])
    pt_model.eval()

    wrapper = TBOnnxWrapper(pt_model)
    wrapper.eval()

    image_size = int(ckpt.get("image_size", 192))
    mean = list(ckpt.get("mean", DEFAULT_MEAN))
    std = list(ckpt.get("std", DEFAULT_STD))
    threshold = float(ckpt.get("threshold", 0.5))

    dummy = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    onnx_model_path = MODEL_DIR / "tb_model.onnx"
    backend_onnx_path = BACKEND_DIR / "tb_model.onnx"

    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_model_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logit", "feature_maps"],
        dynamic_axes={
            "input": {0: "batch"},
            "logit": {0: "batch"},
            "feature_maps": {0: "batch"},
        },
        dynamo=False,
    )
    shutil.copyfile(onnx_model_path, backend_onnx_path)

    linear_layer: nn.Linear = pt_model.classifier[1]
    weights = linear_layer.weight.detach().cpu().numpy().reshape(-1).tolist()
    bias = float(linear_layer.bias.detach().cpu().numpy().reshape(-1)[0])

    meta = {
        "arch": ckpt.get("arch", "mobilenet_v2"),
        "image_size": image_size,
        "threshold": threshold,
        "class_names": ckpt.get("class_names", ["Normal", "TB"]),
        "mean": mean,
        "std": std,
        "classifier_weights": [round(float(w), 8) for w in weights],
        "classifier_bias": round(bias, 8),
    }

    for out_meta in [MODEL_DIR / "tb_model_meta.json", BACKEND_DIR / "model_meta.json"]:
        with open(out_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f)

    metrics_src = MODEL_DIR / "metrics.json"
    if metrics_src.exists():
        shutil.copyfile(metrics_src, BACKEND_DIR / "metrics.json")

    # Verify numerical equivalence between PyTorch Grad-CAM and ONNX CAM
    sess = ort.InferenceSession(str(backend_onnx_path), providers=["CPUExecutionProvider"])
    w_arr = np.array(meta["classifier_weights"], dtype=np.float32)[:, None, None]

    sample_paths = sorted((MODEL_DIR / "samples").glob("*.png"))
    if not sample_paths:
        raise RuntimeError("No sample images found in model/samples for verification.")

    for sp in sample_paths:
        with Image.open(sp) as im:
            inp_np = _preprocess_numpy(im, image_size, mean, std)
        inp_t = torch.from_numpy(inp_np).clone().detach().requires_grad_(True)

        # PyTorch forward + backward Grad-CAM
        pt_model.zero_grad(set_to_none=True)
        feats_pt = pt_model.features(inp_t)
        feats_pt.retain_grad()
        pooled_pt = feats_pt.mean(dim=(2, 3))
        logit_pt = pt_model.classifier(pooled_pt).squeeze()
        prob_pt = float(torch.sigmoid(logit_pt).item())
        target_pt = logit_pt if prob_pt >= threshold else -logit_pt
        target_pt.backward()

        grad_w = feats_pt.grad.detach().mean(dim=(2, 3), keepdim=True)
        cam_pt = torch.relu((grad_w * feats_pt.detach()).sum(dim=1)).squeeze(0).numpy()
        cam_pt = (cam_pt - cam_pt.min()) / max(1e-8, float(cam_pt.max() - cam_pt.min()))

        # ONNX forward + backward-free CAM
        logit_onnx, feats_onnx = sess.run(["logit", "feature_maps"], {"input": inp_np})
        prob_onnx = float(1.0 / (1.0 + np.exp(-float(logit_onnx.squeeze()))))
        signed_w = w_arr if prob_onnx >= threshold else -w_arr
        cam_onnx = np.maximum(0.0, (signed_w * feats_onnx[0]).sum(axis=0))
        cam_onnx = (cam_onnx - cam_onnx.min()) / max(1e-8, float(cam_onnx.max() - cam_onnx.min()))

        prob_diff = abs(prob_pt - prob_onnx)
        cam_diff = float(np.max(np.abs(cam_pt - cam_onnx)))
        print(
            f"Verified {sp.name}: prob_pt={prob_pt:.6f} prob_onnx={prob_onnx:.6f} "
            f"(diff={prob_diff:.2e}), cam_max_diff={cam_diff:.2e}"
        )
        assert prob_diff < 1e-4, f"Probability mismatch: {prob_diff}"
        assert cam_diff < 1e-4, f"CAM mismatch: {cam_diff}"

    onnx_mb = backend_onnx_path.stat().st_size / (1024 * 1024)
    print(f"Exported self-contained ONNX model: {backend_onnx_path} ({onnx_mb:.2f} MB)")


if __name__ == "__main__":
    export()
