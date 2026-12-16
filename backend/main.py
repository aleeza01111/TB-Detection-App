"""FastAPI backend for Tuberculosis Chest X-Ray Screening with Grad-CAM and OpenRouter."""

from __future__ import annotations

import io
import json
import logging
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import torch
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from gradcam import GradCAM, render_gradcam_overlay
from llm_service import DISCLAIMER, generate_explanation
from model_loader import load_tb_checkpoint

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tb-backend")

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DEFAULT_MODEL_PATH = ROOT_DIR / "model" / "tb_model.pth"
DEFAULT_METRICS_PATH = ROOT_DIR / "model" / "metrics.json"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "application/octet-stream",  # some clients/curl omit MIME type
}


def _parse_allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _resolve_model_path() -> Path:
    env_path = os.getenv("MODEL_PATH", "").strip()
    if not env_path:
        return DEFAULT_MODEL_PATH
    p = Path(env_path)
    if not p.is_absolute():
        p = (Path(__file__).resolve().parent / p).resolve()
    return p


class ModelRuntime:
    """Thread-safe container holding the loaded PyTorch model and Grad-CAM."""

    def __init__(self) -> None:
        self.model: torch.nn.Module | None = None
        self.gradcam: GradCAM | None = None
        self.transform = None
        self.meta: Dict[str, Any] = {}
        self.lock = threading.Lock()
        self.load_error: str | None = None

    def load(self) -> None:
        model_path = _resolve_model_path()
        try:
            model, target_layer, transform, meta = load_tb_checkpoint(
                model_path, device=torch.device("cpu")
            )
            self.model = model
            self.gradcam = GradCAM(model, target_layer)
            self.transform = transform
            self.meta = meta
            self.load_error = None
            logger.info("Loaded TB model from %s (%s)", model_path, meta)
        except Exception as exc:
            self.load_error = str(exc)
            logger.error("Failed to load TB model: %s", exc)

    def unload(self) -> None:
        if self.gradcam is not None:
            self.gradcam.remove_hooks()
            self.gradcam = None
        self.model = None


runtime = ModelRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.load()
    yield
    runtime.unload()


app = FastAPI(
    title="TB Chest X-Ray Screening API",
    version="1.0.0",
    description="Binary TB chest X-ray screening with Grad-CAM and OpenRouter explanation.",
    lifespan=lifespan,
)

origins = _parse_allowed_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False if origins == ["*"] else True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> Dict[str, Any]:
    """Return service readiness and model metadata without exposing secrets."""
    return {
        "status": "ok" if runtime.model is not None else "degraded",
        "model_loaded": runtime.model is not None,
        "arch": runtime.meta.get("arch"),
        "image_size": runtime.meta.get("image_size"),
        "device": "cpu",
        "error": runtime.load_error,
    }


@app.get("/metrics")
def model_metrics() -> Dict[str, Any]:
    """Expose saved evaluation metrics from training."""
    if not DEFAULT_METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="metrics.json not found.")
    with open(DEFAULT_METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Run TB classification, Grad-CAM generation, and AI explanation on an uploaded X-ray."""
    if runtime.model is None or runtime.gradcam is None or runtime.transform is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded yet. Please ensure /model/tb_model.pth exists.",
        )

    filename = (file.filename or "").lower()
    ext = Path(filename).suffix
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Upload a PNG, JPG, JPEG, or WEBP image.",
        )

    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type '{file.content_type}'. Upload a valid chest X-ray image.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.mode in {"I;16", "I;16L", "I;16B", "I", "F"}:
                arr = np.asarray(img, dtype=np.float32)
                arr_min, arr_max = float(arr.min()), float(arr.max())
                if arr_max > arr_min:
                    arr = (arr - arr_min) / (arr_max - arr_min) * 255.0
                else:
                    arr = np.zeros_like(arr)
                rgb_image = Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")
            else:
                rgb_image = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid or corrupted image file: {exc}",
        ) from exc

    try:
        input_tensor = runtime.transform(rgb_image).unsqueeze(0)

        threshold = float(runtime.meta.get("threshold", 0.5))

        with runtime.lock:
            prob_tb, cam_2d = runtime.gradcam.generate(input_tensor, threshold=threshold)

        is_tb = prob_tb >= threshold
        label = "TB" if is_tb else "Normal"
        confidence = prob_tb if is_tb else (1.0 - prob_tb)

        gradcam_uri = render_gradcam_overlay(rgb_image, cam_2d)
        explanation, explanation_source, model_used = generate_explanation(
            label=label,
            confidence=confidence,
            tb_probability=prob_tb,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unhandled error during /predict")
        raise HTTPException(
            status_code=500,
            detail=f"Screening inference failed: {exc}",
        ) from exc

    return {
        "label": label,
        "confidence": round(confidence, 4),
        "tb_probability": round(prob_tb, 4),
        "gradcam_image": gradcam_uri,
        "explanation": explanation,
        "explanation_source": explanation_source,
        "model_used": model_used,
        "disclaimer": DISCLAIMER,
    }
