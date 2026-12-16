"""FastAPI backend for Tuberculosis Chest X-Ray Screening (ONNX Runtime + Serverless ready)."""

from __future__ import annotations

import io
import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Literal

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from gradcam import compute_cam_from_features, render_gradcam_overlay
from llm_service import DISCLAIMER, generate_explanation
from model_loader import load_tb_onnx, preprocess_image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tb-backend")

ROOT_DIR = BACKEND_DIR.parent
if (ROOT_DIR / ".env").exists():
    load_dotenv(ROOT_DIR / ".env")

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "application/octet-stream",
}


class ExplainRequest(BaseModel):
    label: Literal["Normal", "TB"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    tb_probability: float | None = Field(default=None, ge=0.0, le=1.0)


def _resolve_backend_asset(env_key: str, candidates: list[Path]) -> Path:
    env_val = os.getenv(env_key, "").strip()
    if env_val:
        p = Path(env_val)
        return p if p.is_absolute() else (BACKEND_DIR / p).resolve()
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


class ModelRuntime:
    """Container holding the loaded ONNX Runtime session and CAM linear weights."""

    def __init__(self) -> None:
        self.session = None
        self.classifier_weights: np.ndarray | None = None
        self.meta: Dict[str, Any] = {}
        self.load_error: str | None = None

    def load(self) -> None:
        model_path = _resolve_backend_asset(
            "MODEL_PATH",
            [BACKEND_DIR / "tb_model.onnx", ROOT_DIR / "model" / "tb_model.onnx"],
        )
        meta_path = _resolve_backend_asset(
            "MODEL_META_PATH",
            [BACKEND_DIR / "model_meta.json", ROOT_DIR / "model" / "tb_model_meta.json"],
        )
        try:
            session, weights, meta = load_tb_onnx(model_path, meta_path)
            self.session = session
            self.classifier_weights = weights
            self.meta = meta
            self.load_error = None
            logger.info("Loaded ONNX TB model from %s (%s)", model_path, meta)
        except Exception as exc:
            self.load_error = str(exc)
            logger.error("Failed to load ONNX TB model: %s", exc)

    def ensure_loaded(self) -> None:
        """Lazy-load on cold serverless invocation if ASGI lifespan did not run."""
        if self.session is None:
            self.load()

    def unload(self) -> None:
        self.session = None
        self.classifier_weights = None


runtime = ModelRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.load()
    yield
    runtime.unload()


app = FastAPI(
    title="TB Chest X-Ray Screening API",
    version="2.0.0",
    description="ONNX Runtime TB chest X-ray screening with backward-free CAM and AI explanation.",
    lifespan=lifespan,
)

# Allow all origins as required for decoupled frontend/backend Vercel deployment
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> Dict[str, Any]:
    """Friendly root info route for the deployed FastAPI backend."""
    return {
        "service": "PneumoScan AI — TB Chest X-Ray Screening API",
        "status": "ok",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "explain": "/explain",
            "metrics": "/metrics",
            "docs": "/docs",
        },
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    """Return service readiness and model metadata without exposing secrets."""
    runtime.ensure_loaded()
    return {
        "status": "ok" if runtime.session is not None else "degraded",
        "model_loaded": runtime.session is not None,
        "arch": runtime.meta.get("arch"),
        "image_size": runtime.meta.get("image_size"),
        "device": "cpu",
        "runtime": runtime.meta.get("runtime", "onnxruntime"),
        "error": runtime.load_error,
    }


@app.get("/metrics")
def model_metrics() -> Dict[str, Any]:
    """Expose saved evaluation metrics from training."""
    metrics_path = _resolve_backend_asset(
        "METRICS_PATH",
        [BACKEND_DIR / "metrics.json", ROOT_DIR / "model" / "metrics.json"],
    )
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="metrics.json not found.")
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/explain")
def explain(payload: ExplainRequest) -> Dict[str, Any]:
    """Generate a plain-language explanation for a screening result."""
    tb_prob = (
        payload.tb_probability
        if payload.tb_probability is not None
        else (payload.confidence if payload.label == "TB" else 1.0 - payload.confidence)
    )
    explanation, explanation_source, model_used = generate_explanation(
        label=payload.label,
        confidence=payload.confidence,
        tb_probability=tb_prob,
    )
    return {
        "explanation": explanation,
        "explanation_source": explanation_source,
        "model_used": model_used,
        "disclaimer": DISCLAIMER,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Run TB classification, backward-free CAM generation, and AI explanation on an X-ray."""
    runtime.ensure_loaded()
    if runtime.session is None or runtime.classifier_weights is None:
        raise HTTPException(
            status_code=503,
            detail="ONNX model is not loaded. Ensure tb_model.onnx and model_meta.json exist.",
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
        input_tensor = preprocess_image(
            rgb_image,
            image_size=int(runtime.meta.get("image_size", 192)),
            mean=runtime.meta.get("mean"),
            std=runtime.meta.get("std"),
        )
        logit_out, feature_maps = runtime.session.run(
            ["logit", "feature_maps"],
            {"input": input_tensor},
        )
        logit_val = float(np.asarray(logit_out).squeeze())
        prob_tb = float(1.0 / (1.0 + np.exp(-logit_val)))

        threshold = float(runtime.meta.get("threshold", 0.5))
        cam_2d = compute_cam_from_features(
            feature_maps=feature_maps,
            classifier_weights=runtime.classifier_weights,
            prob_tb=prob_tb,
            threshold=threshold,
        )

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
