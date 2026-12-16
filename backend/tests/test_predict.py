"""Automated tests for FastAPI /health, /predict, and /explain endpoints (ONNX Runtime)."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main  # noqa: E402


def _make_sample_png_bytes(width: int = 192, height: int = 192) -> bytes:
    img = Image.new("RGB", (width, height), color=(120, 130, 140))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["arch"] == "mobilenet_v2"
    assert data["runtime"] == "onnxruntime"


def test_predict_valid_image_with_fallback(client: TestClient) -> None:
    png_bytes = _make_sample_png_bytes()
    with patch("llm_service.OpenAI", side_effect=RuntimeError("simulated outage")):
        resp = client.post(
            "/predict",
            files={"file": ("test_xray.png", png_bytes, "image/png")},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["label"] in {"Normal", "TB"}
    assert 0.0 <= data["confidence"] <= 1.0
    assert 0.0 <= data["tb_probability"] <= 1.0
    assert data["gradcam_image"].startswith("data:image/png;base64,")
    assert isinstance(data["explanation"], str) and len(data["explanation"]) > 20
    assert data["explanation_source"] == "fallback"
    assert data["disclaimer"] == "Screening aid only, not a medical diagnosis."


def test_explain_endpoint_reads_nvidia_api_key_and_falls_back(client: TestClient) -> None:
    with patch.dict(os.environ, {"NVIDIA_API_KEY": "", "OPENROUTER_API_KEY": ""}, clear=False):
        resp = client.post(
            "/explain",
            json={"label": "TB", "confidence": 0.91, "tb_probability": 0.91},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["explanation_source"] == "fallback"
    assert "Screening aid only" in data["disclaimer"]


def test_predict_rejects_invalid_extension(client: TestClient) -> None:
    resp = client.post(
        "/predict",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert resp.status_code == 400


def test_predict_rejects_corrupted_image(client: TestClient) -> None:
    resp = client.post(
        "/predict",
        files={"file": ("broken.png", b"not-valid-png-bytes", "image/png")},
    )
    assert resp.status_code == 400


def test_predict_rejects_empty_file(client: TestClient) -> None:
    resp = client.post(
        "/predict",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert resp.status_code == 400
